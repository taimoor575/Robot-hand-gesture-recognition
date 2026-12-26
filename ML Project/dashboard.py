import os, sys, subprocess, json, numpy as np
try:
    import pygame
except ImportError:
    print("[ERROR] pip install pygame-ce"); sys.exit(1)

from gesture_config import (load_config, save_config, add_gesture, remove_gesture,
                             update_command, AVAILABLE_COMMANDS, get_labels)

W, H = 1100, 700
BG = (18, 18, 28)
PANEL = (25, 25, 40)
CARD_BG = (32, 32, 52)
CARD_HOVER = (42, 42, 68)
ACCENT = (0, 255, 200)
ACCENT2 = (255, 100, 50)
CYAN = (0, 200, 255)
RED = (255, 80, 80)
GREEN = (80, 255, 120)
YELLOW = (255, 200, 80)
WHITE = (220, 220, 240)
DIM = (120, 120, 140)
DARK = (40, 40, 60)
DATA_FILE = os.path.join("data", "gesture_data.npz")
MODEL_FILE = os.path.join("model", "gesture_model.pkl")
METRICS_FILE = os.path.join("model", "metrics.json")

class Dashboard:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Robot Gesture Control — Dashboard")
        self.clock = pygame.time.Clock()
        self.font_xl = pygame.font.SysFont("consolas", 28, bold=True)
        self.font_lg = pygame.font.SysFont("consolas", 20, bold=True)
        self.font_md = pygame.font.SysFont("consolas", 15)
        self.font_sm = pygame.font.SysFont("consolas", 12)
        self.page = "home"
        self.scroll = 0
        self.selected_gesture = -1
        self.input_active = False
        self.input_text = ""
        self.input_field = ""
        self.msg = ""
        self.msg_timer = 0
        self.edit_cmd_idx = -1
        self.cmd_scroll = 0
        self.hover_card = -1

    def get_status(self):
        samples = 0
        per_class = {}
        labels = get_labels()
        if os.path.exists(DATA_FILE):
            d = np.load(DATA_FILE, allow_pickle=True)
            samples = len(d["X"])
            for l in d["y"]:
                per_class[int(l)] = per_class.get(int(l), 0) + 1
        has_model = os.path.exists(MODEL_FILE)
        metrics = None
        if os.path.exists(METRICS_FILE):
            try:
                with open(METRICS_FILE, "r") as f:
                    metrics = json.load(f)
            except Exception:
                pass
        return samples, has_model, per_class, labels, metrics

    def show_msg(self, text):
        self.msg = text
        self.msg_timer = 120

    def draw_rounded_rect(self, surf, rect, color, radius=12):
        x, y, w, h = rect
        pygame.draw.rect(surf, color, (x+radius, y, w-2*radius, h))
        pygame.draw.rect(surf, color, (x, y+radius, w, h-2*radius))
        pygame.draw.circle(surf, color, (x+radius, y+radius), radius)
        pygame.draw.circle(surf, color, (x+w-radius, y+radius), radius)
        pygame.draw.circle(surf, color, (x+radius, y+h-radius), radius)
        pygame.draw.circle(surf, color, (x+w-radius, y+h-radius), radius)

    def draw_home(self):
        samples, has_model, per_class, labels, metrics = self.get_status()
        t = self.font_xl.render("ROBOT GESTURE CONTROL", True, ACCENT)
        self.screen.blit(t, (W//2 - t.get_width()//2, 25))
        sub = self.font_sm.render("Vision-Based Control with 2D Robot Simulation", True, DIM)
        self.screen.blit(sub, (W//2 - sub.get_width()//2, 60))

        bar_h = 60 if metrics else 40
        pygame.draw.rect(self.screen, PANEL, (30, 85, W-60, bar_h), border_radius=8)
        s1 = self.font_md.render(f"Gestures: {len(labels)}", True, CYAN)
        s2 = self.font_md.render(f"Samples: {samples}", True, GREEN if samples > 0 else RED)
        s3 = self.font_md.render(f"Model: {'TRAINED' if has_model else 'NOT TRAINED'}", True, GREEN if has_model else RED)
        self.screen.blit(s1, (60, 92))
        self.screen.blit(s2, (280, 92))
        self.screen.blit(s3, (500, 92))

        if metrics:
            acc = metrics.get('accuracy', 0)
            conf = metrics.get('avg_confidence', 0)
            cv = metrics.get('cv_mean', 0)
            cv_std = metrics.get('cv_std', 0)
            acc_color = GREEN if acc >= 90 else (YELLOW if acc >= 70 else RED)
            a1 = self.font_md.render(f"Accuracy: {acc:.1f}%", True, acc_color)
            a2 = self.font_md.render(f"Confidence: {conf:.1f}%", True, GREEN if conf >= 70 else YELLOW)
            a3 = self.font_md.render(f"CV: {cv:.1f}% (±{cv_std:.1f}%)", True, CYAN)
            self.screen.blit(a1, (60, 114))
            self.screen.blit(a2, (280, 114))
            self.screen.blit(a3, (500, 114))
            bar_x, bar_y, bar_w = 750, 114, 280
            pygame.draw.rect(self.screen, DARK, (bar_x, bar_y, bar_w, 14), border_radius=4)
            fill = int(bar_w * min(acc / 100, 1.0))
            pygame.draw.rect(self.screen, acc_color, (bar_x, bar_y, fill, 14), border_radius=4)
            ab = self.font_sm.render(f"{acc:.1f}%", True, WHITE)
            self.screen.blit(ab, (bar_x + bar_w + 5, bar_y))

        cards = [
            ("COLLECT DATA", "Capture hand gesture samples\nfor training the classifier",
             "Webcam-based data collection", CYAN, "0-9/a-z to select, SPACE to record"),
            ("TRAIN MODEL", "Train KNN+SVM ensemble\nclassifier on collected data",
             f"{'Ready' if samples>0 else 'Need data first'}", GREEN, "Auto cross-validation & metrics"),
            ("RUN ROBOT", "Live gesture recognition\nwith 2D robot simulation",
             f"{'Ready' if has_model else 'Train model first'}", ACCENT2, "Real-time control demo"),
        ]

        card_w = 310
        card_h = 220
        start_x = (W - (card_w * 3 + 40)) // 2
        y = 155 + (20 if metrics else 0)
        mx, my = pygame.mouse.get_pos()
        self.hover_card = -1

        for i, (title, desc, status, color, hint) in enumerate(cards):
            x = start_x + i * (card_w + 20)
            r = pygame.Rect(x, y, card_w, card_h)
            hovered = r.collidepoint(mx, my)
            if hovered:
                self.hover_card = i
            bg = CARD_HOVER if hovered else CARD_BG
            self.draw_rounded_rect(self.screen, (x, y, card_w, card_h), bg)
            pygame.draw.rect(self.screen, color, (x+12, y+8, card_w-24, 3), border_radius=2)
            pygame.draw.circle(self.screen, color, (x + card_w//2, y + 55), 22, 2)
            icons = ["D", "T", "R"]
            ic = self.font_lg.render(icons[i], True, color)
            self.screen.blit(ic, (x + card_w//2 - ic.get_width()//2, y + 43))
            tt = self.font_lg.render(title, True, WHITE)
            self.screen.blit(tt, (x + card_w//2 - tt.get_width()//2, y + 88))
            for j, line in enumerate(desc.split("\n")):
                dl = self.font_sm.render(line, True, DIM)
                self.screen.blit(dl, (x + card_w//2 - dl.get_width()//2, y + 118 + j*16))
            st = self.font_sm.render(status, True, color)
            self.screen.blit(st, (x + card_w//2 - st.get_width()//2, y + 160))
            ht = self.font_sm.render(hint, True, (80,80,100))
            self.screen.blit(ht, (x + card_w//2 - ht.get_width()//2, y + 185))
            if hovered:
                pygame.draw.rect(self.screen, color, (x, y, card_w, card_h), 2, border_radius=12)

        btn_y = y + card_h + 30
        btn_w, btn_h = 340, 50
        bx = W//2 - btn_w//2
        br = pygame.Rect(bx, btn_y, btn_w, btn_h)
        bh = br.collidepoint(mx, my)
        self.draw_rounded_rect(self.screen, (bx, btn_y, btn_w, btn_h),
                               CARD_HOVER if bh else CARD_BG)
        pygame.draw.rect(self.screen, ACCENT, (bx, btn_y, btn_w, btn_h), 2, border_radius=12)
        gt = self.font_lg.render("GESTURE MANAGER", True, ACCENT)
        self.screen.blit(gt, (W//2 - gt.get_width()//2, btn_y + 13))
        self._gesture_btn = br

        ty = btn_y + 70
        pygame.draw.rect(self.screen, PANEL, (30, ty, W-60, H - ty - 20), border_radius=8)
        hdr = self.font_md.render("Configured Gestures:", True, WHITE)
        self.screen.blit(hdr, (50, ty + 8))

        gestures = load_config()
        col_x = [50, 220, 460, 720]
        headers = ["#  Name", "Command", "Description", "Samples"]
        for ci, h in enumerate(headers):
            ht = self.font_sm.render(h, True, ACCENT)
            self.screen.blit(ht, (col_x[ci], ty + 30))
        
        row_y = ty + 48
        for i, g in enumerate(gestures):
            if row_y > H - 35:
                more = self.font_sm.render(f"... +{len(gestures)-i} more (open Gesture Manager)", True, DIM)
                self.screen.blit(more, (50, row_y))
                break
            sc = per_class.get(i, 0)
            nt = self.font_sm.render(f"{i:2d}. {g['name']}", True, WHITE)
            ct = self.font_sm.render(g["command"], True, YELLOW)
            dt = self.font_sm.render(g["description"][:35], True, DIM)
            st = self.font_sm.render(str(sc), True, GREEN if sc >= 200 else RED)
            self.screen.blit(nt, (col_x[0], row_y))
            self.screen.blit(ct, (col_x[1], row_y))
            self.screen.blit(dt, (col_x[2], row_y))
            self.screen.blit(st, (col_x[3], row_y))
            row_y += 18

    def draw_gestures_page(self):
        gestures = load_config()
        samples, has_model, per_class, labels, metrics = self.get_status()

        pygame.draw.rect(self.screen, PANEL, (0, 0, W, 55))
        t = self.font_lg.render("GESTURE MANAGER", True, ACCENT)
        self.screen.blit(t, (20, 15))
        back = self.font_md.render("< BACK (ESC)", True, DIM)
        self.screen.blit(back, (W - 160, 18))

        mx, my = pygame.mouse.get_pos()
        btns = [("+ ADD GESTURE", GREEN, "add"), ("RENAME", CYAN, "rename"),
                ("CHANGE CMD", YELLOW, "cmd"), ("DELETE", RED, "del")]
        bx = 20
        self._action_btns = {}
        for label, color, key in btns:
            bw = self.font_md.render(label, True, color).get_width() + 24
            r = pygame.Rect(bx, 65, bw, 30)
            hov = r.collidepoint(mx, my)
            self.draw_rounded_rect(self.screen, (bx, 65, bw, 30), CARD_HOVER if hov else CARD_BG)
            pygame.draw.rect(self.screen, color, (bx, 65, bw, 30), 1, border_radius=12)
            bt = self.font_md.render(label, True, color)
            self.screen.blit(bt, (bx + 12, 72))
            self._action_btns[key] = r
            bx += bw + 12

        ty = 110
        col_x = [20, 50, 240, 470, 720, 820]
        headers = ["#", "Name", "Command", "Description", "Samples", "Status"]
        pygame.draw.rect(self.screen, DARK, (10, ty, W-20, 22))
        for ci, h in enumerate(headers):
            ht = self.font_sm.render(h, True, ACCENT)
            self.screen.blit(ht, (col_x[ci], ty + 4))

        row_y = ty + 28
        self._gesture_rows = []
        for i, g in enumerate(gestures):
            if row_y > H - 60:
                break
            r = pygame.Rect(10, row_y - 2, W-20, 22)
            hov = r.collidepoint(mx, my)
            sel = (i == self.selected_gesture)
            if sel:
                pygame.draw.rect(self.screen, (40, 60, 80), r)
            elif hov:
                pygame.draw.rect(self.screen, (35, 35, 55), r)
            self._gesture_rows.append((r, i))

            sc = per_class.get(i, 0)
            c = WHITE if not sel else ACCENT
            self.screen.blit(self.font_sm.render(str(i), True, DIM), (col_x[0], row_y))
            self.screen.blit(self.font_sm.render(g["name"], True, c), (col_x[1], row_y))
            self.screen.blit(self.font_sm.render(g["command"], True, YELLOW), (col_x[2], row_y))
            desc_text = g["description"][:32] + ("..." if len(g["description"]) > 32 else "")
            self.screen.blit(self.font_sm.render(desc_text, True, DIM), (col_x[3], row_y))
            self.screen.blit(self.font_sm.render(str(sc), True, GREEN if sc >= 200 else RED), (col_x[4], row_y))
            status = "OK" if sc >= 200 else "Need Data"
            self.screen.blit(self.font_sm.render(status, True, GREEN if sc >= 200 else YELLOW), (col_x[5], row_y))
            row_y += 24

        if self.input_active:
            oy = H - 55
            pygame.draw.rect(self.screen, (15, 15, 25), (10, oy, W-20, 45), border_radius=8)
            pygame.draw.rect(self.screen, ACCENT, (10, oy, W-20, 45), 1, border_radius=8)
            prompt = {"name": "Enter gesture name: ", "cmd": "Enter command: ",
                      "desc": "Enter description: ", "rename": "New name: "}.get(self.input_field, "Input: ")
            pt = self.font_md.render(prompt + self.input_text + "|", True, WHITE)
            self.screen.blit(pt, (25, oy + 13))
            ht = self.font_sm.render("ENTER to confirm, ESC to cancel", True, DIM)
            self.screen.blit(ht, (W - 280, oy + 16))

    def draw_edit_cmd_page(self):
        gestures = load_config()
        if self.edit_cmd_idx < 0 or self.edit_cmd_idx >= len(gestures):
            self.page = "gestures"; return
        g = gestures[self.edit_cmd_idx]

        pygame.draw.rect(self.screen, PANEL, (0, 0, W, 55))
        t = self.font_lg.render(f"CHANGE COMMAND: {g['name']}", True, ACCENT)
        self.screen.blit(t, (20, 15))
        back = self.font_md.render("< BACK (ESC)", True, DIM)
        self.screen.blit(back, (W - 160, 18))

        cur = self.font_md.render(f"Current: {g['command']}", True, YELLOW)
        self.screen.blit(cur, (30, 75))
        self.screen.blit(self.font_md.render("Select new command:", True, WHITE), (30, 100))

        mx, my = pygame.mouse.get_pos()
        self._cmd_btns = []
        y = 130
        all_cmds = list(AVAILABLE_COMMANDS)
        for gg in gestures:
            if gg["command"] not in all_cmds:
                all_cmds.append(gg["command"])

        for i, cmd in enumerate(all_cmds):
            r = pygame.Rect(30, y, 500, 32)
            hov = r.collidepoint(mx, my)
            active = (cmd == g["command"])
            bg = (50, 70, 50) if active else (CARD_HOVER if hov else CARD_BG)
            self.draw_rounded_rect(self.screen, (30, y, 500, 32), bg)
            if active:
                pygame.draw.rect(self.screen, GREEN, (30, y, 500, 32), 1, border_radius=12)
            ct = self.font_md.render(cmd, True, GREEN if active else WHITE)
            self.screen.blit(ct, (45, y + 7))
            self._cmd_btns.append((r, cmd))
            y += 38

        y += 10
        self.screen.blit(self.font_md.render("Or type custom command:", True, DIM), (30, y))
        y += 25
        pygame.draw.rect(self.screen, DARK, (30, y, 500, 32), border_radius=8)
        pygame.draw.rect(self.screen, ACCENT, (30, y, 500, 32), 1, border_radius=8)
        if self.input_active and self.input_field == "custom_cmd":
            it = self.font_md.render(self.input_text + "|", True, WHITE)
        else:
            it = self.font_md.render("Click here to type custom command...", True, DIM)
        self.screen.blit(it, (40, y + 7))
        self._custom_cmd_rect = pygame.Rect(30, y, 500, 32)

    def handle_home_click(self, mx, my):
        cards_info = ["collect", "train", "demo"]
        card_w, card_h = 310, 220
        start_x = (W - (card_w * 3 + 40)) // 2
        y = 155
        for i in range(3):
            x = start_x + i * (card_w + 20)
            r = pygame.Rect(x, y, card_w, card_h)
            if r.collidepoint(mx, my):
                self.launch_mode(cards_info[i])
                return
        if hasattr(self, '_gesture_btn') and self._gesture_btn.collidepoint(mx, my):
            self.page = "gestures"
            self.selected_gesture = -1

    def handle_gestures_click(self, mx, my):
        for r, i in self._gesture_rows:
            if r.collidepoint(mx, my):
                self.selected_gesture = i
                return
        if self._action_btns["add"].collidepoint(mx, my):
            self.input_active = True
            self.input_text = ""
            self.input_field = "name"
            self._add_step = "name"
            self._new_gesture = {}
        elif self._action_btns["rename"].collidepoint(mx, my):
            if self.selected_gesture >= 0:
                self.input_active = True
                self.input_text = ""
                self.input_field = "rename"
            else:
                self.show_msg("Select a gesture first")
        elif self._action_btns["cmd"].collidepoint(mx, my):
            if self.selected_gesture >= 0:
                self.edit_cmd_idx = self.selected_gesture
                self.page = "edit_cmd"
            else:
                self.show_msg("Select a gesture first")
        elif self._action_btns["del"].collidepoint(mx, my):
            if self.selected_gesture >= 0:
                gestures = load_config()
                name = gestures[self.selected_gesture]["name"]
                remove_gesture(name)
                self.show_msg(f"Removed: {name}")
                self.selected_gesture = -1
            else:
                self.show_msg("Select a gesture first")

    def handle_edit_cmd_click(self, mx, my):
        for r, cmd in self._cmd_btns:
            if r.collidepoint(mx, my):
                gestures = load_config()
                g = gestures[self.edit_cmd_idx]
                update_command(g["name"], cmd)
                self.show_msg(f"Command changed to: {cmd}")
                self.page = "gestures"
                return
        if hasattr(self, '_custom_cmd_rect') and self._custom_cmd_rect.collidepoint(mx, my):
            self.input_active = True
            self.input_text = ""
            self.input_field = "custom_cmd"

    def handle_input_submit(self):
        text = self.input_text.strip()
        if not text:
            self.input_active = False
            return

        if self.input_field == "name" and hasattr(self, '_add_step'):
            self._new_gesture["name"] = text.lower().replace(" ", "_")
            self.input_text = ""
            self.input_field = "cmd"
            self._add_step = "cmd"
            return
        elif self.input_field == "cmd" and hasattr(self, '_add_step'):
            self._new_gesture["command"] = text.upper()
            ok = add_gesture(self._new_gesture["name"], self._new_gesture["command"],
                            f"Custom gesture: {self._new_gesture['name']}")
            if ok:
                self.show_msg(f"Added: {self._new_gesture['name']} -> {self._new_gesture['command']}")
            else:
                self.show_msg(f"Error: name '{self._new_gesture['name']}' already exists")
            self.input_active = False
            del self._add_step
            return
        elif self.input_field == "rename":
            gestures = load_config()
            if self.selected_gesture >= 0:
                old = gestures[self.selected_gesture]["name"]
                from gesture_config import rename_gesture
                ok = rename_gesture(old, text.lower().replace(" ", "_"))
                if ok:
                    self.show_msg(f"Renamed: {old} -> {text}")
                else:
                    self.show_msg(f"Error renaming")
            self.input_active = False
            return
        elif self.input_field == "custom_cmd":
            gestures = load_config()
            g = gestures[self.edit_cmd_idx]
            update_command(g["name"], text.upper())
            self.show_msg(f"Command set to: {text.upper()}")
            self.input_active = False
            self.page = "gestures"
            return
        self.input_active = False

    def launch_mode(self, mode):
        pygame.quit()
        if mode == "collect":
            from collector import run_collector
            run_collector()
        elif mode == "train":
            from trainer import run_trainer
            run_trainer()
        elif mode == "demo":
            from gesture_engine import run_demo
            run_demo()
        self.__init__()
        self.run()

    def run(self):
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    if self.page == "home":
                        self.handle_home_click(mx, my)
                    elif self.page == "gestures" and not self.input_active:
                        self.handle_gestures_click(mx, my)
                    elif self.page == "edit_cmd":
                        self.handle_edit_cmd_click(mx, my)
                elif event.type == pygame.KEYDOWN:
                    if self.input_active:
                        if event.key == pygame.K_RETURN:
                            self.handle_input_submit()
                        elif event.key == pygame.K_ESCAPE:
                            self.input_active = False
                            if hasattr(self, '_add_step'):
                                del self._add_step
                        elif event.key == pygame.K_BACKSPACE:
                            self.input_text = self.input_text[:-1]
                        elif event.unicode and event.unicode.isprintable():
                            self.input_text += event.unicode
                    else:
                        if event.key == pygame.K_ESCAPE:
                            if self.page == "gestures":
                                self.page = "home"
                            elif self.page == "edit_cmd":
                                self.page = "gestures"
                            else:
                                running = False
                elif event.type == pygame.MOUSEWHEEL:
                    self.scroll -= event.y * 20

            self.screen.fill(BG)
            if self.page == "home":
                self.draw_home()
            elif self.page == "gestures":
                self.draw_gestures_page()
            elif self.page == "edit_cmd":
                self.draw_edit_cmd_page()

            if self.msg_timer > 0:
                self.msg_timer -= 1
                alpha = min(255, self.msg_timer * 4)
                tw = self.font_md.render(self.msg, True, WHITE).get_width()
                bx = W//2 - tw//2 - 15
                pygame.draw.rect(self.screen, (50, 50, 70), (bx, H-40, tw+30, 30), border_radius=8)
                pygame.draw.rect(self.screen, ACCENT, (bx, H-40, tw+30, 30), 1, border_radius=8)
                mt = self.font_md.render(self.msg, True, ACCENT)
                self.screen.blit(mt, (bx+15, H-33))

            pygame.display.flip()
            self.clock.tick(30)

        pygame.quit()

def run_dashboard():
    d = Dashboard()
    d.run()

if __name__ == "__main__":
    run_dashboard()
