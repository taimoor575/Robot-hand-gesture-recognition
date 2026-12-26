import os, sys, cv2, numpy as np, time, math, threading
from collections import deque
from hand_detector import HandDetector
from gesture_classifier import GestureClassifier
from gesture_config import get_labels, get_commands, get_descriptions, get_num_gestures

try:
    import pygame
    from pygame import gfxdraw
except ImportError:
    print("[ERROR] Pygame not installed. Run: pip install pygame")
    sys.exit(1)

MODEL_FILE = os.path.join("model", "gesture_model.pkl")

SIM_WIDTH, SIM_HEIGHT = 800, 600
CAM_WIDTH, CAM_HEIGHT = 420, 315
FPS = 30

BG_COLOR = (18, 18, 28)
GRID_COLOR = (30, 30, 45)
ROBOT_COLOR = (0, 200, 255)
ROBOT_DIR_COLOR = (255, 100, 50)
TRAIL_COLOR = (0, 120, 200)
HUD_BG = (20, 20, 35, 200)
TEXT_COLOR = (220, 220, 240)
ACCENT = (0, 255, 200)
WARN_COLOR = (255, 80, 80)

_BASE_CMD_COLORS = {
    "STOP": (255, 80, 80), "MOVE FORWARD": (80, 255, 120),
    "MOVE BACKWARD": (255, 200, 80), "TURN LEFT": (100, 180, 255),
    "TURN RIGHT": (180, 100, 255), "SPEED UP": (0, 255, 200),
    "SPEED DOWN": (255, 150, 50), "TURBO / SPRINT": (255, 50, 150),
    "PATROL MODE": (150, 255, 50), "PRECISION MODE": (200, 200, 100),
    "SCAN": (100, 255, 255), "EMERGENCY STOP": (255, 0, 0),
}

_COLOR_CYCLE = [
    (255, 128, 200), (128, 255, 128), (200, 200, 255),
    (255, 200, 128), (128, 200, 255), (200, 128, 255),
    (255, 255, 128), (128, 255, 200), (255, 128, 128),
]
_color_idx = 0

def get_cmd_color(command):
    global _color_idx
    if command in _BASE_CMD_COLORS:
        return _BASE_CMD_COLORS[command]
    if command not in _BASE_CMD_COLORS:
        _BASE_CMD_COLORS[command] = _COLOR_CYCLE[_color_idx % len(_COLOR_CYCLE)]
        _color_idx += 1
    return _BASE_CMD_COLORS[command]

class Robot:
    def __init__(self):
        self.x = SIM_WIDTH // 2
        self.y = SIM_HEIGHT // 2
        self.angle = -90
        self.speed = 0.0
        self.base_speed = 2.5
        self.max_speed = 8.0
        self.turn_rate = 3.0
        self.size = 18
        self.trail = deque(maxlen=500)
        self.patrol_active = False
        self.patrol_angle = 0
        self.scan_active = False
        self.scan_progress = 0
        self.precision_mode = False
        self.emergency = False
        self.turbo = False

    def update(self, command):
        if self.emergency and command != "EMERGENCY STOP":
            return

        if command == "STOP":
            self.speed = 0; self.patrol_active = False
            self.scan_active = False; self.turbo = False
        elif command == "MOVE FORWARD":
            self.speed = self.base_speed * (0.4 if self.precision_mode else 1.0)
            self.patrol_active = False; self.scan_active = False
        elif command == "MOVE BACKWARD":
            self.speed = -self.base_speed * (0.4 if self.precision_mode else 1.0)
            self.patrol_active = False; self.scan_active = False
        elif command == "TURN LEFT":
            self.angle -= self.turn_rate * (0.5 if self.precision_mode else 1.0)
        elif command == "TURN RIGHT":
            self.angle += self.turn_rate * (0.5 if self.precision_mode else 1.0)
        elif command == "SPEED UP":
            self.base_speed = min(self.base_speed + 0.15, self.max_speed)
        elif command == "SPEED DOWN":
            self.base_speed = max(self.base_speed - 0.15, 0.5)
        elif command == "TURBO / SPRINT":
            self.turbo = True; self.speed = self.max_speed
            self.patrol_active = False; self.scan_active = False
        elif command == "PATROL MODE":
            self.patrol_active = True; self.scan_active = False
        elif command == "PRECISION MODE":
            self.precision_mode = not self.precision_mode
        elif command == "SCAN":
            self.scan_active = True; self.scan_progress = 0
            self.patrol_active = False; self.speed = 0
        elif command == "EMERGENCY STOP":
            self.emergency = not self.emergency
            self.speed = 0; self.patrol_active = False
            self.scan_active = False; self.turbo = False

        if self.patrol_active:
            self.patrol_angle += 1.5
            self.speed = self.base_speed * 0.8
            self.angle += math.sin(math.radians(self.patrol_angle)) * 2

        if self.scan_active:
            self.angle += 4
            self.scan_progress += 4
            if self.scan_progress >= 360:
                self.scan_active = False

        if not self.emergency:
            rad = math.radians(self.angle)
            self.x += self.speed * math.cos(rad)
            self.y += self.speed * math.sin(rad)
            self.x %= SIM_WIDTH; self.y %= SIM_HEIGHT

        self.trail.append((int(self.x), int(self.y)))

    def draw(self, surface):
        if len(self.trail) > 2:
            for i in range(1, len(self.trail)):
                alpha = int(80 * i / len(self.trail))
                c = (TRAIL_COLOR[0], TRAIL_COLOR[1], TRAIL_COLOR[2])
                t = max(1, int(3 * i / len(self.trail)))
                pygame.draw.line(surface, c, self.trail[i-1], self.trail[i], t)

        color = WARN_COLOR if self.emergency else (
            (255, 50, 150) if self.turbo else ROBOT_COLOR)
        pygame.draw.circle(surface, color, (int(self.x), int(self.y)), self.size)
        pygame.draw.circle(surface, (255,255,255), (int(self.x), int(self.y)), self.size, 2)

        rad = math.radians(self.angle)
        dx = int(self.x + (self.size + 10) * math.cos(rad))
        dy = int(self.y + (self.size + 10) * math.sin(rad))
        pygame.draw.line(surface, ROBOT_DIR_COLOR,
                         (int(self.x), int(self.y)), (dx, dy), 3)

        if self.scan_active:
            pygame.draw.circle(surface, (100,255,255),
                               (int(self.x), int(self.y)), self.size + 20, 2)
            scan_rad = math.radians(self.angle)
            sx = int(self.x + (self.size + 20) * math.cos(scan_rad))
            sy = int(self.y + (self.size + 20) * math.sin(scan_rad))
            pygame.draw.line(surface, (100,255,255),
                             (int(self.x), int(self.y)), (sx, sy), 1)

        font = pygame.font.SysFont("consolas", 12)
        spd_text = font.render(f"SPD:{abs(self.speed):.1f}", True, TEXT_COLOR)
        surface.blit(spd_text, (int(self.x) - 20, int(self.y) + self.size + 5))

def draw_grid(surface):
    for x in range(0, SIM_WIDTH, 40):
        pygame.draw.line(surface, GRID_COLOR, (x, 0), (x, SIM_HEIGHT))
    for y in range(0, SIM_HEIGHT, 40):
        pygame.draw.line(surface, GRID_COLOR, (0, y), (SIM_WIDTH, y))

def run_demo():

    if not os.path.exists(MODEL_FILE):
        print(f"[ERROR] Model not found: {MODEL_FILE}")
        print("  Run trainer.py first to train a model.")
        return

    classifier = GestureClassifier()
    classifier.load(MODEL_FILE)

    detector = HandDetector(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    pygame.init()
    screen = pygame.display.set_mode((SIM_WIDTH + CAM_WIDTH + 20, SIM_HEIGHT))
    pygame.display.set_caption("Robot Gesture Control — Live Demo")
    clock = pygame.time.Clock()
    font_lg = pygame.font.SysFont("consolas", 18, bold=True)
    font_md = pygame.font.SysFont("consolas", 14)
    font_sm = pygame.font.SysFont("consolas", 11)

    robot = Robot()
    command_history = deque(maxlen=8)
    current_command = "STOP"
    current_gesture = "none"
    current_confidence = 0.0
    frame_surface = None

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam!")
        pygame.quit(); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE or event.key == pygame.K_q:
                    running = False
                elif event.key == pygame.K_r:
                    robot = Robot(); command_history.clear()
                elif event.key == pygame.K_c:
                    robot.trail.clear()

        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            results = detector.detect(frame)
            features = detector.extract_features(results)
            frame = detector.draw_landmarks(frame, results)

            if features is not None:
                gesture, command, conf = classifier.predict_smoothed(features)
                current_gesture = gesture
                current_command = command
                current_confidence = conf
                robot.update(command)
                if not command_history or command_history[-1] != command:
                    command_history.append(command)
            else:
                current_gesture = "none"
                current_confidence = 0.0

            frame_small = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))
            frame_rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
            frame_surface = pygame.surfarray.make_surface(
                np.transpose(frame_rgb, (1, 0, 2))
            )
        else:
            robot.update(current_command)

        screen.fill(BG_COLOR)
        draw_grid(screen)
        robot.draw(screen)

        title_surf = font_lg.render("2D ROBOT SIMULATION", True, ACCENT)
        screen.blit(title_surf, (10, 8))

        if robot.emergency:
            es = font_lg.render("!! EMERGENCY STOP !!", True, (255,0,0))
            screen.blit(es, (SIM_WIDTH//2 - 120, SIM_HEIGHT//2 - 40))
        if robot.patrol_active:
            ps = font_md.render("PATROL MODE ACTIVE", True, (150,255,50))
            screen.blit(ps, (10, SIM_HEIGHT - 25))
        if robot.precision_mode:
            ps = font_md.render("PRECISION MODE", True, (200,200,100))
            screen.blit(ps, (10, SIM_HEIGHT - 45))
        if robot.scan_active:
            ps = font_md.render(f"SCANNING... {robot.scan_progress}°/360°", True, (100,255,255))
            screen.blit(ps, (10, SIM_HEIGHT - 65))

        info = font_sm.render(
            f"X:{robot.x:.0f} Y:{robot.y:.0f} A:{robot.angle:.0f}° SPD:{robot.base_speed:.1f}",
            True, (150,150,170))
        screen.blit(info, (10, 35))

        panel_x = SIM_WIDTH + 10
        if frame_surface:
            screen.blit(frame_surface, (panel_x, 5))

        hud_y = CAM_HEIGHT + 15

        cmd_color = get_cmd_color(current_command)
        g_text = font_lg.render(f"Gesture: {current_gesture}", True, ACCENT)
        screen.blit(g_text, (panel_x, hud_y))
        hud_y += 22

        c_text = font_lg.render(f"Command: {current_command}", True, cmd_color)
        screen.blit(c_text, (panel_x, hud_y))
        hud_y += 22

        conf_text = font_md.render(f"Confidence: {current_confidence:.1%}", True, TEXT_COLOR)
        screen.blit(conf_text, (panel_x, hud_y))
        hud_y += 18
        bar_w = CAM_WIDTH - 10
        bar_h = 10
        pygame.draw.rect(screen, (40,40,60), (panel_x, hud_y, bar_w, bar_h))
        fill_w = int(bar_w * min(current_confidence, 1.0))
        bar_color = (0,255,100) if current_confidence > 0.7 else (
            (255,200,0) if current_confidence > 0.4 else (255,80,80))
        pygame.draw.rect(screen, bar_color, (panel_x, hud_y, fill_w, bar_h))
        hud_y += 20

        hist_title = font_md.render("Command History:", True, (180,180,200))
        screen.blit(hist_title, (panel_x, hud_y))
        hud_y += 18
        for cmd in reversed(list(command_history)):
            cc = get_cmd_color(cmd)
            ct = font_sm.render(f"  > {cmd}", True, cc)
            screen.blit(ct, (panel_x, hud_y))
            hud_y += 15

        help_y = SIM_HEIGHT - 45
        help_lines = ["[R] Reset  [C] Clear trail  [Q/ESC] Quit"]
        for line in help_lines:
            ht = font_sm.render(line, True, (100,100,120))
            screen.blit(ht, (panel_x, help_y))
            help_y += 14

        pygame.display.flip()
        clock.tick(FPS)

    cap.release()
    cv2.destroyAllWindows()
    detector.release()
    pygame.quit()
    print("[OK] Demo ended.")

if __name__ == "__main__":
    run_demo()
