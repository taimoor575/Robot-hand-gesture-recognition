import os, cv2, numpy as np, time
from hand_detector import HandDetector
from gesture_config import get_labels, get_commands

DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "gesture_data.npz")
SAMPLES_TARGET = 200
CAPTURE_DELAY = 0.05

C_HL = (0, 255, 200)
C_REC = (0, 0, 255)
C_RDY = (0, 200, 100)
C_HDR = (255, 200, 50)
C_W = (255, 255, 255)

def _get_key_for_index(i):
    if i < 10:
        return str(i)
    return chr(ord('a') + i - 10)

def _get_index_from_key(key, max_idx):
    if ord('0') <= key <= ord('9'):
        idx = key - ord('0')
        return idx if idx < max_idx else -1
    if ord('a') <= key <= ord('z'):
        idx = 10 + (key - ord('a'))
        return idx if idx < max_idx else -1
    return -1

def _save_data(all_features, gesture_labels):
    X_list, y_list = [], []
    for ci, fl in all_features.items():
        for f in fl:
            X_list.append(f); y_list.append(ci)
    if not X_list:
        print("[!] No data to save."); return
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez(DATA_FILE, X=np.array(X_list, dtype=np.float32), y=np.array(y_list, dtype=np.int32))
    print(f"[OK] Saved {len(X_list)} samples to {DATA_FILE}")
    for i, lb in enumerate(gesture_labels):
        print(f"  {'Y' if len(all_features[i])>=SAMPLES_TARGET else 'N'} {lb}: {len(all_features[i])}")

def run_collector():
    gesture_labels = get_labels()
    gesture_commands = get_commands()
    num_gestures = len(gesture_labels)

    print("="*60 + "\n  GESTURE DATA COLLECTOR\n" + "="*60)
    print(f"  Configured gestures: {num_gestures}")
    detector = HandDetector()
    all_features = {i: [] for i in range(num_gestures)}

    if os.path.exists(DATA_FILE):
        d = np.load(DATA_FILE, allow_pickle=True)
        for f, l in zip(d["X"], d["y"]):
            idx = int(l)
            if idx < num_gestures:
                all_features[idx].append(f)
        print(f"[OK] Loaded {len(d['X'])} existing samples")

    sel, recording, last_t = 0, False, 0
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam!"); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        results = detector.detect(frame)
        features = detector.extract_features(results)
        frame = detector.draw_landmarks(frame, results)
        bbox = detector.get_hand_bbox(frame, results)
        if bbox:
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                          C_REC if recording else C_RDY, 2)

        if recording and features is not None:
            now = time.time()
            if now - last_t >= CAPTURE_DELAY:
                all_features[sel].append(features.copy()); last_t = now

        ov = frame.copy()
        panel_w = 340
        cv2.rectangle(ov, (0, 0), (panel_w, h), (0,0,0), -1)
        frame = cv2.addWeighted(ov, 0.6, frame, 0.4, 0)
        cv2.putText(frame, "GESTURE COLLECTOR", (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, C_HDR, 2)

        yo = 60
        max_visible = min(num_gestures, 18)
        scroll_start = max(0, sel - max_visible // 2)
        scroll_end = min(num_gestures, scroll_start + max_visible)
        if scroll_end - scroll_start < max_visible:
            scroll_start = max(0, scroll_end - max_visible)

        if scroll_start > 0:
            cv2.putText(frame, f"  ... {scroll_start} more above", (10, yo),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100,100,100), 1)
            yo += 18

        for i in range(scroll_start, scroll_end):
            lb = gesture_labels[i]
            cnt = len(all_features[i])
            ks = _get_key_for_index(i)
            pf = ">" if i == sel else " "
            c = C_HL if i == sel else C_W
            cc = (100,255,100) if cnt >= SAMPLES_TARGET else (100,100,255)
            cv2.putText(frame, f"{pf}[{ks}] {lb}", (10, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1)
            cv2.putText(frame, f"({cnt})", (270, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.38, cc, 1)
            yo += 22

        if scroll_end < num_gestures:
            cv2.putText(frame, f"  ... {num_gestures - scroll_end} more below", (10, yo),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100,100,100), 1)
            yo += 18

        yo += 10
        st = "RECORDING" if recording else "READY"
        cv2.putText(frame, f"Status: {st}", (10, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_REC if recording else C_RDY, 2)
        yo += 25
        cv2.putText(frame, f"Class: {gesture_labels[sel]}", (10, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_HL, 1)
        yo += 22
        cmd = gesture_commands.get(gesture_labels[sel], "N/A")
        cv2.putText(frame, f"Cmd: {cmd}", (10, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
        yo += 30
        total = sum(len(v) for v in all_features.values())
        cv2.putText(frame, f"Total: {total}", (10, yo), cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_W, 1)
        hs = "Hand: DETECTED" if features is not None else "Hand: NOT FOUND"
        hc = (0,255,0) if features is not None else (0,0,255)
        cv2.putText(frame, hs, (w-220, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hc, 2)

        cv2.imshow("Gesture Data Collector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27): break
        elif key == ord(' '):
            recording = not recording
            print(f"[{'REC' if recording else 'STOP'}] {gesture_labels[sel]}")
        elif key == ord('s'): _save_data(all_features, gesture_labels)
        elif key == ord('r'):
            all_features = {i: [] for i in range(num_gestures)}; print("[!] Reset.")
        else:
            idx = _get_index_from_key(key, num_gestures)
            if idx >= 0:
                sel = idx; recording = False

    cap.release(); cv2.destroyAllWindows(); detector.release()
    total = sum(len(v) for v in all_features.values())
    if total > 0:
        print(f"\nSave {total} samples? (y/n)")
        if input().strip().lower() == 'y': _save_data(all_features, gesture_labels)

if __name__ == "__main__":
    run_collector()
