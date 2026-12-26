import sys
import os

def run_test():
    import cv2
    from hand_detector import HandDetector
    from gesture_classifier import GestureClassifier
    from gesture_config import get_labels, get_commands

    model_path = os.path.join("model", "gesture_model.pkl")
    has_model = os.path.exists(model_path)

    detector = HandDetector()
    classifier = None
    if has_model:
        classifier = GestureClassifier()
        classifier.load(model_path)
        print("[OK] Model loaded for test mode.")
    else:
        print("[WARN] No trained model found. Showing hand detection only.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam!")
        return

    print("[TEST] Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        results = detector.detect(frame)
        features = detector.extract_features(results)
        frame = detector.draw_landmarks(frame, results)

        if features is not None and classifier:
            gesture, command, conf = classifier.predict_smoothed(features)
            cv2.putText(frame, f"Gesture: {gesture}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 200), 2)
            cv2.putText(frame, f"Command: {command}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.putText(frame, f"Confidence: {conf:.1%}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        elif features is not None:
            cv2.putText(frame, "Hand Detected (no model)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No hand detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Gesture Test", frame)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.release()

def main():
    if len(sys.argv) >= 2:
        choice = sys.argv[1].strip().lower()
        mode_map = {"1": "demo", "2": "collect", "3": "train", "4": "test"}
        mode = mode_map.get(choice, choice)

        if mode == "demo":
            print("\n[>>>] Starting LIVE DEMO mode...\n")
            from gesture_engine import run_demo
            run_demo()
        elif mode == "collect":
            print("\n[>>>] Starting DATA COLLECTION mode...\n")
            from collector import run_collector
            run_collector()
        elif mode == "train":
            print("\n[>>>] Starting MODEL TRAINING mode...\n")
            from trainer import run_trainer
            run_trainer()
        elif mode == "test":
            print("\n[>>>] Starting TEST mode...\n")
            run_test()
        else:
            print(f"\n[ERROR] Unknown mode: '{choice}'")
            print("  Valid modes: demo, collect, train, test")
            sys.exit(1)
    else:
        from dashboard import run_dashboard
        run_dashboard()

if __name__ == "__main__":
    main()
