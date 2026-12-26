import os
import cv2
import numpy as np
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarksConnections = mp.tasks.vision.HandLandmarksConnections
RunningMode = mp.tasks.vision.RunningMode
draw_landmarks = mp.tasks.vision.drawing_utils.draw_landmarks
DrawingSpec = mp.tasks.vision.drawing_utils.DrawingSpec

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "model", "hand_landmarker.task"
)

class HandDetector:

    NUM_LANDMARKS = 21
    NUM_FEATURES = NUM_LANDMARKS * 2

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.6,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Hand landmarker model not found: {model_path}\n"
                "Download it from: https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            running_mode=RunningMode.VIDEO,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0

        self._landmark_style = DrawingSpec(color=(0, 255, 200), thickness=2, circle_radius=2)
        self._connection_style = DrawingSpec(color=(0, 180, 255), thickness=2)
        self._hand_connections = HandLandmarksConnections.HAND_CONNECTIONS

    def detect(self, frame: np.ndarray):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self._timestamp_ms += 33
        result = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)
        return result

    def extract_features(self, result) -> np.ndarray | None:
        if not result or not result.hand_landmarks:
            return None

        hand_lms = result.hand_landmarks[0]
        landmarks = []
        for lm in hand_lms:
            landmarks.append([lm.x, lm.y])

        landmarks = np.array(landmarks, dtype=np.float32)

        wrist = landmarks[0].copy()
        landmarks -= wrist

        max_dist = np.max(np.linalg.norm(landmarks, axis=1))
        if max_dist > 0:
            landmarks /= max_dist

        return landmarks.flatten()

    def draw_landmarks(self, frame: np.ndarray, result) -> np.ndarray:
        if result and result.hand_landmarks:
            h, w, _ = frame.shape
            for hand_lms in result.hand_landmarks:
                for conn in self._hand_connections:
                    start = hand_lms[conn.start]
                    end = hand_lms[conn.end]
                    x1, y1 = int(start.x * w), int(start.y * h)
                    x2, y2 = int(end.x * w), int(end.y * h)
                    cv2.line(frame, (x1, y1), (x2, y2),
                             self._connection_style.color,
                             self._connection_style.thickness)

                for lm in hand_lms:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy),
                               self._landmark_style.circle_radius,
                               self._landmark_style.color,
                               self._landmark_style.thickness)
        return frame

    def get_hand_bbox(self, frame: np.ndarray, result) -> tuple | None:
        if not result or not result.hand_landmarks:
            return None

        h, w, _ = frame.shape
        hand_lms = result.hand_landmarks[0]

        x_coords = [lm.x * w for lm in hand_lms]
        y_coords = [lm.y * h for lm in hand_lms]

        margin = 20
        x_min = max(0, int(min(x_coords)) - margin)
        y_min = max(0, int(min(y_coords)) - margin)
        x_max = min(w, int(max(x_coords)) + margin)
        y_max = min(h, int(max(y_coords)) + margin)

        return (x_min, y_min, x_max, y_max)

    def release(self):
        self.landmarker.close()
