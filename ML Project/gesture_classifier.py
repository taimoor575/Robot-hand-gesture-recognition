import os
import numpy as np
from collections import deque

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
import joblib

from gesture_config import get_labels, get_commands, get_descriptions, get_num_gestures

def _load_gesture_defs():
    labels = get_labels()
    commands = get_commands()
    descriptions = get_descriptions()
    return labels, commands, descriptions, len(labels)

GESTURE_LABELS, GESTURE_COMMANDS, GESTURE_DESCRIPTIONS, NUM_GESTURES = _load_gesture_defs()

def refresh_gesture_defs():
    global GESTURE_LABELS, GESTURE_COMMANDS, GESTURE_DESCRIPTIONS, NUM_GESTURES
    GESTURE_LABELS, GESTURE_COMMANDS, GESTURE_DESCRIPTIONS, NUM_GESTURES = _load_gesture_defs()

def _rule_based_classify(features: np.ndarray) -> str | None:
    if features is None or len(features) != 42:
        return None

    pts = features.reshape(21, 2)

    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]

    fingers_up = 0
    for tip_idx, pip_idx in zip(tips, pips):
        tip_dist = np.linalg.norm(pts[tip_idx])
        pip_dist = np.linalg.norm(pts[pip_idx])
        if tip_dist > pip_dist:
            fingers_up += 1

    if fingers_up == 0:
        return "fist"
    elif fingers_up == 5:
        return "open_palm"
    elif fingers_up == 2:
        idx_up = pts[8][1] < pts[6][1]
        mid_up = pts[12][1] < pts[10][1]
        if idx_up and mid_up:
            return "peace"
    elif fingers_up == 1:
        idx_dist = np.linalg.norm(pts[8])
        thumb_dist = np.linalg.norm(pts[4])
        if idx_dist > thumb_dist:
            return "pointing"
        else:
            if pts[4][1] < 0:
                return "thumbs_up"
            else:
                return "thumbs_down"

    return None

class GestureClassifier:

    def __init__(
        self,
        smoothing_window: int = 5,
        confidence_threshold: float = 0.4,
        knn_neighbors: int = 7,
        knn_weight: float = 0.4,
        svm_weight: float = 0.6,
    ):
        self.smoothing_window = smoothing_window
        self.confidence_threshold = confidence_threshold
        self.knn_weight = knn_weight
        self.svm_weight = svm_weight

        self._history = deque(maxlen=smoothing_window)

        self.knn_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(
                n_neighbors=knn_neighbors,
                weights="distance",
                metric="euclidean",
            )),
        ])

        self.svm_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(
                kernel="rbf",
                C=10.0,
                gamma="scale",
                probability=True,
                decision_function_shape="ovr",
            )),
        ])

        self._trained = False

    def train(self, X: np.ndarray, y: np.ndarray):
        self.knn_pipeline.fit(X, y)
        self.svm_pipeline.fit(X, y)
        self._trained = True

    def predict_raw(self, features: np.ndarray) -> tuple[int, float]:
        if not self._trained:
            raise RuntimeError("Classifier not trained. Call train() first or load a model.")

        X = features.reshape(1, -1)

        knn_proba = self.knn_pipeline.predict_proba(X)[0]
        svm_proba = self.svm_pipeline.predict_proba(X)[0]

        ensemble_proba = (
            self.knn_weight * knn_proba + self.svm_weight * svm_proba
        )

        pred_idx = int(np.argmax(ensemble_proba))
        confidence = float(ensemble_proba[pred_idx])

        if confidence < self.confidence_threshold:
            rule_label = _rule_based_classify(features)
            labels = get_labels()
            if rule_label and rule_label in labels:
                pred_idx = labels.index(rule_label)
                confidence = max(confidence, self.confidence_threshold)

        return pred_idx, confidence

    def predict_smoothed(self, features: np.ndarray) -> tuple[str, str, float]:
        pred_idx, confidence = self.predict_raw(features)
        self._history.append((pred_idx, confidence))

        labels = get_labels()
        commands = get_commands()
        num_gestures = len(labels)

        vote_scores = np.zeros(num_gestures, dtype=np.float64)
        for idx, conf in self._history:
            if idx < num_gestures:
                vote_scores[idx] += conf

        smoothed_idx = int(np.argmax(vote_scores))
        smoothed_conf = vote_scores[smoothed_idx] / len(self._history)

        gesture_label = labels[smoothed_idx]
        command = commands.get(gesture_label, "STOP")

        return gesture_label, command, smoothed_conf

    def reset_smoothing(self):
        self._history.clear()

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model_data = {
            "knn_pipeline": self.knn_pipeline,
            "svm_pipeline": self.svm_pipeline,
            "knn_weight": self.knn_weight,
            "svm_weight": self.svm_weight,
            "confidence_threshold": self.confidence_threshold,
            "smoothing_window": self.smoothing_window,
        }
        joblib.dump(model_data, path)
        print(f"[✓] Model saved to {path}")

    def load(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")

        model_data = joblib.load(path)
        self.knn_pipeline = model_data["knn_pipeline"]
        self.svm_pipeline = model_data["svm_pipeline"]
        self.knn_weight = model_data["knn_weight"]
        self.svm_weight = model_data["svm_weight"]
        self.confidence_threshold = model_data["confidence_threshold"]
        self.smoothing_window = model_data["smoothing_window"]
        self._history = deque(maxlen=self.smoothing_window)
        self._trained = True
        print(f"[✓] Model loaded from {path}")
