import os
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
from gesture_classifier import GestureClassifier
from gesture_config import get_labels

DATA_FILE = os.path.join("data", "gesture_data.npz")
MODEL_DIR = "model"
MODEL_FILE = os.path.join(MODEL_DIR, "gesture_model.pkl")

def print_separator(title=""):
    print("\n" + "=" * 60)
    if title:
        print(f"  {title}")
        print("=" * 60)

def run_trainer():

    print_separator("GESTURE MODEL TRAINER")

    if not os.path.exists(DATA_FILE):
        print(f"[ERROR] Data file not found: {DATA_FILE}")
        print("  Run collector.py first to collect training data.")
        return

    data = np.load(DATA_FILE, allow_pickle=True)
    X = data["X"]
    y = data["y"]

    print(f"[OK] Loaded {len(X)} samples, {len(np.unique(y))} classes")

    print_separator("CLASS DISTRIBUTION")
    gesture_labels = get_labels()
    for i, label in enumerate(gesture_labels):
        count = np.sum(y == i)
        bar = "#" * min(int(count / 5), 40)
        print(f"  {i:2d}. {label:18s} : {count:4d} samples  {bar}")

    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        print("[ERROR] Need at least 2 gesture classes. Collect more data.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[OK] Train: {len(X_train)}, Test: {len(X_test)}")

    print_separator("TRAINING")
    classifier = GestureClassifier(
        smoothing_window=5,
        confidence_threshold=0.4,
        knn_neighbors=7,
        knn_weight=0.4,
        svm_weight=0.6,
    )

    print("  Training KNN + SVM ensemble...")
    classifier.train(X_train, y_train)
    print("  [OK] Training complete!")

    print_separator("EVALUATION ON TEST SET")

    y_pred = []
    y_conf = []
    for feat in X_test:
        idx, conf = classifier.predict_raw(feat)
        y_pred.append(idx)
        y_conf.append(conf)

    y_pred = np.array(y_pred)
    y_conf = np.array(y_conf)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Overall Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(f"  Avg Confidence:   {np.mean(y_conf):.4f}")

    present_labels = sorted(np.unique(np.concatenate([y_test, y_pred])))
    gesture_labels = get_labels()
    target_names = [gesture_labels[i] if i < len(gesture_labels) else f"class_{i}" for i in present_labels]
    print("\n" + classification_report(
        y_test, y_pred,
        labels=present_labels,
        target_names=target_names,
        digits=3,
    ))

    print_separator("CONFUSION MATRIX")
    cm = confusion_matrix(y_test, y_pred, labels=present_labels)
    header = "         " + " ".join(f"{i:4d}" for i in present_labels)
    print(header)
    for i, row in zip(present_labels, cm):
        row_str = " ".join(f"{v:4d}" for v in row)
        print(f"  {i:2d}  | {row_str}")

    print_separator("CROSS-VALIDATION (5-fold)")

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10.0, gamma="scale")),
    ])
    cv_scores = cross_val_score(svm_pipe, X, y, cv=5, scoring="accuracy")
    print(f"  Fold Scores: {cv_scores}")
    print(f"  Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

    print_separator("SAVING MODEL")
    classifier.save(MODEL_FILE)
    print(f"  Model saved to: {MODEL_FILE}")

    import json
    metrics = {
        "accuracy": round(acc * 100, 2),
        "avg_confidence": round(float(np.mean(y_conf)) * 100, 2),
        "cv_mean": round(float(cv_scores.mean()) * 100, 2),
        "cv_std": round(float(cv_scores.std()) * 100, 2),
        "num_samples": int(len(X)),
        "num_classes": int(len(np.unique(y))),
    }
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved to: {metrics_path}")
    print("\n[DONE] Training pipeline complete!")

if __name__ == "__main__":
    run_trainer()
