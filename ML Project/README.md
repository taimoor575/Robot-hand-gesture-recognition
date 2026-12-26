# Robot Hand Gesture Recognition — Vision-Based Control

A real-time hand gesture recognition system that maps 12 hand gestures to robot control commands, visualized through a 2D Pygame ground robot simulation.

## Features

- **12 Gesture Classes**: Open Palm, Fist, Pointing, Peace, OK Sign, Thumbs Up/Down, Three Fingers, Four Fingers, Pinch, L-Shape, Crossed Fingers
- **KNN + SVM Ensemble Classifier** with rule-based fallback
- **Gesture Smoothing**: Rolling average over 5 frames to reduce flicker
- **Confidence Scoring**: Per-prediction confidence display
- **2D Pygame Robot Simulation**: Real-time robot movement with path trail
- **HUD Overlay**: Live gesture, command, confidence, and command history
- **Custom Data Collection**: Per-user training data via webcam

## Project Structure

```
ML Project/
├── main.py                 # Entry point — routes to demo/collect/train/test
├── hand_detector.py        # MediaPipe hand landmark extraction
├── gesture_classifier.py   # KNN+SVM ensemble + smoothing + labels
├── collector.py            # Interactive training data collector
├── trainer.py              # Model training & evaluation pipeline
├── gesture_engine.py       # Live demo with Pygame robot simulation
├── requirements.txt        # Python dependencies
├── data/
│   └── gesture_data.npz    # Collected training data (generated)
└── model/
    └── gesture_model.pkl   # Trained model (generated)
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage (3-step workflow)

### Step 1: Collect Training Data
```bash
python main.py collect
```
- Select gesture class with keys `0-9`, `a`, `b`
- Hold hand in gesture pose, press **SPACE** to record
- Collect ~200 samples per gesture class
- Press **S** to save

### Step 2: Train the Model
```bash
python main.py train
```
- Trains KNN+SVM ensemble on collected data
- Prints accuracy, confusion matrix, cross-validation scores
- Saves model to `model/gesture_model.pkl`

### Step 3: Run Live Demo
```bash
python main.py demo
```
- Shows webcam feed + 2D robot simulation side by side
- Robot responds to your hand gestures in real time

### Quick Test (Optional)
```bash
python main.py test
```
- Simple webcam view with gesture classification overlay

## Gesture-Command Mapping

| Gesture | Command | Description |
|---------|---------|-------------|
| Open Palm | STOP | Halt all movement |
| Fist | MOVE FORWARD | Forward direction |
| Pointing | MOVE BACKWARD | Reverse direction |
| Peace ✌ | TURN LEFT | Rotate counter-clockwise |
| OK Sign | TURN RIGHT | Rotate clockwise |
| Thumbs Up | SPEED UP | Increase speed |
| Thumbs Down | SPEED DOWN | Decrease speed |
| Three Fingers | TURBO / SPRINT | Max speed burst |
| Four Fingers | PATROL MODE | Auto-loop path |
| Pinch | PRECISION MODE | Slow fine-control |
| L-Shape | SCAN | 360° rotation scan |
| Crossed Fingers | EMERGENCY STOP | Full system halt |

## Technologies

- Python 3.8+
- OpenCV — Video capture & processing
- MediaPipe — Hand landmark detection (21 points × 2 = 42 features)
- Scikit-learn — KNN + SVM ensemble, StandardScaler
- Pygame — 2D robot simulation & visualization
- NumPy — Numerical computation
