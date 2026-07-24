# Hand Air Writing Recognition

Write digits **0–9** in the air with your index finger and watch a CNN identify them in real-time.

---

## Features

| Feature | Description |
|---|---|
| Real-time hand tracking | MediaPipe Hands at 30+ FPS |
| Smooth drawing | EMA-filtered fingertip cursor |
| Gesture controls | Index / Peace / Fist gestures |
| CNN recognition | MNIST-trained Keras CNN (≥99% accuracy) |
| Auto-training | Model trained on first launch, saved for reuse |
| Recognition history | Running strip of all predicted characters |

---

## Gestures

| Gesture | Action |
|---|---|
| ☝ Index finger up | **Draw** on the virtual canvas |
| ✌ Peace sign (hold ~0.7 s) | **Recognize** and clear canvas |
| ✊ Fist (hold ~0.7 s) | **Clear** canvas |
| Lower finger after drawing | Auto-recognize after ~0.7 s |

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `SPACE` | Recognize now |
| `C` | Clear canvas |
| `Q` / `ESC` | Quit |

---

## Requirements

- Python 3.9+
- Webcam

## Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python "Air writing.py"
```

> **First launch**: The app will automatically download MNIST and train a CNN
> (~2 minutes). The trained model is saved to `model/mnist_cnn.h5` and reused
> on all subsequent runs.

---

## Project Structure

```
Hand Air W.R/
├── Air writing.py   ← Main application
├── gesture.py       ← MediaPipe hand tracking
├── canvas.py        ← Virtual drawing canvas
├── recognizer.py    ← CNN model & inference
├── requirements.txt
├── README.md
├── model/
│   └── mnist_cnn.h5 ← Auto-generated on first run
└── air_writing.log  ← Application log (auto-created)
```

---

## Tips for Best Results

1. **Lighting**: Ensure your hand is well-lit against a contrasting background.
2. **Write clearly**: Make digits similar to how you'd write them on paper.
3. **One digit at a time**: Recognize each digit before starting the next.
4. **Camera distance**: Keep your hand 40–60 cm from the camera.
5. **Speed**: Write at a natural, moderate pace for smooth stroke capture.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Webcam not found | Check that your camera is connected and not in use by another app |
| Low FPS | Reduce camera resolution in `Air writing.py` (`CAP_PROP_FRAME_WIDTH`) |
| Poor recognition | Write larger, slower digits and ensure good contrast |
| TensorFlow error | Run `pip install tensorflow` inside your virtual environment |
