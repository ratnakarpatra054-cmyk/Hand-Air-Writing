"""
recognizer.py - CNN Character Recognizer (ONNX Runtime backend)
=================================================================
* Backend: ONNX Runtime  (pip install onnxruntime)
* Model:   Lightweight CNN trained on MNIST digits 0-9
* Model file: model/mnist_cnn.onnx  (~1 MB, auto-generated on first run)

First run
---------
If model/mnist_cnn.onnx does not exist, the script trains a tiny CNN using
PyTorch (if available) and exports it to ONNX.  Subsequent launches load
the ONNX file directly - no PyTorch needed at inference time.

If neither TensorFlow nor PyTorch is installed, recognition runs in
DEMO mode and always returns '?'.  Install a trainer:

    pip install torch torchvision    (recommended - Python 3.14 compatible)
"""

import os
import sys
import logging
import numpy as np
import cv2

logger = logging.getLogger(__name__)

# Force UTF-8 output on Windows so Unicode chars in log messages don't crash.
# Print statements below use ASCII-only text to stay safe.
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_HERE      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(_HERE, "model")
ONNX_PATH  = os.path.join(MODEL_DIR, "mnist_cnn.onnx")

LABELS = [str(i) for i in range(10)]   # digits 0-9


# ==============================================================================
class CharacterRecognizer:
    """
    Digit recogniser backed by an ONNX-format CNN.
    Trains the model (PyTorch -> ONNX export) on first run.
    """

    def __init__(self):
        self._session = None
        self._labels  = LABELS
        os.makedirs(MODEL_DIR, exist_ok=True)
        self._init()

    # -- Public ----------------------------------------------------------------

    def predict(self, glyph_img: np.ndarray) -> tuple:
        """
        Predict a digit from a grayscale glyph image.

        Returns
        -------
        (digit_char, confidence_float)  e.g. ('7', 0.986)
        ('?', 0.0) when the model is unavailable.
        """
        if self._session is None:
            return "?", 0.0

        tensor = self._preprocess(glyph_img)
        if tensor is None:
            return "?", 0.0

        try:
            input_name = self._session.get_inputs()[0].name
            outputs    = self._session.run(None, {input_name: tensor})
            logits     = outputs[0][0]           # shape (10,)
            # softmax
            exp = np.exp(logits - logits.max())
            probs = exp / exp.sum()
            idx   = int(np.argmax(probs))
            conf  = float(probs[idx])
            char  = self._labels[idx] if idx < len(self._labels) else str(idx)
            return char, conf
        except Exception as exc:
            logger.error("ONNX inference failed: %s", exc)
            return "?", 0.0

    @property
    def ready(self) -> bool:
        return self._session is not None

    # -- Init ------------------------------------------------------------------

    def _init(self) -> None:
        if os.path.exists(ONNX_PATH):
            logger.info("Loading ONNX model from %s", ONNX_PATH)
            self._load_onnx()
        else:
            logger.info("No ONNX model found - training ...")
            self._train_and_export()

    def _load_onnx(self) -> None:
        try:
            import onnxruntime as ort
            self._session = ort.InferenceSession(
                ONNX_PATH,
                providers=["CPUExecutionProvider"],
            )
            logger.info("ONNX session ready. Input: %s", self._session.get_inputs()[0].shape)
        except ImportError:
            print(
                "\n[Recognizer] onnxruntime not found.\n"
                "  Install: pip install onnxruntime\n"
                "  Running in DEMO mode.\n"
            )
            self._session = None
        except Exception as exc:
            logger.error("ONNX load failed: %s", exc)
            self._session = None

    # -- Training (PyTorch) ----------------------------------------------------

    def _train_and_export(self) -> None:
        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim
            from torchvision import datasets, transforms
            from torch.utils.data import DataLoader

            print("\n" + "=" * 62)
            print("  First-run training: MNIST CNN  (PyTorch -> ONNX export)")
            print("  ~2-3 minutes.  Model saved to model/mnist_cnn.onnx")
            print("  Subsequent launches skip this step.")
            print("=" * 62 + "\n")

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print("  Device: {}".format(device))

            # -- Data ----------------------------------------------------------
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ])
            data_dir = os.path.join(MODEL_DIR, "mnist_data")
            train_ds = datasets.MNIST(data_dir, train=True,  download=True, transform=transform)
            test_ds  = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
            train_dl = DataLoader(train_ds, batch_size=256, shuffle=True,  num_workers=0)
            test_dl  = DataLoader(test_ds,  batch_size=512, shuffle=False, num_workers=0)

            # -- Model ---------------------------------------------------------
            class MnistCNN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.features = nn.Sequential(
                        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
                        nn.BatchNorm2d(32),
                        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
                        nn.MaxPool2d(2), nn.Dropout(0.25),

                        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                        nn.BatchNorm2d(64),
                        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
                        nn.MaxPool2d(2), nn.Dropout(0.25),
                    )
                    self.classifier = nn.Sequential(
                        nn.Flatten(),
                        nn.Linear(64 * 7 * 7, 256), nn.ReLU(),
                        nn.Dropout(0.5),
                        nn.Linear(256, 10),
                    )

                def forward(self, x):
                    return self.classifier(self.features(x))

            model = MnistCNN().to(device)
            optimizer = optim.Adam(model.parameters(), lr=1e-3)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
            criterion = nn.CrossEntropyLoss()

            # -- Train ---------------------------------------------------------
            best_acc = 0.0
            for epoch in range(1, 13):
                model.train()
                total_loss = 0.0
                for xb, yb in train_dl:
                    xb, yb = xb.to(device), yb.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                scheduler.step()

                # Evaluate
                model.eval()
                correct = 0
                with torch.no_grad():
                    for xb, yb in test_dl:
                        xb, yb = xb.to(device), yb.to(device)
                        preds = model(xb).argmax(dim=1)
                        correct += (preds == yb).sum().item()
                acc = correct / len(test_ds)
                best_acc = max(best_acc, acc)
                print("  Epoch {:2d}  loss={:.4f}  acc={:.2f}%".format(
                    epoch, total_loss / len(train_dl), acc * 100))

                if acc >= 0.993:   # early stop at 99.3%
                    print("  Early stop - target accuracy reached.")
                    break

            print("\n  Best accuracy: {:.2f}%".format(best_acc * 100))

            # -- ONNX export ---------------------------------------------------
            # PyTorch 2.13+ uses the dynamo exporter by default (needs onnxscript).
            # We force the legacy TorchScript exporter (dynamo=False) which is
            # self-contained and does not require onnxscript.
            model.eval()
            dummy = torch.zeros(1, 1, 28, 28, device=device)
            export_kwargs = dict(
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=11,
            )
            try:
                # PyTorch >= 2.13: pass dynamo=False to use legacy exporter
                torch.onnx.export(model, dummy, ONNX_PATH, dynamo=False, **export_kwargs)
            except TypeError:
                # Older PyTorch: dynamo kwarg doesn't exist, use plain export
                torch.onnx.export(model, dummy, ONNX_PATH, **export_kwargs)
            print("  ONNX model saved to {}\n".format(ONNX_PATH))

            # Load the freshly exported model for immediate use
            self._load_onnx()

        except ImportError:
            print(
                "\n[Recognizer] PyTorch / torchvision not found.\n"
                "  Install: pip install torch torchvision\n"
                "  Running in DEMO mode until you install a trainer.\n"
            )
            self._session = None
        except Exception as exc:
            logger.error("Training/export failed: %s", exc)
            self._session = None

    # -- Pre-processing --------------------------------------------------------

    def _preprocess(self, glyph_img: np.ndarray):
        """
        Convert raw glyph -> float32 tensor (1, 1, 28, 28) normalised as MNIST.
        Handles grayscale and BGR inputs.
        """
        if glyph_img is None or glyph_img.size == 0:
            return None

        if glyph_img.ndim == 3:
            glyph_img = cv2.cvtColor(glyph_img, cv2.COLOR_BGR2GRAY)

        resized = cv2.resize(glyph_img, (28, 28), interpolation=cv2.INTER_AREA)

        # Normalise the same way torchvision MNIST does: (x - 0.1307) / 0.3081
        tensor = resized.astype("float32") / 255.0
        tensor = (tensor - 0.1307) / 0.3081

        # Shape: (1, 1, 28, 28)  - batch x channels x H x W
        tensor = tensor[np.newaxis, np.newaxis, :, :]
        return tensor
