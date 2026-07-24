# -*- coding: utf-8 -*-
"""
gesture.py - Hand Landmark Detection & Gesture Recognition
Uses MediaPipe Tasks HandLandmarker API (mediapipe >= 0.10.14).

The legacy mp.solutions.hands API was removed in mediapipe 0.10.14+.
This module uses the new Tasks API and auto-downloads the required
hand_landmarker.task model file on first run.
"""

import os
import time
import logging
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

logger = logging.getLogger(__name__)

_HERE       = os.path.dirname(os.path.abspath(__file__))
_MODEL_DIR  = os.path.join(_HERE, "model")
_MODEL_PATH = os.path.join(_MODEL_DIR, "hand_landmarker.task")
_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# MediaPipe hand connections for manual drawing
_HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # index
    (0, 9), (9, 10), (10, 11), (11, 12),      # middle
    (0, 13), (13, 14), (14, 15), (15, 16),    # ring
    (0, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (5, 9), (9, 13), (13, 17),                # palm
]


def _ensure_model() -> None:
    """Download the hand landmarker model if it is not already cached."""
    if os.path.exists(_MODEL_PATH):
        return
    os.makedirs(_MODEL_DIR, exist_ok=True)
    print("\n[Gesture] Hand landmark model not found - downloading (~5 MB)...")
    try:
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("[Gesture] Model downloaded to:", _MODEL_PATH)
        logger.info("Hand landmarker model downloaded to %s", _MODEL_PATH)
    except Exception as exc:
        logger.error("Failed to download hand landmarker model: %s", exc)
        raise RuntimeError(
            "Could not download hand_landmarker.task. "
            "Check your internet connection or download it manually from:\n"
            + _MODEL_URL
        ) from exc


class HandGestureDetector:
    """
    Wraps MediaPipe Tasks HandLandmarker to detect:
      - Index fingertip pixel coordinates
      - Whether the index finger is raised (drawing mode)
      - Peace sign (index + middle up) -> trigger recognition
      - Fist (all fingers down)        -> clear canvas
    """

    # MediaPipe landmark indices
    WRIST      = 0
    THUMB_TIP  = 4
    INDEX_TIP  = 8
    INDEX_PIP  = 6
    INDEX_MCP  = 5
    MIDDLE_TIP = 12
    MIDDLE_PIP = 10
    RING_TIP   = 16
    RING_PIP   = 14
    PINKY_TIP  = 20
    PINKY_PIP  = 18

    def __init__(
        self,
        max_hands: int = 1,
        detection_confidence: float = 0.75,
        tracking_confidence: float = 0.75,
    ):
        _ensure_model()

        base_options = mp_python.BaseOptions(model_asset_path=_MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

        self._landmarks = None   # list of NormalizedLandmark for first hand
        self._last_result = None
        self._frame_h: int = 0
        self._frame_w: int = 0
        self._t_start: float = time.perf_counter()

        logger.info(
            "HandGestureDetector ready (Tasks API, max_hands=%d, "
            "det=%.2f, track=%.2f)",
            max_hands, detection_confidence, tracking_confidence,
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def process(self, bgr_frame) -> object:
        """
        Process one BGR frame.
        Returns the raw MediaPipe HandLandmarkerResult.
        Side-effect: updates internal landmark cache.
        """
        self._frame_h, self._frame_w = bgr_frame.shape[:2]

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Timestamp in milliseconds (must be strictly increasing for VIDEO mode)
        ts_ms = int((time.perf_counter() - self._t_start) * 1000)
        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        self._last_result = result

        if result.hand_landmarks:
            self._landmarks = result.hand_landmarks[0]
        else:
            self._landmarks = None

        return result

    def draw_landmarks(self, frame, results) -> None:
        """Draw hand skeleton on *frame* in-place using OpenCV."""
        if results is None or not results.hand_landmarks:
            return

        h, w = frame.shape[:2]
        for hand_landmarks in results.hand_landmarks:
            pts = [
                (int(lm.x * w), int(lm.y * h))
                for lm in hand_landmarks
            ]
            # Connections
            for a, b in _HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (80, 200, 80), 2, cv2.LINE_AA)
            # Joints
            for pt in pts:
                cv2.circle(frame, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 5, (60, 210, 60),   1,  cv2.LINE_AA)

    def hand_detected(self) -> bool:
        """Return True if a hand is visible in the current frame."""
        return self._landmarks is not None

    def get_fingertip(self) -> "tuple | None":
        """
        Return index fingertip pixel coordinates (x, y).
        Returns None if no hand is detected.
        """
        if self._landmarks is None:
            return None
        tip = self._landmarks[self.INDEX_TIP]
        x = int(tip.x * self._frame_w)
        y = int(tip.y * self._frame_h)
        x = max(0, min(self._frame_w - 1, x))
        y = max(0, min(self._frame_h - 1, y))
        return x, y

    def is_index_up(self) -> bool:
        """Index finger tip is above its PIP joint (finger extended)."""
        if self._landmarks is None:
            return False
        return self._landmarks[self.INDEX_TIP].y < self._landmarks[self.INDEX_PIP].y

    def is_middle_up(self) -> bool:
        """Middle finger is extended."""
        if self._landmarks is None:
            return False
        return self._landmarks[self.MIDDLE_TIP].y < self._landmarks[self.MIDDLE_PIP].y

    def is_ring_up(self) -> bool:
        """Ring finger is extended."""
        if self._landmarks is None:
            return False
        return self._landmarks[self.RING_TIP].y < self._landmarks[self.RING_PIP].y

    def is_pinky_up(self) -> bool:
        """Pinky finger is extended."""
        if self._landmarks is None:
            return False
        return self._landmarks[self.PINKY_TIP].y < self._landmarks[self.PINKY_PIP].y

    def is_only_index_up(self) -> bool:
        """DRAWING gesture: Only the index finger is raised."""
        if self._landmarks is None:
            return False
        return (
            self.is_index_up()
            and not self.is_middle_up()
            and not self.is_ring_up()
            and not self.is_pinky_up()
        )

    def is_peace_sign(self) -> bool:
        """RECOGNIZE gesture: Index + Middle raised; ring + pinky folded."""
        if self._landmarks is None:
            return False
        return (
            self.is_index_up()
            and self.is_middle_up()
            and not self.is_ring_up()
            and not self.is_pinky_up()
        )

    def is_fist(self) -> bool:
        """CLEAR gesture: All four fingers (index-pinky) are folded."""
        if self._landmarks is None:
            return False
        return (
            not self.is_index_up()
            and not self.is_middle_up()
            and not self.is_ring_up()
            and not self.is_pinky_up()
        )

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def close(self) -> None:
        """Release MediaPipe resources."""
        try:
            self._landmarker.close()
        except Exception:
            pass
        logger.info("HandGestureDetector closed.")

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
