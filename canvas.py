"""
canvas.py – Virtual Drawing Canvas
Maintains a black NumPy array as the drawing surface.
Tracks finger strokes and exports cropped, preprocessed glyphs for the CNN.
"""

import logging
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class DrawingCanvas:
    """
    A black (height × width) BGR canvas that records fingertip strokes.

    Drawing colours are pure white so the CNN preprocessing step (which
    expects white strokes on a black background, matching MNIST convention)
    requires no inversion.
    """

    _BRUSH_RADIUS   = 14           # pixels, half-stroke width
    _STROKE_COLOR   = (255, 255, 255)  # white strokes
    _DISPLAY_COLOR  = (255, 140, 0)    # vivid blue-orange for the overlay
    _GLYPH_SIZE     = 28           # CNN input size (px)
    _GLYPH_PADDING  = 0.20         # fractional padding around bounding box

    def __init__(self, width: int, height: int):
        self.width  = width
        self.height = height

        self._canvas: np.ndarray = self._blank()
        self._prev_pt: tuple | None = None
        self.has_content: bool = False

        logger.debug("DrawingCanvas created (%dx%d)", width, height)

    # ── Drawing API ────────────────────────────────────────────────────────────

    def draw(self, point: tuple[int, int]) -> None:
        """
        Draw a circular brush stroke at *point* and a connecting line from the
        previous point.  Coordinates are clamped to canvas bounds.
        """
        x, y = self._clamp(point)

        cv2.circle(self._canvas, (x, y), self._BRUSH_RADIUS, self._STROKE_COLOR, -1)

        if self._prev_pt is not None:
            cv2.line(
                self._canvas,
                self._prev_pt,
                (x, y),
                self._STROKE_COLOR,
                self._BRUSH_RADIUS * 2,
            )

        self._prev_pt   = (x, y)
        self.has_content = True

    def lift_pen(self) -> None:
        """Signal that the drawing instrument has been lifted (break current stroke)."""
        self._prev_pt = None

    def clear(self) -> None:
        """Reset the canvas to fully black and remove all strokes."""
        self._canvas     = self._blank()
        self._prev_pt    = None
        self.has_content = False
        logger.debug("Canvas cleared.")

    # ── Export ─────────────────────────────────────────────────────────────────

    def get_glyph(self, target_size: int = _GLYPH_SIZE) -> np.ndarray | None:
        """
        Crop the drawn glyph from the canvas, make it square, pad it, and
        resize to *target_size* × *target_size* (grayscale uint8).

        Returns None if the canvas is empty.
        """
        gray = cv2.cvtColor(self._canvas, cv2.COLOR_BGR2GRAY)
        coords = cv2.findNonZero(gray)
        if coords is None:
            return None

        x, y, w, h = cv2.boundingRect(coords)

        # Add fractional padding
        pad = int(max(w, h) * self._GLYPH_PADDING)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(self.width,  x + w + pad)
        y2 = min(self.height, y + h + pad)

        glyph = gray[y1:y2, x1:x2]
        if glyph.size == 0:
            return None

        # Make square (pad shorter side symmetrically)
        gh, gw = glyph.shape
        if gw > gh:
            delta = gw - gh
            glyph = cv2.copyMakeBorder(
                glyph, delta // 2, delta - delta // 2, 0, 0,
                cv2.BORDER_CONSTANT, value=0,
            )
        elif gh > gw:
            delta = gh - gw
            glyph = cv2.copyMakeBorder(
                glyph, 0, 0, delta // 2, delta - delta // 2,
                cv2.BORDER_CONSTANT, value=0,
            )

        # Resize
        glyph = cv2.resize(glyph, (target_size, target_size), interpolation=cv2.INTER_AREA)
        return glyph

    def get_display(self) -> np.ndarray:
        """Return a copy of the raw canvas (BGR, white strokes on black)."""
        return self._canvas.copy()

    def get_colored_overlay(self, frame: np.ndarray, opacity: float = 0.75) -> np.ndarray:
        """
        Composite the canvas strokes (rendered in *_DISPLAY_COLOR*) onto
        *frame* using alpha blending.  Only non-zero pixels are composited so
        the webcam feed shows through the empty parts of the canvas.

        If the canvas size differs from the frame (e.g. after a resolution
        change), the canvas is scaled to match before blending.
        """
        fh, fw = frame.shape[:2]
        canvas = self._canvas

        # Guard: resize canvas overlay if dimensions don't match the live frame
        if canvas.shape[0] != fh or canvas.shape[1] != fw:
            canvas = cv2.resize(canvas, (fw, fh), interpolation=cv2.INTER_LINEAR)

        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        mask_3 = cv2.merge([mask, mask, mask])

        colored = np.zeros((fh, fw, 3), dtype=np.uint8)
        colored[mask > 0] = self._DISPLAY_COLOR  # single-color strokes

        blended = cv2.addWeighted(frame, 1.0 - opacity, colored, opacity, 0)
        result = np.where(mask_3 > 0, blended, frame)
        return result

    # ── Private helpers ────────────────────────────────────────────────────────

    def _blank(self) -> np.ndarray:
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def _clamp(self, point: tuple[int, int]) -> tuple[int, int]:
        x, y = point
        x = max(0, min(self.width  - 1, x))
        y = max(0, min(self.height - 1, y))
        return x, y
