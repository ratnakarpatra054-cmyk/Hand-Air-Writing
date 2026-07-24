# -*- coding: utf-8 -*-
"""
Air writing.py – Hand Air Writing Recognition System
Main application entry point.

Controls:
  ☝  Index finger up               → Draw on the virtual canvas
  ✌  Peace sign (hold ~0.7 s)      → Recognize and clear canvas
  ✊  Fist (hold ~0.7 s)            → Clear canvas
  SPACE                             → Recognize now
  C                                 → Clear canvas
  Q / ESC                           → Quit

Gestures are debounced to avoid accidental triggers.
"""

import sys
import os
os.environ.setdefault("PYTHONUTF8", "1")  # Ensure UTF-8 I/O on Windows

import time
import logging
from enum import Enum, auto

import cv2
import numpy as np

# ── Logging setup ──────────────────────────────────────────────────────────────
# Detailed logs go to file; INFO+ goes to stdout.
# No sensitive or personal data is logged.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "air_writing.log"),
            encoding="utf-8",
        ),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("AirWriting")

from gesture import HandGestureDetector
from canvas import DrawingCanvas
from recognizer import CharacterRecognizer


# ══════════════════════════════════════════════════════════════════════════════
# Application state machine
# ══════════════════════════════════════════════════════════════════════════════
class AppState(Enum):
    IDLE         = auto()
    DRAWING      = auto()
    RECOGNIZING  = auto()   # brief intermediate state during inference
    RESULT       = auto()   # showing recognition result


# ══════════════════════════════════════════════════════════════════════════════
# UI / Display constants
# ══════════════════════════════════════════════════════════════════════════════
WINDOW_NAME = "Hand Air Writing Recognition"

# BGR colours
C_WHITE  = (255, 255, 255)
C_BLACK  = (  0,   0,   0)
C_GOLD   = (  0, 210, 255)
C_GREEN  = ( 60, 210,  60)
C_ORANGE = (  0, 150, 255)
C_RED    = ( 50,  50, 220)
C_BLUE   = (255, 160,  30)
C_CYAN   = (230, 210,   0)
C_PANEL  = ( 18,  18,  28)   # dark panel background

FONT      = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

# Gesture debounce thresholds (frames)
PEACE_TRIGGER_FRAMES = 20   # ≈0.67 s at 30 fps
FIST_TRIGGER_FRAMES  = 20

# Auto-trigger when finger lifts after drawing
LIFT_TRIGGER_FRAMES  = 20   # frames index must stay down after drawing

# EMA smoothing for fingertip cursor
ALPHA_SMOOTH = 0.45

# How long (s) to display the result before returning to IDLE
RESULT_DURATION = 3.5


# ══════════════════════════════════════════════════════════════════════════════
# Overlay helpers
# ══════════════════════════════════════════════════════════════════════════════

def _panel(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
           alpha: float = 0.78, color=C_PANEL) -> np.ndarray:
    """Draw a semi-transparent filled rectangle on *frame*."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)


def _text(frame: np.ndarray, txt: str, pos: tuple,
          scale: float = 0.6, color=C_WHITE, thickness: int = 1,
          font=FONT) -> None:
    cv2.putText(frame, txt, pos, font, scale, C_BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, txt, pos, font, scale, color,   thickness,     cv2.LINE_AA)


def _progress_bar(frame: np.ndarray, cx: int, y: int, width: int,
                  fraction: float, color=C_GREEN, label: str = "") -> None:
    """Draw a centred horizontal progress bar."""
    x1 = cx - width // 2
    x2 = cx + width // 2
    h  = 18
    cv2.rectangle(frame, (x1, y), (x2, y + h), C_PANEL, -1)
    cv2.rectangle(frame, (x1, y), (x2, y + h), color, 1)
    fill = int((x2 - x1) * fraction)
    if fill > 0:
        cv2.rectangle(frame, (x1, y), (x1 + fill, y + h), color, -1)
    if label:
        (tw, _), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        _text(frame, label, (cx - tw // 2, y + 13), 0.45, C_WHITE, 1)


# ══════════════════════════════════════════════════════════════════════════════
# Main Application
# ══════════════════════════════════════════════════════════════════════════════

class AirWritingApp:
    """Orchestrates webcam input, hand tracking, canvas drawing, and recognition."""

    def __init__(self):
        # ── Recognizer (may trigger first-run training) ────────────────────
        print("\n[AirWriting] Initialising character recognizer …")
        self._rec = CharacterRecognizer()

        # ── Webcam ────────────────────────────────────────────────────────
        # On Windows DirectShow (CAP_DSHOW) is more reliable than MSMF.
        # We warm up the camera BEFORE setting resolution so the driver
        # does not stall trying to switch modes on the first frame.
        self._cap = self._open_camera()

        # Warm-up: get the first valid frame at default resolution
        frame = self._warmup_camera()
        if frame is None:
            logger.error("Webcam opened but returned no valid frames – exiting.")
            self._cap.release()
            sys.exit(1)

        # Now it is safe to request a higher resolution
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

        # Read a fresh frame AFTER resolution change so canvas uses the
        # actual live-stream dimensions (may differ from warm-up frame).
        for _ in range(10):
            ok2, fresh = self._cap.read()
            if ok2 and fresh is not None and fresh.size > 0 and fresh.max() > 10:
                frame = fresh
                break

        fh, fw = frame.shape[:2]
        logger.info("Canvas/frame size set to %d x %d", fw, fh)

        # ── Sub-systems ───────────────────────────────────────────────────
        self._gesture = HandGestureDetector()
        self._canvas  = DrawingCanvas(fw, fh)

        # ── State ─────────────────────────────────────────────────────────
        self._state: AppState = AppState.IDLE

        # Smoothed cursor
        self._sx, self._sy = fw // 2, fh // 2

        # Pen tracking
        self._prev_draw_pt = None

        # Debounce counters
        self._peace_frames = 0
        self._fist_frames  = 0
        self._lift_frames  = 0

        # Recognition result
        self._result_char: str   = ""
        self._result_conf: float = 0.0
        self._result_ts:   float = 0.0
        self._glyph_preview: np.ndarray | None = None

        # History of recognised characters (up to 20)
        self._history: list[str] = []

        # FPS tracking
        self._fps_buf: list[float] = []
        self._t_last  = time.perf_counter()

    # ── Public entry point ─────────────────────────────────────────────────────

    def run(self) -> None:
        """Start the main processing loop."""
        logger.info("Main loop started. Press Q / ESC to quit.")
        print("\n[AirWriting] App running. Use gestures or keyboard to interact.")

        missed = 0
        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                missed += 1
                if missed > 30:
                    logger.error("Camera stopped delivering frames – exiting.")
                    break
                time.sleep(0.02)
                continue
            missed = 0

            frame = cv2.flip(frame, 1)   # mirror for natural writing

            fps = self._calc_fps()

            # ── Hand processing ──────────────────────────────────────────
            mp_results = self._gesture.process(frame)
            tip        = self._gesture.get_fingertip()

            # ── State machine update ─────────────────────────────────────
            self._update_state(tip)

            # ── Drawing ──────────────────────────────────────────────────
            self._handle_drawing(tip)

            # ── Compose display ──────────────────────────────────────────
            display = self._render(frame, mp_results, tip, fps)

            cv2.imshow(WINDOW_NAME, display)

            # ── Keyboard ─────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):     # Q or Esc
                break
            elif key == ord("c"):
                self._clear()
            elif key == ord(" "):
                self._recognize()

        self._cleanup()

    # ── State machine ──────────────────────────────────────────────────────────

    def _update_state(self, tip) -> None:
        only_index = self._gesture.is_only_index_up()
        peace      = self._gesture.is_peace_sign()
        fist       = self._gesture.is_fist()
        hand       = self._gesture.hand_detected()

        # ── Result timeout ────────────────────────────────────────────────
        if self._state == AppState.RESULT:
            if time.perf_counter() - self._result_ts >= RESULT_DURATION:
                self._state = AppState.IDLE
            return   # don't interrupt result display with gesture logic

        # ── Fist → clear ──────────────────────────────────────────────────
        if fist and hand:
            self._fist_frames += 1
            if self._fist_frames >= FIST_TRIGGER_FRAMES:
                self._fist_frames = 0
                self._clear()
                return
        else:
            self._fist_frames = 0

        # ── Peace → recognize ─────────────────────────────────────────────
        if peace and self._canvas.has_content:
            self._peace_frames += 1
            if self._peace_frames >= PEACE_TRIGGER_FRAMES:
                self._peace_frames = 0
                self._recognize()
                return
        else:
            self._peace_frames = 0

        # ── Drawing / Idle transition ─────────────────────────────────────
        if only_index and tip is not None:
            self._state       = AppState.DRAWING
            self._lift_frames = 0
        elif self._state == AppState.DRAWING and not only_index:
            # Finger was lowered after drawing – auto-trigger after N frames
            self._lift_frames += 1
            if self._lift_frames >= LIFT_TRIGGER_FRAMES and self._canvas.has_content:
                self._recognize()
            else:
                if not hand:
                    self._state = AppState.IDLE
        else:
            self._state       = AppState.IDLE
            self._lift_frames = 0

    # ── Drawing ────────────────────────────────────────────────────────────────

    def _handle_drawing(self, tip) -> None:
        if self._state == AppState.DRAWING and tip is not None:
            # EMA smoothing
            self._sx = int(ALPHA_SMOOTH * tip[0] + (1 - ALPHA_SMOOTH) * self._sx)
            self._sy = int(ALPHA_SMOOTH * tip[1] + (1 - ALPHA_SMOOTH) * self._sy)
            pt = (self._sx, self._sy)
            self._canvas.draw(pt)
            self._prev_draw_pt = pt
        else:
            self._canvas.lift_pen()
            self._prev_draw_pt = None

    # ── Recognition ────────────────────────────────────────────────────────────

    def _recognize(self) -> None:
        if not self._canvas.has_content:
            return

        self._state = AppState.RECOGNIZING
        glyph = self._canvas.get_glyph(target_size=28)
        if glyph is None:
            self._state = AppState.IDLE
            return

        # Save scaled-up preview
        self._glyph_preview = cv2.resize(glyph, (120, 120), interpolation=cv2.INTER_NEAREST)

        char, conf = self._rec.predict(glyph)
        self._result_char = char
        self._result_conf = conf
        self._result_ts   = time.perf_counter()

        if char != "?":
            self._history.append(char)
            if len(self._history) > 20:
                self._history.pop(0)

        logger.info("Recognized '%s'  confidence=%.2f%%", char, conf * 100)

        self._canvas.clear()
        self._state = AppState.RESULT

    # ── Clear ──────────────────────────────────────────────────────────────────

    def _clear(self) -> None:
        self._canvas.clear()
        self._prev_draw_pt = None
        if self._state not in (AppState.RESULT,):
            self._state = AppState.IDLE
        logger.info("Canvas cleared.")

    # ── Rendering ──────────────────────────────────────────────────────────────

    def _render(self, frame: np.ndarray, mp_results, tip, fps: float) -> np.ndarray:
        h, w = frame.shape[:2]
        out  = frame.copy()

        # Draw hand skeleton
        self._gesture.draw_landmarks(out, mp_results)

        # Canvas stroke overlay
        if self._canvas.has_content:
            out = self._canvas.get_colored_overlay(out, opacity=0.80)

        # ── Top status bar ────────────────────────────────────────────────
        out = _panel(out, 0, 0, w, 68)

        _text(out, "HAND AIR WRITING", (22, 44), 1.05, C_GOLD, 2, FONT_BOLD)

        state_info = {
            AppState.IDLE:        ("IDLE",          C_WHITE),
            AppState.DRAWING:     ("DRAWING ...",   C_GREEN),
            AppState.RECOGNIZING: ("PROCESSING ...", C_ORANGE),
            AppState.RESULT:      ("RESULT",        C_CYAN),
        }
        s_lbl, s_col = state_info[self._state]
        _text(out, f"STATE: {s_lbl}", (w // 2 - 120, 44), 0.85, s_col, 2, FONT_BOLD)

        _text(out, f"FPS: {fps:.0f}", (w - 115, 44), 0.75, C_WHITE, 1)

        # ── Fingertip cursor ──────────────────────────────────────────────
        if tip is not None and self._state == AppState.DRAWING:
            cx, cy = self._sx, self._sy
            cv2.circle(out, (cx, cy), 24, C_GREEN, 2, cv2.LINE_AA)
            cv2.circle(out, (cx, cy),  6, C_GREEN, -1, cv2.LINE_AA)
            for dx, dy in [(-34, 0), (34, 0), (0, -34), (0, 34)]:
                s = (cx + dx // 3 * 2, cy + dy // 3 * 2)
                e = (cx + dx, cy + dy)
                cv2.line(out, s, e, C_GREEN, 2, cv2.LINE_AA)
        elif tip is not None:
            cv2.circle(out, tip, 12, C_WHITE, 2, cv2.LINE_AA)

        # ── Right info panel ──────────────────────────────────────────────
        px = w - 295
        out = _panel(out, px, 78, w, 340)

        rows = [
            ("GESTURES",           C_GOLD,  0.62, 2),
            ("",                   C_WHITE, 0.0,  0),
            ("Index up  - Draw",   C_WHITE, 0.52, 1),
            ("Peace sign - Recog", C_WHITE, 0.52, 1),
            ("Fist       - Clear", C_WHITE, 0.52, 1),
            ("",                   C_WHITE, 0.0,  0),
            ("KEYBOARD",           C_GOLD,  0.62, 2),
            ("",                   C_WHITE, 0.0,  0),
            ("SPACE  Recognize",   C_WHITE, 0.52, 1),
            ("C       Clear",      C_WHITE, 0.52, 1),
            ("Q/ESC  Quit",        C_WHITE, 0.52, 1),
        ]
        ry = 100
        for txt, col, sc, th in rows:
            if txt and sc > 0:
                _text(out, txt, (px + 12, ry), sc, col, th)
            ry += 24

        # ── Recognition result overlay ────────────────────────────────────
        if self._state == AppState.RESULT and self._result_char:
            bx, by, bw, bh = w // 2 - 155, h // 2 - 110, 310, 220
            out = _panel(out, bx, by, bx + bw, by + bh, alpha=0.90)
            cv2.rectangle(out, (bx, by), (bx + bw, by + bh), C_GOLD, 2, cv2.LINE_AA)

            _text(out, "RECOGNIZED",
                  (bx + bw // 2 - 70, by + 38), 0.75, C_GOLD, 2)

            # Giant character
            char_scale = 5.5
            (cw, _), _ = cv2.getTextSize(self._result_char, FONT_BOLD, char_scale, 8)
            cv2.putText(out, self._result_char,
                        (bx + bw // 2 - cw // 2, by + 170),
                        FONT_BOLD, char_scale, C_BLACK, 12, cv2.LINE_AA)
            cv2.putText(out, self._result_char,
                        (bx + bw // 2 - cw // 2, by + 170),
                        FONT_BOLD, char_scale, C_GREEN, 8,  cv2.LINE_AA)

            # Confidence bar
            _text(out, f"Confidence: {self._result_conf * 100:.1f}%",
                  (bx + 55, by + bh - 18), 0.62, C_WHITE, 1)
            cv2.rectangle(out, (bx + 20, by + bh - 14), (bx + bw - 20, by + bh - 6), C_PANEL, -1)
            cbar = int((bw - 40) * self._result_conf)
            cv2.rectangle(out, (bx + 20, by + bh - 14), (bx + 20 + cbar, by + bh - 6), C_GREEN, -1)

            # Glyph preview beside box
            if self._glyph_preview is not None:
                gpx, gpy = bx + bw + 12, by
                gh, gw_ = self._glyph_preview.shape[:2]
                if gpx + gw_ < w and gpy + gh < h:
                    glyph_bgr = cv2.cvtColor(self._glyph_preview, cv2.COLOR_GRAY2BGR)
                    out[gpy:gpy + gh, gpx:gpx + gw_] = glyph_bgr
                    cv2.rectangle(out, (gpx, gpy), (gpx + gw_, gpy + gh), C_GOLD, 2)
                    _text(out, "Input", (gpx + 30, gpy + gh + 18), 0.52, C_WHITE)

        # ── History strip ─────────────────────────────────────────────────
        if self._history:
            hx, hy = 12, h - 185
            hw_ = 310
            out = _panel(out, hx, hy, hx + hw_, h - 12)
            _text(out, "Recognised so far:", (hx + 10, hy + 26), 0.58, C_GOLD, 1)
            hist_str = " ".join(self._history[-16:])
            _text(out, hist_str, (hx + 10, hy + 70), 1.0, C_GREEN, 2, FONT_BOLD)

        # ── Gesture progress bars ─────────────────────────────────────────
        cy_bar = h - 58
        if self._peace_frames > 0:
            frac = self._peace_frames / PEACE_TRIGGER_FRAMES
            _progress_bar(out, w // 2, cy_bar, 320, frac, C_CYAN, "Hold peace sign to recognize …")
            cy_bar -= 32

        if self._fist_frames > 0:
            frac = self._fist_frames / FIST_TRIGGER_FRAMES
            _progress_bar(out, w // 2, cy_bar, 320, frac, C_RED, "Hold fist to clear …")

        return out

    # ── FPS ────────────────────────────────────────────────────────────────────

    def _calc_fps(self) -> float:
        now  = time.perf_counter()
        dt   = now - self._t_last
        self._t_last = now
        if dt > 0:
            self._fps_buf.append(1.0 / dt)
        if len(self._fps_buf) > 30:
            self._fps_buf.pop(0)
        return sum(self._fps_buf) / len(self._fps_buf) if self._fps_buf else 0.0

    # ── Camera helpers ─────────────────────────────────────────────────────────

    def _open_camera(self) -> cv2.VideoCapture:
        """
        Try camera indices 0-3.
        On Windows: try CAP_DSHOW first (most reliable), then MSMF, then ANY.
        Exits the process if no camera can be opened.
        """
        import platform
        if platform.system() == "Windows":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]

        for idx in range(4):
            for backend in backends:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    logger.info(
                        "Camera opened: index=%d backend=%s",
                        idx, cap.getBackendName(),
                    )
                    return cap
                cap.release()

        logger.error("No webcam found on indices 0-3 - exiting.")
        sys.exit(1)

    def _warmup_camera(self, max_tries: int = 60) -> "np.ndarray | None":
        """
        Some backends deliver black/empty frames for the first reads.
        Retry up to max_tries times (100 ms apart) until a real frame arrives.
        Returns the first valid non-black frame, or None if all retries fail.
        """
        for attempt in range(max_tries):
            ok, frame = self._cap.read()
            if ok and frame is not None and frame.size > 0:
                # Reject pure-black frames that DirectShow sometimes returns
                if frame.max() > 10:
                    logger.info("Camera warm-up done after %d attempt(s).", attempt + 1)
                    return frame
            time.sleep(0.1)   # 100 ms between retries

        logger.warning("Camera warm-up: no valid frame after %d attempts.", max_tries)
        return None

    # ── Cleanup ────────────────────────────────────────────────────────────────

    def _cleanup(self) -> None:
        self._cap.release()
        self._gesture.close()
        cv2.destroyAllWindows()
        logger.info("App exited cleanly.")




# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ASCII-only to avoid Windows console codec errors
    print("=" * 62)
    print("   HAND AIR WRITING RECOGNITION")
    print("   Powered by MediaPipe + OpenCV + PyTorch/ONNX")
    print("=" * 62)
    app = AirWritingApp()
    app.run()


if __name__ == "__main__":
    main()
