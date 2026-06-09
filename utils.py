"""
=============================================================================
  utils.py  –  Shared Utility Functions
=============================================================================

PURPOSE:
  Helper functions used by multiple modules.
  Keeping them here avoids code duplication and circular imports.

CONTENTS:
  draw_*        – OpenCV annotation helpers
  resize_frame  – Consistent frame resizing
  face_roi      – Crop a face ROI from a frame + location tuple
  confidence_bar – Draw a coloured confidence meter on a frame
  check_libraries – Print a diagnostic table of all required libraries
=============================================================================
"""

import cv2
import numpy as np
import os
import sys
from typing import Tuple, Optional


def get_haar_cascade_path(filename: str) -> Optional[str]:
    """
    Return a Haar cascade path OpenCV can load reliably on Windows.

    Some OpenCV builds fail to read cascade XML files when the Python install
    path contains non-ASCII characters. Copying the XML through Python file
    I/O into the project-local cascades/ directory keeps the path ASCII.
    """
    project_dir = os.path.dirname(os.path.abspath(__file__))
    local_dir = os.path.join(project_dir, "cascades")
    local_path = os.path.join(local_dir, filename)

    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        return local_path

    source_path = os.path.join(cv2.data.haarcascades, filename)
    try:
        os.makedirs(local_dir, exist_ok=True)
        with open(source_path, "rb") as src, open(local_path, "wb") as dst:
            dst.write(src.read())
        if os.path.getsize(local_path) > 0:
            return local_path
    except OSError as exc:
        print(f"[WARN] Could not prepare Haar cascade {filename}: {exc}")

    return source_path if os.path.exists(source_path) else None


def load_haar_cascade(filename: str):
    """Load a Haar cascade, returning None instead of an empty classifier."""
    cascade_path = get_haar_cascade_path(filename)
    if not cascade_path:
        print(f"[WARN] Haar cascade not found: {filename}")
        return None

    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        print(f"[WARN] Haar cascade could not be loaded: {cascade_path}")
        return None
    return cascade


def use_local_mediapipe_resources() -> None:
    """
    Redirect MediaPipe graph/resource lookup to the project-local ASCII path.
    """
    try:
        import mediapipe.python.solution_base as solution_base
    except Exception:
        return

    project_dir = os.path.dirname(os.path.abspath(__file__))
    local_solution_base = os.path.join(
        project_dir, "vendor", "mediapipe", "python", "solution_base.py"
    )
    os.makedirs(os.path.dirname(local_solution_base), exist_ok=True)
    if not os.path.exists(local_solution_base):
        with open(local_solution_base, "w", encoding="utf-8") as f:
            f.write("# Placeholder used only for ASCII resource path resolution.\n")
    solution_base.__file__ = local_solution_base


# ── Colour map: CSS hex → BGR tuple ──────────────────────────────────────
_HEX_TO_BGR = {
    "#00FF9C": (156, 255,   0),   # green
    "#FF4444": ( 68,  68, 255),   # red
    "#FFD700": (  0, 215, 255),   # yellow
    "#58A6FF": (255, 166,  88),   # blue
    "#E6EDF3": (243, 237, 230),   # white-ish
    "#8B949E": (158, 148, 139),   # muted grey
}

def hex_to_bgr(hex_colour: str) -> Tuple[int, int, int]:
    """Convert a CSS hex colour string to an OpenCV BGR tuple."""
    if hex_colour in _HEX_TO_BGR:
        return _HEX_TO_BGR[hex_colour]
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


# ── Frame helpers ─────────────────────────────────────────────────────────

def resize_frame(frame: np.ndarray, width: int = 640, height: int = 480) -> np.ndarray:
    """Resize frame to (width, height) maintaining content (not aspect ratio)."""
    return cv2.resize(frame, (width, height))


def face_roi(
    frame: np.ndarray,
    location: Tuple[int, int, int, int],
    padding: int = 10,
) -> np.ndarray:
    """
    Crop the face region from *frame* given a face_recognition location tuple.

    Parameters
    ----------
    frame    : full BGR frame
    location : (top, right, bottom, left) from face_recognition
    padding  : extra pixels added on all sides

    Returns
    -------
    Cropped BGR numpy array, or empty array if location is out of bounds.
    """
    top, right, bottom, left = location
    h, w = frame.shape[:2]
    t = max(0, top    - padding)
    b = min(h, bottom + padding)
    l = max(0, left   - padding)
    r = min(w, right  + padding)
    roi = frame[t:b, l:r]
    return roi if roi.size > 0 else np.zeros((1, 1, 3), dtype=np.uint8)


# ── Drawing helpers ───────────────────────────────────────────────────────

def draw_face_box(
    frame: np.ndarray,
    location: Tuple[int, int, int, int],
    label:    str,
    colour:   str = "#00FF9C",
    thickness: int = 2,
) -> None:
    """
    Draw a labelled rectangle around a face region.

    Parameters
    ----------
    frame    : BGR frame (modified in place)
    location : (top, right, bottom, left)
    label    : text shown below the box
    colour   : hex colour string
    """
    top, right, bottom, left = location
    bgr = hex_to_bgr(colour)

    # Main rectangle
    cv2.rectangle(frame, (left, top), (right, bottom), bgr, thickness)

    # Label background strip
    cv2.rectangle(frame, (left, bottom - 24), (right, bottom), bgr, cv2.FILLED)

    # Label text
    cv2.putText(
        frame, label[:30],
        (left + 4, bottom - 6),
        cv2.FONT_HERSHEY_DUPLEX, 0.5,
        (15, 15, 15), 1, cv2.LINE_AA
    )


def draw_text_bar(
    frame:  np.ndarray,
    text:   str,
    colour: str = "#FFD700",
    y_pos:  int = 455,
    alpha:  float = 0.55,
) -> None:
    """
    Draw a semi-transparent text bar at *y_pos* from the bottom.

    Uses alpha-blending so the webcam feed shows through.
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()
    bar_top = max(0, y_pos - 22)
    cv2.rectangle(overlay, (0, bar_top), (w, h), (15, 15, 15), cv2.FILLED)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    bgr = hex_to_bgr(colour)
    cv2.putText(
        frame, text[:75],
        (8, min(y_pos, h - 6)),
        cv2.FONT_HERSHEY_DUPLEX, 0.45,
        bgr, 1, cv2.LINE_AA
    )


def draw_confidence_bar(
    frame:      np.ndarray,
    confidence: float,
    x: int = 10, y: int = 10,
    width: int = 150, height: int = 12,
) -> None:
    """
    Draw a horizontal confidence meter in the top-left of *frame*.

    Green (high) → Yellow (medium) → Red (low)
    """
    # Background
    cv2.rectangle(frame, (x, y), (x + width, y + height), (40, 40, 40), cv2.FILLED)

    # Filled portion
    filled = int(width * max(0.0, min(1.0, confidence)))
    if confidence > 0.65:
        bar_col = (0, 220, 100)    # green
    elif confidence > 0.40:
        bar_col = (0, 200, 255)    # yellow
    else:
        bar_col = (60, 60, 240)    # red

    if filled > 0:
        cv2.rectangle(frame, (x, y), (x + filled, y + height), bar_col, cv2.FILLED)

    # Border
    cv2.rectangle(frame, (x, y), (x + width, y + height), (100, 100, 100), 1)

    # Label
    cv2.putText(
        frame, f"Conf: {confidence:.0%}",
        (x + width + 5, y + height - 1),
        cv2.FONT_HERSHEY_DUPLEX, 0.35,
        (200, 200, 200), 1
    )


def draw_landmarks_debug(frame: np.ndarray, landmarks, colour: str = "#58A6FF") -> None:
    """
    Draw all MediaPipe face landmarks as dots (debug/educational view).
    Pass mediapipe face_landmarks[0].landmark directly.
    """
    h, w = frame.shape[:2]
    bgr  = hex_to_bgr(colour)
    for lm in landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        cv2.circle(frame, (x, y), 1, bgr, -1)


# ── Library diagnostics ───────────────────────────────────────────────────

def check_libraries() -> dict:
    """
    Check availability of all required and optional libraries.

    Returns a dict {library_name: (available: bool, version: str)}
    and prints a formatted table.
    """
    libs = {
        "opencv-python":   ("cv2",            True),
        "numpy":           ("numpy",          True),
        "Pillow":          ("PIL",            True),
        "face_recognition":("face_recognition", False),
        "mediapipe":       ("mediapipe",      False),
        "sqlite3":         ("sqlite3",        True),
        "tkinter":         ("tkinter",        True),
    }

    results = {}
    print("\n  Library Status")
    print(f"  {'Library':<20} {'Status':>8}  {'Version'}")
    print(f"  {'-'*20} {'-'*8}  {'-'*15}")

    for display_name, (import_name, required) in libs.items():
        try:
            mod = __import__(import_name)
            ver = getattr(mod, "__version__", getattr(mod, "version", "?"))
            results[display_name] = (True, ver)
            status = "  OK  "
            print(f"  {display_name:<20} {status}  {ver}")
        except ImportError:
            results[display_name] = (False, "NOT INSTALLED")
            tag = "REQUIRED" if required else "optional"
            print(f"  {display_name:<20}  MISSING  ({tag})")

    return results


# ── Entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  Biometric Security – Library Diagnostic")
    print("=" * 50)
    results = check_libraries()
    missing_required = [
        name for name, (ok, _) in results.items() if not ok
    ]
    if missing_required:
        print(f"\n  ⚠  Missing: {', '.join(missing_required)}")
        print("  Run:  pip install -r requirements.txt")
    else:
        print("\n  ✓  All libraries available. Ready to run.")
