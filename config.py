"""
=============================================================================
  config.py  –  Central Configuration & Tuneable Constants
=============================================================================

PURPOSE:
  All magic numbers and environment-specific settings live here.
  Students can adjust these values and immediately observe the effect
  on system behaviour WITHOUT touching the core algorithm code.

  Import in any module:
      from config import cfg

SECURITY DISCUSSION:
  Each constant below affects the FAR / FRR balance.
  See README §7 for a full discussion.
=============================================================================
"""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class Config:
    # ── Camera ────────────────────────────────────────────────────────────
    CAMERA_INDEX:        int   = 0       # 0 = default webcam; try 1,2 for external
    FRAME_WIDTH:         int   = 640
    FRAME_HEIGHT:        int   = 480
    FRAME_INTERVAL_MS:   int   = 40      # ~25 FPS update rate in GUI

    # ── Face recognition ──────────────────────────────────────────────────
    # Lower → stricter (↑FRR, ↓FAR).  Higher → more permissive (↓FRR, ↑FAR)
    RECOGNITION_THRESHOLD: float = 0.52
    # How many seconds to wait between consecutive auth triggers
    AUTH_COOLDOWN_SEC:     float = 3.0
    # HOG = fast CPU; CNN = accurate but slow (needs dlib compiled with CUDA)
    FACE_DETECTION_MODEL:  str   = "hog"

    # ── Registration ──────────────────────────────────────────────────────
    REG_SAMPLES:   int = 5       # number of face snapshots per user
    DATASET_DIR:   str = "dataset"
    ENCODINGS_FILE:str = "dataset/encodings.pkl"

    # ── Liveness: blink detection ─────────────────────────────────────────
    EAR_THRESHOLD:       float = 0.22   # EAR below this → eye closed
    EAR_CONSEC_FRAMES:   int   = 2      # consecutive closed frames = 1 blink
    BLINKS_REQUIRED:     int   = 2      # blinks needed to pass challenge
    BLINK_TIMEOUT_SEC:   float = 15.0   # seconds before challenge expires

    # ── Liveness: head movement ───────────────────────────────────────────
    HEAD_ANGLE_THRESHOLD: float = 15.0  # degrees of rotation to confirm movement
    HEAD_TIMEOUT_SEC:     float = 20.0
    HEAD_DIRECTIONS: List[str] = field(
        default_factory=lambda: ["turn LEFT", "turn RIGHT", "nod UP", "nod DOWN"]
    )

    # ── Anti-spoofing ─────────────────────────────────────────────────────
    # Combined texture score must exceed this to be considered "real"
    SPOOF_THRESHOLD:      float = 0.40
    SPOOF_HISTORY_LEN:    int   = 10    # frames used for temporal smoothing

    # ── Glasses detection ─────────────────────────────────────────────────
    GLASSES_DARK_THRESH:  int   = 60    # mean eye-region intensity (0-255)
    GLASSES_VAR_THRESH:   float = 80.0  # very low variance → occluded eye

    # ── Authentication penalties ──────────────────────────────────────────
    SUNGLASSES_PENALTY:   float = 0.25  # subtracted from confidence score
    NORMAL_GLASSES_PENALTY: float = 0.05
    MASK_PENALTY:         float = 0.30
    UNCERTAIN_MASK_PENALTY: float = 0.10

    # ── Lockout ───────────────────────────────────────────────────────────
    MAX_FAILED_ATTEMPTS:  int   = 5     # consecutive failures before lockout
    LOCKOUT_MINUTES:      int   = 2

    # ── Database ──────────────────────────────────────────────────────────
    DB_PATH: str = "database/database.db"

    # ── GUI colours (Tkinter hex strings) ─────────────────────────────────
    COL_BG_DARK:   str = "#0D1117"
    COL_BG_PANEL:  str = "#161B22"
    COL_BG_CARD:   str = "#21262D"
    COL_GREEN:     str = "#00FF9C"
    COL_YELLOW:    str = "#FFD700"
    COL_RED:       str = "#FF4444"
    COL_BLUE:      str = "#58A6FF"
    COL_TEXT:      str = "#E6EDF3"
    COL_MUTED:     str = "#8B949E"
    COL_BORDER:    str = "#30363D"


# Singleton – import this everywhere
cfg = Config()


# ── Quick self-test ───────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Current configuration:")
    for k, v in cfg.__dataclass_fields__.items():
        print(f"  {k:<30} = {getattr(cfg, k)}")
