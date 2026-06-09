"""
=============================================================================
  BIOMETRIC SECURITY TOOLS – Face Authentication with Liveness Detection
=============================================================================
  Course  : Computer Networks and Security
  Project : Biometric Authentication System
  File    : main.py  –  Application Entry Point
=============================================================================

PURPOSE:
  This is the top-level launcher. It initialises the database, wires up all
  subsystems (face auth, liveness, detection, logging) and hands control to
  the GUI. Nothing domain-specific lives here – only bootstrap logic.

HOW TO RUN:
  python main.py

WHAT HAPPENS:
  1. Database is created / verified
  2. All subsystem objects are instantiated
  3. The Tkinter GUI window is opened
  4. The GUI drives the webcam loop from that point on
=============================================================================
"""

import sys
import os

# ── Make sure every sub-package is importable when running from project root ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database.logs      import LogManager
from auth.face_auth     import FaceAuthenticator
from auth.user_register import UserRegister
from liveness.blink_detection import BlinkDetector
from liveness.head_movement   import HeadMovementDetector
from liveness.anti_spoof      import AntiSpoofing
from detection.glasses_detection import GlassesDetector
from detection.mask_detection    import MaskDetector
from gui.gui import BiometricGUI


def main() -> None:
    """
    Bootstrap all subsystems and launch the GUI.

    Design note: we construct every component here and inject them into the
    GUI. This makes each module unit-testable in isolation – a standard
    Dependency Injection pattern.
    """

    print("=" * 60)
    print("  Biometric Security System  –  Starting up …")
    print("=" * 60)

    # ── 1. Database / Logging ──────────────────────────────────────────────
    log_manager = LogManager()          # Creates SQLite DB if absent
    log_manager.setup()

    # ── 2. Face authentication (recognition + encoding) ───────────────────
    face_auth = FaceAuthenticator()
    face_auth.load_known_faces()        # Read encodings saved by user_register

    # ── 3. User registration helper ───────────────────────────────────────
    user_register = UserRegister(face_auth)

    # ── 4. Liveness detection subsystems ──────────────────────────────────
    blink_detector   = BlinkDetector()
    head_detector    = HeadMovementDetector()
    anti_spoof       = AntiSpoofing()

    # ── 5. Accessory detection ────────────────────────────────────────────
    glasses_detector = GlassesDetector()
    mask_detector    = MaskDetector()

    # ── 6. GUI – receives all subsystems via constructor ──────────────────
    app = BiometricGUI(
        face_auth        = face_auth,
        user_register    = user_register,
        blink_detector   = blink_detector,
        head_detector    = head_detector,
        anti_spoof       = anti_spoof,
        glasses_detector = glasses_detector,
        mask_detector    = mask_detector,
        log_manager      = log_manager,
    )

    print("  GUI initialised. Opening window …\n")
    app.run()   # Blocks until the window is closed


if __name__ == "__main__":
    main()
