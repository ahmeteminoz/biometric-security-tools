"""
=============================================================================
  liveness/blink_detection.py  –  Eye Blink Liveness Detection
=============================================================================

PURPOSE:
  Detect whether a person in front of the camera is alive by checking for
  voluntary eye blinks.  A printed photograph or a static screen image
  cannot blink – so blink detection is a simple yet effective anti-spoofing
  measure.

HOW EYE ASPECT RATIO (EAR) WORKS:
  The EAR is a scalar computed from six eye landmark points:

         P2  P3
    P1 ●──●──● P4
         P5  P6

    EAR = (‖P2−P6‖ + ‖P3−P5‖) / (2 × ‖P1−P4‖)

  • Eye OPEN  → EAR ≈ 0.25 – 0.35
  • Eye CLOSED → EAR < 0.20  (blink)

  We declare a blink when EAR drops below EAR_THRESHOLD for at least
  EAR_CONSEC_FRAMES consecutive frames, then rises again.

MEDIAPIPE FACE MESH:
  MediaPipe returns 468 3-D face landmarks.  We use a subset of 6 per eye.
  Landmark indices are fixed for the canonical face mesh topology and do not
  change between frames or users.

LIMITATIONS:
  • Heavy eye make-up or bright specular reflections can affect accuracy
  • Users wearing opaque glasses may not trigger EAR-based blinks
  • A video replay of someone blinking would fool this method alone
    → combine with head movement and texture analysis for robustness
=============================================================================
"""

import math
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from utils import load_haar_cascade, use_local_mediapipe_resources


# ── Tunable constants ──────────────────────────────────────────────────────
EAR_THRESHOLD    = 0.22   # Below this → eye considered closed
EAR_CONSEC_FRAMES = 2     # Minimum frames eye must be closed to count as blink
BLINKS_REQUIRED  = 2      # How many blinks needed to pass liveness check
CHALLENGE_TIMEOUT = 15.0  # Seconds before challenge expires


@dataclass
class BlinkState:
    """Mutable state object so BlinkDetector is re-entrant across frames."""
    blink_count:        int   = 0
    frame_counter:      int   = 0    # consecutive frames eye has been closed
    ear_history:        list  = field(default_factory=list)
    challenge_start:    float = field(default_factory=time.time)
    last_ear:           float = 0.30
    passed:             bool  = False


# MediaPipe Face Mesh – left/right eye landmark indices (canonical 468-point mesh)
# See: https://github.com/google/mediapipe/blob/master/mediapipe/python/solutions/face_mesh_connections.py
LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33,  160, 158,  133, 153, 144]


class BlinkDetector:
    """
    Tracks eye blinks using MediaPipe Face Mesh landmarks.

    Usage
    -----
    detector = BlinkDetector()
    state    = detector.new_challenge()

    for frame in webcam_frames:
        result = detector.process(frame, state)
        if result.passed:
            # liveness confirmed
    """

    def __init__(self):
        self.mp_available = False
        self._init_mediapipe()

    def _init_mediapipe(self) -> None:
        """Attempt to import MediaPipe; fall back to OpenCV Haar if absent or incompatible."""
        try:
            import mediapipe as mp
            use_local_mediapipe_resources()
            # MediaPipe >= 0.10 on some builds removes the legacy solutions API
            if not hasattr(mp, 'solutions'):
                raise ImportError("MediaPipe solutions API not available in this build")
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh    = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,   # enables iris landmarks too
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.mp_available = True
            print("[BlinkDetector] MediaPipe Face Mesh initialised OK")
        except (ImportError, AttributeError, Exception) as e:
            print(f"[BlinkDetector] MediaPipe fallback mode ({e})")

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def new_challenge(self, blinks_required: int = BLINKS_REQUIRED) -> BlinkState:
        """Create a fresh liveness challenge state."""
        state = BlinkState()
        state.challenge_start = time.time()
        return state

    def process(self, frame: np.ndarray, state: BlinkState) -> BlinkState:
        """
        Analyse *frame* and update *state* in place.

        Parameters
        ----------
        frame : BGR image from OpenCV
        state : BlinkState object (modified in place AND returned)

        Returns
        -------
        Updated BlinkState.  Check state.passed and state.blink_count.
        """
        if state.passed:
            return state

        # Timeout check
        elapsed = time.time() - state.challenge_start
        if elapsed > CHALLENGE_TIMEOUT:
            state.passed = False
            return state

        if self.mp_available:
            self._process_mediapipe(frame, state)
        else:
            self._process_fallback(frame, state)

        if state.blink_count >= BLINKS_REQUIRED:
            state.passed = True

        return state

    # ─────────────────────────────────────────────────────────────────────
    # MediaPipe path
    # ─────────────────────────────────────────────────────────────────────

    def _process_mediapipe(self, frame: np.ndarray, state: BlinkState) -> None:
        import cv2
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return

        landmarks = results.multi_face_landmarks[0].landmark
        h, w      = frame.shape[:2]

        left_ear  = self._compute_ear(landmarks, LEFT_EYE_IDX,  w, h)
        right_ear = self._compute_ear(landmarks, RIGHT_EYE_IDX, w, h)
        ear       = (left_ear + right_ear) / 2.0

        state.last_ear = ear
        state.ear_history.append(ear)
        if len(state.ear_history) > 30:
            state.ear_history.pop(0)

        if ear < EAR_THRESHOLD:
            state.frame_counter += 1
        else:
            # Eye just opened after being closed
            if state.frame_counter >= EAR_CONSEC_FRAMES:
                state.blink_count += 1
                print(f"[BlinkDetector] Blink detected! Total: {state.blink_count}")
            state.frame_counter = 0

    def _compute_ear(
        self,
        landmarks,
        indices: List[int],
        img_w: int,
        img_h: int,
    ) -> float:
        """
        Compute Eye Aspect Ratio from 6 landmark indices.

        The landmarks are normalised floats [0,1]; we scale to pixel coords
        for a numerically stable distance calculation.
        """
        pts = [
            (landmarks[i].x * img_w, landmarks[i].y * img_h)
            for i in indices
        ]

        # Vertical distances
        A = self._dist(pts[1], pts[5])
        B = self._dist(pts[2], pts[4])
        # Horizontal distance
        C = self._dist(pts[0], pts[3])

        if C < 1e-6:
            return 0.30   # degenerate case

        return (A + B) / (2.0 * C)

    @staticmethod
    def _dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        """Euclidean distance between two 2-D points."""
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    # ─────────────────────────────────────────────────────────────────────
    # Fallback path (no MediaPipe)
    # ─────────────────────────────────────────────────────────────────────

    def _process_fallback(self, frame: np.ndarray, state: BlinkState) -> None:
        """
        Coarse blink detection using OpenCV Haar cascades as a fallback.
        Much less accurate but works without dlib / MediaPipe.
        """
        import cv2
        gray     = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        eye_casc = load_haar_cascade("haarcascade_eye.xml")
        if eye_casc is None:
            return

        eyes = eye_casc.detectMultiScale(gray, 1.1, 4)
        eye_count = len(eyes)

        # Simple heuristic: if eyes disappear for a frame then reappear = blink
        if eye_count == 0:
            state.frame_counter += 1
        else:
            if state.frame_counter >= 1:
                state.blink_count += 1
                print(f"[BlinkDetector-fallback] Blink! Total: {state.blink_count}")
            state.frame_counter = 0
            state.last_ear = 0.30

    # ─────────────────────────────────────────────────────────────────────
    # Utility
    # ─────────────────────────────────────────────────────────────────────

    def get_status_text(self, state: BlinkState) -> str:
        """Human-readable status string for GUI display."""
        elapsed = time.time() - state.challenge_start
        remaining = max(0, CHALLENGE_TIMEOUT - elapsed)

        if state.passed:
            return "✓ Liveness CONFIRMED (blinks detected)"
        return (
            f"Please blink {BLINKS_REQUIRED - state.blink_count} more time(s) "
            f"[{remaining:.0f}s remaining]  EAR={state.last_ear:.3f}"
        )
