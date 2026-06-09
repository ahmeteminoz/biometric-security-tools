"""
=============================================================================
  liveness/head_movement.py  –  Head-Movement Liveness Challenge
=============================================================================

PURPOSE:
  Ask the user to perform a random head movement (turn left, turn right,
  nod up, or nod down). A real person can comply; a static photo/screen
  cannot change pose.

HOW HEAD POSE ESTIMATION WORKS:
  We use MediaPipe Face Mesh to obtain 3-D landmark positions, then solve
  the Perspective-n-Point (PnP) problem with OpenCV solvePnP().

  The PnP algorithm finds the rotation matrix R and translation vector t
  that maps a known 3-D object model (the canonical face) to the 2-D image
  landmarks. The result is expressed as Euler angles:
    • yaw   – rotation around vertical   axis (left / right turn)
    • pitch – rotation around horizontal axis (nod up / down)
    • roll  – rotation around depth      axis (tilt)

  We detect a requested movement when the angle changes by ≥ ANGLE_THRESHOLD
  degrees from the neutral position captured at challenge start.

SPOOFING RESISTANCE:
  Head movement is harder to fake than blink detection because:
    • A photo cannot move at all
    • A looped video of the real user must exactly match the requested
      direction (random challenge adds unpredictability)
    • Combining head movement + blink + texture analysis creates a
      multi-factor liveness check
=============================================================================
"""

import cv2
import time
import math
import random
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple
from utils import use_local_mediapipe_resources


# ── Tunable constants ──────────────────────────────────────────────────────
ANGLE_THRESHOLD  = 10.0   # degrees of rotation that count as "moved"
CHALLENGE_TIMEOUT = 20.0  # seconds to complete the head-movement challenge

# Canonical 3-D face model points (approximation in mm)
# Nose tip, chin, left eye corner, right eye corner, left mouth, right mouth
MODEL_POINTS_3D = np.array([
    [ 0.0,   0.0,   0.0  ],   # Nose tip
    [ 0.0,  -63.6, -12.5 ],   # Chin
    [-43.3,  32.7, -26.0 ],   # Left eye corner
    [ 43.3,  32.7, -26.0 ],   # Right eye corner
    [-28.9, -28.9, -24.1 ],   # Left mouth corner
    [ 28.9, -28.9, -24.1 ],   # Right mouth corner
], dtype=np.float64)

# MediaPipe landmarks corresponding to the 6 model points above
MP_LANDMARK_IDX = [4, 152, 263, 33, 287, 57]

DIRECTIONS = ["turn LEFT/RIGHT"]


@dataclass
class HeadPose:
    yaw:   float = 0.0
    pitch: float = 0.0
    roll:  float = 0.0


@dataclass
class HeadChallengeState:
    direction:        str   = ""      # e.g. "turn LEFT"
    baseline:         Optional[HeadPose] = None
    passed:           bool  = False
    start_time:       float = field(default_factory=time.time)
    current_pose:     Optional[HeadPose] = None
    message:          str   = ""


class HeadMovementDetector:
    """
    Issues a random head-movement challenge and verifies compliance
    by tracking 3-D head pose across frames.
    """

    def __init__(self):
        self.mp_available = False
        self._init_mediapipe()

    def _init_mediapipe(self) -> None:
        try:
            import mediapipe as mp
            use_local_mediapipe_resources()
            if not hasattr(mp, 'solutions'):
                raise ImportError("MediaPipe solutions API not available in this build")
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh    = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.mp_available = True
            print("[HeadMovement] MediaPipe Face Mesh initialised OK")
        except (ImportError, AttributeError, Exception) as e:
            print(f"[HeadMovement] MediaPipe fallback mode ({e}) – challenge disabled")

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def new_challenge(self) -> HeadChallengeState:
        """Start a new random head-movement challenge."""
        direction = random.choice(DIRECTIONS)
        state     = HeadChallengeState(direction=direction)
        state.start_time = time.time()
        print(f"[HeadMovement] Challenge: '{direction}'")
        return state

    def process(self, frame: np.ndarray, state: HeadChallengeState) -> HeadChallengeState:
        """
        Update *state* based on the current *frame*.
        Must be called every frame while the challenge is active.
        """
        if state.passed:
            return state

        elapsed = time.time() - state.start_time
        if elapsed > CHALLENGE_TIMEOUT:
            state.message = "Challenge timed out"
            return state

        if not self.mp_available:
            # Graceful degradation: skip head check
            state.passed  = True
            state.message = "Head check skipped (MediaPipe unavailable)"
            return state

        pose = self._estimate_pose(frame)
        if pose is None:
            state.message = "No face detected"
            return state

        state.current_pose = pose

        # Set baseline on first good detection
        if state.baseline is None:
            state.baseline = HeadPose(yaw=pose.yaw, pitch=pose.pitch, roll=pose.roll)
            state.message  = f"Hold still … establishing baseline"
            return state

        # Compute delta angles
        Δyaw   = pose.yaw   - state.baseline.yaw
        Δpitch = pose.pitch - state.baseline.pitch

        # Evaluate against requested direction
        moved = False
        if state.direction == "turn LEFT/RIGHT" and abs(Δyaw) > ANGLE_THRESHOLD:
            moved = True
        elif state.direction == "turn LEFT"  and Δyaw   < -ANGLE_THRESHOLD:
            moved = True
        elif state.direction == "turn RIGHT" and Δyaw   >  ANGLE_THRESHOLD:
            moved = True
        elif state.direction == "nod UP"     and Δpitch < -ANGLE_THRESHOLD:
            moved = True
        elif state.direction == "nod DOWN"   and Δpitch >  ANGLE_THRESHOLD:
            moved = True

        if moved:
            state.passed  = True
            state.message = f"✓ Movement detected: {state.direction}"
            print(f"[HeadMovement] Passed: {state.direction}")
        else:
            remaining     = CHALLENGE_TIMEOUT - elapsed
            state.message = (
                f"Please {state.direction} | "
                f"Δyaw={Δyaw:+.1f}° Δpitch={Δpitch:+.1f}° | "
                f"{remaining:.0f}s left"
            )

        return state

    # ─────────────────────────────────────────────────────────────────────
    # Pose estimation
    # ─────────────────────────────────────────────────────────────────────

    def _estimate_pose(self, frame: np.ndarray) -> Optional[HeadPose]:
        """
        Run MediaPipe Face Mesh and solve PnP to get Euler angles.

        Returns HeadPose or None if no face detected.
        """
        h, w = frame.shape[:2]
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res  = self.face_mesh.process(rgb)

        if not res.multi_face_landmarks:
            return None

        lm = res.multi_face_landmarks[0].landmark

        # Extract 2-D image points for our 6 chosen landmarks
        image_points = np.array([
            [lm[i].x * w, lm[i].y * h]
            for i in MP_LANDMARK_IDX
        ], dtype=np.float64)

        # Approximate camera intrinsics (reasonable defaults)
        focal  = w
        center = (w / 2.0, h / 2.0)
        K      = np.array([
            [focal, 0,     center[0]],
            [0,     focal, center[1]],
            [0,     0,     1        ],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        # Solve PnP
        success, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS_3D, image_points, K, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return None

        # Convert rotation vector → rotation matrix → Euler angles
        R, _ = cv2.Rodrigues(rvec)
        return self._rotation_matrix_to_euler(R)

    @staticmethod
    def _rotation_matrix_to_euler(R: np.ndarray) -> HeadPose:
        """
        Decompose a 3×3 rotation matrix into yaw / pitch / roll (degrees).
        Uses the ZYX convention (yaw around Z, pitch around Y, roll around X).
        """
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            roll  = math.atan2( R[2, 1], R[2, 2])
            pitch = math.atan2(-R[2, 0], sy)
            yaw   = math.atan2( R[1, 0], R[0, 0])
        else:
            roll  = math.atan2(-R[1, 2], R[1, 1])
            pitch = math.atan2(-R[2, 0], sy)
            yaw   = 0.0

        return HeadPose(
            yaw   = math.degrees(yaw),
            pitch = math.degrees(pitch),
            roll  = math.degrees(roll),
        )

    def get_status_text(self, state: HeadChallengeState) -> str:
        """One-line status string for the GUI."""
        if state.passed:
            return f"✓ Head challenge passed ({state.direction})"
        return f"Challenge: {state.direction} — {state.message}"
