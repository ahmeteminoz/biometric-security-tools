"""
=============================================================================
  detection/glasses_detection.py  –  Glasses & Sunglasses Detection
=============================================================================

PURPOSE:
  Detect whether the user is wearing:
    a. No glasses              → full recognition, full confidence
    b. Normal (clear) glasses  → recognition proceeds, mild confidence penalty
    c. Sunglasses              → eyes hidden, recognition reliability reduced,
                                 warn user or lower confidence threshold

WHY SUNGLASSES ARE PROBLEMATIC:
  Face recognition algorithms rely heavily on eye appearance and the
  periorbital region (area around the eyes). Sunglasses:
    • Completely obscure the iris, pupil, and eye shape
    • Block the eye-corner landmarks used for head-pose estimation
    • Prevent blink detection (EAR cannot be computed)
    • Reduce the number of usable facial landmarks by ~30-40 %
    • May cause "ghost" reflections that look like eye features

  In a high-security deployment, sunglasses would trigger mandatory removal.
  In a consumer setting we issue a warning and lower the confidence threshold.

DETECTION METHOD:
  We use a two-stage approach:
  1. BRIDGE DETECTION – look for the rectangular frame bridge between the eyes
     using the eye region of MediaPipe Face Mesh landmarks. If a dark/opaque
     horizontal region is found between eye landmarks, glasses are present.

  2. EYE-REGION INTENSITY – if the eye region (between brow and cheekbone)
     is uniformly dark or has very low Laplacian variance, sunglasses are
     likely present. Clear glasses show normal eye contrast beneath them.

  3. ASPECT-RATIO HEURISTIC – sunglasses typically cover a wider region of
     the face than normal glasses. The ratio of covered-eye-area to face-area
     provides a coarse discriminator.

LIMITATIONS:
  • This is a heuristic approach – a production system would use a dedicated
    accessory classifier trained on labelled data (e.g., a MobileNet)
  • Dark-tinted prescription glasses sit between "normal" and "sunglasses"
  • The method degrades in poor lighting or extreme head angles
=============================================================================
"""

import cv2
import numpy as np
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional
from utils import load_haar_cascade, use_local_mediapipe_resources


class GlassesType(Enum):
    NONE        = auto()
    NORMAL      = auto()    # transparent / lightly tinted
    SUNGLASSES  = auto()    # opaque / dark tinted
    UNKNOWN     = auto()


@dataclass
class GlassesResult:
    glasses_type:     GlassesType
    confidence:       float          # 0.0–1.0 confidence in the classification
    auth_penalty:     float          # subtract from auth confidence (0 or 0.1–0.3)
    should_warn:      bool
    message:          str


# Thresholds (tuned empirically – adjust for your environment)
DARK_THRESHOLD       = 60    # mean intensity below this → dark lens
VARIANCE_THRESHOLD   = 80.0  # very low variance in eye region → occluded

# MediaPipe eye-region landmark indices
LEFT_EYE_REGION  = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE_REGION = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
NOSE_BRIDGE_IDX  = [168, 6, 197, 195, 5]   # nose bridge points


class GlassesDetector:
    """
    Detects presence and type of glasses using eye-region image analysis.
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
            print("[GlassesDetector] MediaPipe initialised OK")
        except (ImportError, AttributeError, Exception) as e:
            print(f"[GlassesDetector] MediaPipe unavailable ({e}) – using Haar fallback")

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> GlassesResult:
        """
        Analyse *frame* and return a GlassesResult.

        Parameters
        ----------
        frame : BGR webcam frame

        Returns
        -------
        GlassesResult with type, confidence, and authentication penalty.
        """
        if self.mp_available:
            return self._detect_mediapipe(frame)
        return self._detect_haar(frame)

    # ─────────────────────────────────────────────────────────────────────
    # MediaPipe path
    # ─────────────────────────────────────────────────────────────────────

    def _detect_mediapipe(self, frame: np.ndarray) -> GlassesResult:
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res   = self.face_mesh.process(rgb)

        if not res.multi_face_landmarks:
            return GlassesResult(GlassesType.UNKNOWN, 0.0, 0.0,
                                 False, "No face detected")

        lm = res.multi_face_landmarks[0].landmark

        # ── Extract left & right eye bounding boxes ──────────────────────
        def eye_bbox(indices):
            pts = np.array([[lm[i].x * w, lm[i].y * h] for i in indices])
            x0, y0 = pts.min(axis=0).astype(int)
            x1, y1 = pts.max(axis=0).astype(int)
            # Add padding
            pad = 8
            x0, y0 = max(0, x0-pad), max(0, y0-pad)
            x1, y1 = min(w-1, x1+pad), min(h-1, y1+pad)
            return frame[y0:y1, x0:x1]

        left_roi  = eye_bbox(LEFT_EYE_REGION)
        right_roi = eye_bbox(RIGHT_EYE_REGION)

        # ── Analyse each eye region ───────────────────────────────────────
        left_dark,  left_var  = self._eye_region_stats(left_roi)
        right_dark, right_var = self._eye_region_stats(right_roi)

        # Check nose bridge for frame artefacts
        bridge_pts = np.array([[lm[i].x * w, lm[i].y * h] for i in NOSE_BRIDGE_IDX])
        bridge_x   = int(bridge_pts[:, 0].mean())
        bridge_y   = int(bridge_pts[:, 1].mean())
        bridge_roi = frame[max(0, bridge_y-8):bridge_y+8,
                           max(0, bridge_x-20):bridge_x+20]
        bridge_has_edge = self._has_frame_edge(bridge_roi)

        # Decision logic
        eyes_dark     = left_dark  and right_dark
        eyes_occluded = left_var < VARIANCE_THRESHOLD and right_var < VARIANCE_THRESHOLD

        if eyes_dark and eyes_occluded:
            return GlassesResult(
                glasses_type = GlassesType.SUNGLASSES,
                confidence   = 0.80,
                auth_penalty = 0.25,
                should_warn  = True,
                message      = "⚠ Sunglasses detected – eyes occluded. Please remove for best accuracy."
            )
        elif bridge_has_edge and not eyes_dark:
            return GlassesResult(
                glasses_type = GlassesType.NORMAL,
                confidence   = 0.70,
                auth_penalty = 0.05,
                should_warn  = False,
                message      = "ℹ Normal glasses detected – recognition continues"
            )
        else:
            return GlassesResult(
                glasses_type = GlassesType.NONE,
                confidence   = 0.75,
                auth_penalty = 0.0,
                should_warn  = False,
                message      = "No glasses detected"
            )

    def _eye_region_stats(self, roi: np.ndarray):
        """Return (is_dark: bool, variance: float) for an eye-region crop."""
        if roi is None or roi.size == 0:
            return False, 9999.0
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())
        var  = float(gray.var())
        return (mean < DARK_THRESHOLD), var

    def _has_frame_edge(self, roi: np.ndarray) -> bool:
        """
        Check for a sharp horizontal edge (glasses frame) in the bridge region.
        Uses Canny edge detection; returns True if strong horizontal edges found.
        """
        if roi is None or roi.size == 0:
            return False
        gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        # Strong edge → more than 5% of pixels are edge pixels
        return float(edges.mean()) > 5.0

    # ─────────────────────────────────────────────────────────────────────
    # Haar fallback path
    # ─────────────────────────────────────────────────────────────────────

    def _detect_haar(self, frame: np.ndarray) -> GlassesResult:
        """
        Coarse fallback using Haar eye cascade.
        If eyes are NOT detected in a face region → likely sunglasses.
        """
        gray     = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cas = load_haar_cascade("haarcascade_frontalface_default.xml")
        eye_cas  = load_haar_cascade("haarcascade_eye.xml")
        if face_cas is None or eye_cas is None:
            return GlassesResult(GlassesType.UNKNOWN, 0.0, 0.0,
                                 False, "Haar cascade unavailable")

        faces = face_cas.detectMultiScale(gray, 1.1, 5)
        if len(faces) == 0:
            return GlassesResult(GlassesType.UNKNOWN, 0.0, 0.0,
                                 False, "No face detected (Haar)")

        x, y, fw, fh = faces[0]
        face_roi = gray[y:y+fh, x:x+fw]
        eyes     = eye_cas.detectMultiScale(face_roi, 1.1, 4)

        if len(eyes) < 1:
            return GlassesResult(
                GlassesType.SUNGLASSES, 0.60, 0.20, True,
                "⚠ Eyes not visible – possible sunglasses (Haar fallback)"
            )
        return GlassesResult(
            GlassesType.NONE, 0.60, 0.0, False,
            "No glasses detected (Haar fallback)"
        )
