"""
=============================================================================
  detection/mask_detection.py  –  Face Mask Detection (Bonus)
=============================================================================

PURPOSE:
  Detect whether the user is wearing a face mask (e.g., surgical mask,
  N95, or cloth mask). A mask covers the mouth, nose and lower face,
  which:
    • Eliminates ~40 % of the usable face area for recognition
    • Blocks the mouth region used for some liveness prompts ("smile")
    • Dramatically increases FAR (impostors more easily confused with
      registered users) and FRR (registered users rejected more often)
    • Some face recognition systems experienced 40-50 % accuracy drops
      during the COVID-19 pandemic before being retrained

DETECTION METHOD:
  We use a simple but robust approach based on face-landmark coverage:

  1. MediaPipe Face Mesh detects 468 landmarks
  2. If landmarks in the lower-face region (mouth, chin, lower cheeks)
     are not visible or show anomalously low confidence, a mask is suspected
  3. We additionally check the pixel intensity and colour of the lower-face
     region – masks are often a single, muted colour (white, blue, grey)
     with very low local texture compared to real skin

LIMITATIONS:
  • Transparent masks are not detected
  • Brightly patterned masks may be missed
  • A production system would use a dedicated CNN classifier
    (e.g. MobileNetV2 fine-tuned on mask/no-mask datasets)
=============================================================================
"""

import cv2
import numpy as np
from dataclasses import dataclass
from enum import Enum, auto
from utils import use_local_mediapipe_resources


class MaskStatus(Enum):
    NO_MASK      = auto()
    MASK_PRESENT = auto()
    UNCERTAIN    = auto()
    NO_FACE      = auto()


@dataclass
class MaskResult:
    status:        MaskStatus
    confidence:    float         # 0.0–1.0
    auth_penalty:  float         # penalty applied to face-match confidence
    should_warn:   bool
    message:       str


# Lower-face MediaPipe landmark indices (lips, chin, jaw)
LOWER_FACE_IDX = [
    0, 17, 61, 291,    # Lips outer boundary
    13, 14,            # Lips inner
    152,               # Chin
    172, 397,          # Jaw corners
    148, 377,          # Lower cheeks
]

# Colour saturation below this in lower face → possibly mask
MASK_SAT_THRESHOLD   = 40.0
MASK_VAR_THRESHOLD   = 200.0    # very uniform lower face


class MaskDetector:
    """
    Detects face masks using MediaPipe landmark analysis + colour checks.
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
            print("[MaskDetector] MediaPipe initialised OK")
        except (ImportError, AttributeError, Exception) as e:
            print(f"[MaskDetector] MediaPipe unavailable ({e}) – mask detection disabled")

    def detect(self, frame: np.ndarray) -> MaskResult:
        """
        Detect mask presence in *frame*.

        Returns MaskResult with status and authentication guidance.
        """
        if not self.mp_available:
            return MaskResult(
                MaskStatus.UNCERTAIN, 0.5, 0.0, False,
                "Mask detection unavailable (MediaPipe not installed)"
            )

        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res   = self.face_mesh.process(rgb)

        if not res.multi_face_landmarks:
            return MaskResult(MaskStatus.NO_FACE, 0.0, 0.0, False, "No face detected")

        lm = res.multi_face_landmarks[0].landmark

        # Extract lower-face region bounding box
        pts = np.array([[lm[i].x * w, lm[i].y * h] for i in LOWER_FACE_IDX])
        x0, y0 = pts.min(axis=0).astype(int)
        x1, y1 = pts.max(axis=0).astype(int)
        pad = 10
        x0, y0 = max(0, x0-pad), max(0, y0-pad)
        x1, y1 = min(w-1, x1+pad), min(h-1, y1+pad)

        lower_roi = frame[y0:y1, x0:x1]
        if lower_roi.size == 0:
            return MaskResult(MaskStatus.UNCERTAIN, 0.5, 0.0, False, "Could not extract lower face")

        # Colour analysis on lower face
        hsv = cv2.cvtColor(lower_roi, cv2.COLOR_BGR2HSV).astype(np.float32)
        sat_mean = float(hsv[:, :, 1].mean())
        val_var  = float(lower_roi.var())

        mask_evidence = 0.0
        if sat_mean < MASK_SAT_THRESHOLD:
            mask_evidence += 0.5   # low saturation → could be white/blue mask
        if val_var < MASK_VAR_THRESHOLD:
            mask_evidence += 0.3   # uniform texture → could be mask fabric

        # Check visibility of mouth landmarks (z-depth in MediaPipe)
        # Landmarks that project behind the face have z > ~0.05 when occluded
        mouth_pts = [lm[i] for i in [13, 14, 0, 17]]
        avg_z     = np.mean([abs(p.z) for p in mouth_pts])
        if avg_z > 0.06:
            mask_evidence += 0.2

        mask_evidence = min(mask_evidence, 1.0)

        if mask_evidence > 0.65:
            return MaskResult(
                status       = MaskStatus.MASK_PRESENT,
                confidence   = mask_evidence,
                auth_penalty = 0.30,
                should_warn  = True,
                message      = "⚠ Face mask detected – recognition accuracy reduced. Remove mask for best results."
            )
        elif mask_evidence > 0.35:
            return MaskResult(
                status       = MaskStatus.UNCERTAIN,
                confidence   = mask_evidence,
                auth_penalty = 0.10,
                should_warn  = True,
                message      = "ℹ Possible mask detected – lower recognition confidence"
            )
        else:
            return MaskResult(
                status       = MaskStatus.NO_MASK,
                confidence   = 1.0 - mask_evidence,
                auth_penalty = 0.0,
                should_warn  = False,
                message      = "No mask detected"
            )
