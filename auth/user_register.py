"""
=============================================================================
  auth/user_register.py  –  User Registration & Enrolment
=============================================================================

PURPOSE:
  Handles the enrolment of new authorised users.

  Workflow:
    1. Operator enters a name in the GUI
    2. Webcam captures N frames (default 5) while the user holds still
    3. face_recognition encodes each captured face
    4. Encodings are handed to FaceAuthenticator.add_encoding()
    5. Raw face images are not stored by default to protect privacy

SECURITY NOTE:
  Registration should be performed in a controlled environment by a trusted
  administrator. If an attacker can register themselves as an authorised user
  the entire system is compromised – this is called an "enrolment attack".

  In a production system, registration would require:
    • Multi-factor proof-of-identity before enrolment
    • Administrator approval workflow
    • Audit trail (who enrolled whom and when)
=============================================================================
"""

import cv2
import time
import numpy as np
from dataclasses import dataclass
from typing import Callable, Optional
from utils import load_haar_cascade

try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except Exception:
    face_recognition = None
    FACE_RECOGNITION_AVAILABLE = False


@dataclass
class RegistrationQuality:
    ok: bool
    score: float
    message: str
    location: Optional[tuple] = None


class UserRegister:
    """
    Captures and saves face encodings for a new authorised user.

    Parameters
    ----------
    face_auth   : FaceAuthenticator instance (receives the new encoding)
    dataset_dir : root directory where user sub-folders are stored
    n_samples   : number of face samples to capture per registration
    """

    def __init__(self, face_auth, dataset_dir: str = "dataset", n_samples: int = 5):
        self.face_auth   = face_auth
        self.dataset_dir = dataset_dir
        self.n_samples   = n_samples

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def assess_quality(self, frame: np.ndarray) -> RegistrationQuality:
        """Check whether a frame is good enough to store as an enrolment sample."""
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        brightness = float(gray.mean())
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        face_casc = load_haar_cascade("haarcascade_frontalface_default.xml")
        faces = (
            face_casc.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
            if face_casc is not None else []
        )

        if len(faces) == 0:
            return RegistrationQuality(False, 0.0, "No face detected")
        if len(faces) > 1:
            return RegistrationQuality(False, 0.25, "Only one face allowed")

        x, y, fw, fh = faces[0]
        face_area_ratio = (fw * fh) / float(w * h)
        cx, cy = x + fw / 2.0, y + fh / 2.0
        centered = abs(cx - w / 2.0) < w * 0.22 and abs(cy - h / 2.0) < h * 0.24

        brightness_score = max(0.0, min(1.0, 1.0 - abs(brightness - 120.0) / 120.0))
        blur_score = max(0.0, min(1.0, blur / 120.0))
        size_score = max(0.0, min(1.0, face_area_ratio / 0.12))
        center_score = 1.0 if centered else 0.45
        score = (
            brightness_score * 0.25
            + blur_score * 0.30
            + size_score * 0.30
            + center_score * 0.15
        )

        problems = []
        if brightness < 45:
            problems.append("Too dark")
        elif brightness > 220:
            problems.append("Too bright")
        if blur < 35:
            problems.append("Image blurry")
        if face_area_ratio < 0.035:
            problems.append("Move closer")
        if not centered:
            problems.append("Center your face")

        location = (y, x + fw, y + fh, x)
        if problems:
            return RegistrationQuality(False, score, ", ".join(problems), location)
        if score < 0.55:
            return RegistrationQuality(False, score, "Improve lighting / hold still", location)
        return RegistrationQuality(True, score, "Good sample", location)

    def register_from_frame(
        self,
        frame:      np.ndarray,
        name:       str,
        sample_idx: int = 0,
        callback:   Optional[Callable[[str], None]] = None,
    ) -> bool:
        """
        Attempt to extract a face from *frame* and register it under *name*.

        Parameters
        ----------
        frame      : BGR image from OpenCV
        name       : authorised user's name (used as folder name)
        sample_idx : which sample number this is (0..n_samples-1)
        callback   : optional function(message) for GUI status updates

        Returns
        -------
        True  if a face was found and successfully encoded / saved.
        False if no face was detected (user should try again).
        """
        def _log(msg: str) -> None:
            print(f"[Register] {msg}")
            if callback:
                callback(msg)

        if not FACE_RECOGNITION_AVAILABLE:
            _log("DEMO MODE – face_recognition not installed, faking registration")
            dummy_encoding = np.random.rand(128).astype(np.float64)
            self.face_auth.add_encoding(name, dummy_encoding)
            return True

        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        quality = self.assess_quality(frame)
        if not quality.ok:
            _log(f"Sample {sample_idx+1}: Quality {quality.score:.0%} - {quality.message}")
            return False

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        locations = [quality.location] if quality.location else []

        if not locations:
            try:
                locations = face_recognition.face_locations(rgb, model="hog")
            except RuntimeError as exc:
                _log(f"Sample {sample_idx+1}: Face detector error ({exc})")
                return False
        if not locations:
            _log(f"Sample {sample_idx+1}: No face detected – please centre your face")
            return False

        # Encode the first (largest) detected face
        try:
            encodings = face_recognition.face_encodings(rgb, locations)
        except RuntimeError as exc:
            _log(f"Sample {sample_idx+1}: Could not encode face ({exc})")
            return False
        if not encodings:
            _log(f"Sample {sample_idx+1}: Could not encode face – please try again")
            return False

        encoding = encodings[0]

        # Add encoding to the authenticator
        self.face_auth.add_encoding(name, encoding)
        _log(f"Sample {sample_idx+1}/{self.n_samples} captured for '{name}' ✓")
        return True

    def user_exists(self, name: str) -> bool:
        """Return True if *name* already has an encrypted template."""
        return name in self.face_auth.get_registered_users()

    def list_users(self):
        """Return names of all registered users from loaded templates."""
        return sorted(self.face_auth.get_registered_users())
