"""
=============================================================================
  auth/face_auth.py  –  Face Recognition & Authentication Engine
=============================================================================

PURPOSE:
  Core face-recognition logic.  Responsibilities:
    • Load saved face encodings from disk (dataset/ folder)
    • Given a camera frame, find faces and compare against known encodings
    • Return an AuthResult containing the matched name, confidence score,
      and a pass/fail decision based on a configurable threshold

HOW FACE RECOGNITION WORKS (student explanation):
  The face_recognition library (built on dlib) converts a face image into
  a 128-dimensional numerical vector called an "encoding". Two photos of the
  same person produce very similar vectors; photos of different people produce
  very different vectors. We measure similarity with Euclidean distance:
    • distance ≈ 0.0  →  perfect match (same photo)
    • distance < 0.45 →  strong match (same person, different photos)
    • distance > 0.60 →  different person
  We convert distance → confidence:  confidence = max(0, 1 − distance)

FALSE ACCEPTANCE RATE (FAR) & FALSE REJECTION RATE (FRR):
  • FAR  = accepted_impostors  / total_impostor_attempts
  • FRR  = rejected_genuine    / total_genuine_attempts
  Lowering the threshold decreases FAR (harder to spoof) but increases FRR
  (more genuine users rejected). Raising it does the opposite. The optimal
  operating point depends on the security requirements of the application.
=============================================================================
"""

import os
import pickle
import shutil
import numpy as np
from dataclasses import dataclass, field
from typing      import Optional, List, Tuple

try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except Exception as exc:
    face_recognition = None
    FACE_RECOGNITION_AVAILABLE = False
    print(f"[WARN] face_recognition unavailable ({exc}) – running in DEMO mode")

import cv2
from utils import load_haar_cascade
from security.template_crypto import (
    TemplateCryptoError,
    decrypt_payload,
    encrypt_payload,
    is_encrypted,
)


# ── Tunable security threshold ─────────────────────────────────────────────
# Decrease → stricter (higher FRR, lower FAR)
# Increase → more permissive (lower FRR, higher FAR)
RECOGNITION_THRESHOLD = 0.52   # Euclidean distance cut-off


@dataclass
class AuthResult:
    """
    Immutable result object returned by FaceAuthenticator.authenticate().
    Using a dataclass keeps the API clean and self-documenting.
    """
    name:       str            # Matched user name or "Unknown"
    confidence: float          # 0.0 – 1.0  (1.0 = perfect match)
    granted:    bool           # True  → ACCESS GRANTED
    distance:   float          # Raw Euclidean distance (lower = better)
    face_location: Optional[Tuple[int,int,int,int]] = None  # (top,r,bot,l)
    message:    str            = ""


class FaceAuthenticator:
    """
    Manages known-face encodings and performs frame-level authentication.

    Attributes
    ----------
    dataset_dir   : path to folder where user images / encodings are stored
    encodings_file: encrypted pickle file caching all 128-d face vectors
    known_encodings: list of np.arrays, one per registered face
    known_names    : parallel list of user names
    threshold      : Euclidean-distance cut-off for a positive match
    """

    def __init__(
        self,
        dataset_dir:   str   = "dataset",
        encodings_file:str   = "dataset/encodings.pkl",
        threshold:     float = RECOGNITION_THRESHOLD,
    ):
        self.dataset_dir    = dataset_dir
        self.encodings_file = encodings_file
        self.threshold      = threshold
        self.known_encodings: List[np.ndarray] = []
        self.known_names:     List[str]        = []

        os.makedirs(dataset_dir, exist_ok=True)

    # ─────────────────────────────────────────────────────────────────────
    # Loading
    # ─────────────────────────────────────────────────────────────────────

    def load_known_faces(self) -> None:
        """
        Load face encodings from the encrypted cache. If the cache is missing
        (first run) we rebuild it by scanning the dataset/ folder.
        """
        if os.path.exists(self.encodings_file):
            with open(self.encodings_file, "rb") as f:
                blob = f.read()

            plaintext_cache = not is_encrypted(blob)
            if not plaintext_cache:
                data = pickle.loads(decrypt_payload(blob))
            else:
                data = pickle.loads(blob)

            self.known_encodings = data.get("encodings", [])
            self.known_names     = data.get("names",     [])
            if plaintext_cache:
                self._migrate_plaintext_cache()
                self._save_encodings()
            print(f"[FaceAuth] Loaded {len(self.known_names)} face(s) from cache.")
        else:
            print("[FaceAuth] No encoding cache found – rebuilding from images …")
            self._rebuild_encodings()

    def _rebuild_encodings(self) -> None:
        """
        Walk dataset/<username>/ sub-folders, encode every image, and save.
        Expected structure:
            dataset/
              alice/   photo1.jpg  photo2.jpg …
              bob/     photo1.jpg …
        """
        if not FACE_RECOGNITION_AVAILABLE:
            print("[FaceAuth] DEMO mode – skipping encoding rebuild.")
            return

        encodings, names = [], []

        for person_name in os.listdir(self.dataset_dir):
            person_dir = os.path.join(self.dataset_dir, person_name)
            if not os.path.isdir(person_dir):
                continue

            for fname in os.listdir(person_dir):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img_path = os.path.join(person_dir, fname)
                image    = face_recognition.load_image_file(img_path)
                found    = face_recognition.face_encodings(image)

                if found:
                    encodings.append(found[0])
                    names.append(person_name)
                    print(f"  ✓ Encoded {person_name} ← {fname}")
                else:
                    print(f"  ✗ No face found in {img_path}")

        self.known_encodings = encodings
        self.known_names     = names
        self._save_encodings()

    def _save_encodings(self) -> None:
        """Persist encrypted encodings so biometric templates are not stored plainly."""
        payload = pickle.dumps({
            "encodings": self.known_encodings,
            "names": self.known_names,
        })
        with open(self.encodings_file, "wb") as f:
            f.write(encrypt_payload(payload))
        print(f"[FaceAuth] Saved {len(self.known_names)} encrypted encoding(s) to cache.")

    def _migrate_plaintext_cache(self) -> None:
        """Back up an old plaintext cache and rewrite it in encrypted form."""
        backup = f"{self.encodings_file}.plaintext.bak"
        if not os.path.exists(backup):
            shutil.copy2(self.encodings_file, backup)
        print(f"[FaceAuth] Plaintext encoding cache detected; backup saved to {backup}.")

    def add_encoding(self, name: str, encoding: np.ndarray) -> None:
        """
        Called by UserRegister after capturing a new face.
        Appends the encoding to memory and refreshes the cache.
        """
        self.known_encodings.append(encoding)
        self.known_names.append(name)
        self._save_encodings()

    # ─────────────────────────────────────────────────────────────────────
    # Authentication
    # ─────────────────────────────────────────────────────────────────────

    def authenticate(self, frame: np.ndarray) -> List[AuthResult]:
        """
        Detect all faces in *frame* and return an AuthResult for each one.

        Parameters
        ----------
        frame : BGR image from OpenCV (numpy array)

        Returns
        -------
        list of AuthResult – empty if no faces detected.

        Algorithm
        ---------
        1. Convert BGR → RGB (face_recognition expects RGB)
        2. Detect face locations (HOG model – fast, CPU-friendly)
        3. For each face, compute 128-d encoding
        4. Compare against every known encoding (Euclidean distance)
        5. Best match wins; grant access if distance < threshold
        """
        results = []

        if not FACE_RECOGNITION_AVAILABLE:
            # DEMO mode: return a synthetic result so GUI still works
            return [AuthResult(
                name="DEMO_USER", confidence=0.85, granted=True,
                distance=0.15, message="DEMO MODE – library not installed"
            )]

        if not self.known_encodings:
            return [AuthResult(
                name="Unknown", confidence=0.0, granted=False,
                distance=1.0, message="No registered users found"
            )]

        # Step 1 & 2 – locate faces
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame = np.ascontiguousarray(rgb_frame, dtype=np.uint8)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_casc = load_haar_cascade("haarcascade_frontalface_default.xml")
        faces = (
            face_casc.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
            if face_casc is not None else []
        )
        face_locations = [(y, x + w, y + h, x) for (x, y, w, h) in faces]

        if not face_locations:
            try:
                face_locations = face_recognition.face_locations(rgb_frame, model="hog")
            except RuntimeError as exc:
                print(f"[FaceAuth] Face detector error: {exc}")
                return []

        if not face_locations:
            return []

        # Step 3 – encode each detected face
        try:
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        except RuntimeError as exc:
            print(f"[FaceAuth] Face encoding error: {exc}")
            return []

        for encoding, location in zip(face_encodings, face_locations):

            # Step 4 – compare against known faces
            distances = face_recognition.face_distance(
                self.known_encodings, encoding
            )  # returns array of floats, one per known face

            best_idx      = int(np.argmin(distances))
            best_distance = float(distances[best_idx])
            confidence    = max(0.0, 1.0 - best_distance)

            # Step 5 – threshold decision
            if best_distance <= self.threshold:
                name    = self.known_names[best_idx]
                granted = True
                message = "ACCESS GRANTED"
            else:
                name    = "Unknown"
                granted = False
                message = "ACCESS DENIED – face not recognised"

            results.append(AuthResult(
                name          = name,
                confidence    = confidence,
                granted       = granted,
                distance      = best_distance,
                face_location = location,
                message       = message,
            ))

        return results

    # ─────────────────────────────────────────────────────────────────────
    # Utility
    # ─────────────────────────────────────────────────────────────────────

    def get_registered_users(self) -> List[str]:
        """Return a deduplicated list of registered user names."""
        return list(set(self.known_names))

    def remove_user(self, name: str) -> bool:
        """
        Remove all encodings for *name* and refresh the cache.
        Returns True if anything was removed.
        """
        indices_to_keep = [
            i for i, n in enumerate(self.known_names) if n != name
        ]
        if len(indices_to_keep) == len(self.known_names):
            return False  # name not found

        self.known_encodings = [self.known_encodings[i] for i in indices_to_keep]
        self.known_names     = [self.known_names[i]     for i in indices_to_keep]
        self._save_encodings()

        # Remove image files too
        person_dir = os.path.join(self.dataset_dir, name)
        if os.path.isdir(person_dir):
            import shutil
            shutil.rmtree(person_dir)

        return True
