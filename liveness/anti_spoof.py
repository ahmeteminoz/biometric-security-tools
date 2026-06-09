"""
=============================================================================
  liveness/anti_spoof.py  –  Texture-Based Anti-Spoofing Analysis
=============================================================================

PURPOSE:
  Detect whether the face in a frame comes from a real person or from an
  attack medium (printed photo, phone/tablet screen, or recorded video).

HOW TEXTURE ANALYSIS WORKS:
  Attack media have distinctive texture signatures:

  1. PRINTED PHOTO:
     • Paper has a uniform, low-frequency texture with little colour depth
     • Moiré patterns appear when a camera captures printed halftone dots
     • Very low variance in Laplacian (the photo looks "too smooth")

  2. SCREEN (phone / monitor):
     • Displays emit a regular pixel grid that creates a high-frequency
       aliasing pattern not present on real skin
     • Colour saturation is often unnaturally high or exhibits blue-shift
     • Pixels cause banding artefacts in frequency analysis

  3. REAL SKIN:
     • Has rich micro-texture: pores, fine hairs, specular highlights
     • Colour varies naturally (shadows, flush, subsurface scattering)
     • Laplacian variance is moderate and spatially non-uniform

METHODS IMPLEMENTED:
  A. Laplacian Variance (blur / flatness detector)
     A very blurry or very flat region suggests a photo or screen at distance.

  B. Local Binary Pattern (LBP) histogram
     LBP encodes micro-texture by comparing each pixel to its 8 neighbours.
     Real skin has a characteristic LBP distribution; flat print/screen
     images produce a very different, more uniform histogram.

  C. Colour plane analysis
     Screens tend to have separated RGB channels; prints under flash tend
     toward yellow-orange; real faces have balanced but variable colour.

  D. Frequency analysis (FFT)
     Moiré / pixel-grid patterns show peaks in the frequency domain that
     do not appear in natural skin texture.

SCORE FUSION:
  Each method produces a score [0, 1].  Scores are combined with weights:
    final_score = Σ(weight_i × score_i) / Σ weight_i
  final_score > SPOOF_THRESHOLD → REAL
  final_score ≤ SPOOF_THRESHOLD → SPOOFED

LIMITATIONS & RESEARCH DIRECTIONS:
  • Lighting strongly affects texture analysis – poor lighting degrades accuracy
  • High-quality silicone masks defeat texture-only methods
  • More robust solutions use:
      - Remote PhotoPlethysmography (rPPG): detect the subtle colour changes
        caused by blood flow (heartbeat) – impossible to fake with a photo
      - Depth sensors (iPhone TrueDepth, Intel RealSense)
      - Infrared cameras
      - 3-D structured light
=============================================================================
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict


# ── Tunable threshold ──────────────────────────────────────────────────────
SPOOF_THRESHOLD   = 0.55   # Below this → likely spoofed
LBP_HIST_BINS     = 256
LAPLACIAN_FLAT_THRESH = 25.0  # Very flat image score


@dataclass
class SpoofAnalysis:
    """Result of one anti-spoofing analysis call."""
    is_real:          bool
    confidence:       float          # 0.0 (fake) → 1.0 (real)
    laplacian_score:  float
    lbp_score:        float
    colour_score:     float
    freq_score:       float
    message:          str


class AntiSpoofing:
    """
    Frame-level anti-spoofing using classical computer vision features.

    Call analyse(face_roi) on every frame and accumulate the results.
    A temporal majority-vote over the last N frames reduces per-frame noise.
    """

    HISTORY_LEN = 10   # frames to keep for temporal smoothing

    def __init__(self):
        self._score_history: list = []   # running list of floats

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def analyse(self, face_roi: np.ndarray) -> SpoofAnalysis:
        """
        Analyse a face region-of-interest for spoofing artefacts.

        Parameters
        ----------
        face_roi : BGR cropped face image (from OpenCV)

        Returns
        -------
        SpoofAnalysis dataclass with per-method scores and final verdict.
        """
        if face_roi is None or face_roi.size == 0:
            return SpoofAnalysis(False, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 "No face ROI provided")

        # Resize to fixed size for consistent analysis
        roi = cv2.resize(face_roi, (128, 128))

        lap_score    = self._laplacian_score(roi)
        lbp_score    = self._lbp_score(roi)
        colour_score = self._colour_score(roi)
        freq_score   = self._frequency_score(roi)

        # Weighted fusion (weights reflect empirical reliability)
        weights = [0.30, 0.35, 0.20, 0.15]
        scores  = [lap_score, lbp_score, colour_score, freq_score]
        combined = sum(w * s for w, s in zip(weights, scores))

        # Temporal smoothing: average over recent frames
        self._score_history.append(combined)
        if len(self._score_history) > self.HISTORY_LEN:
            self._score_history.pop(0)
        smoothed = float(np.mean(self._score_history))

        is_real = smoothed > SPOOF_THRESHOLD

        if is_real:
            msg = f"✓ REAL face detected (score={smoothed:.2f})"
        else:
            msg = f"⚠ Possible SPOOF detected (score={smoothed:.2f})"

        return SpoofAnalysis(
            is_real         = is_real,
            confidence      = smoothed,
            laplacian_score = lap_score,
            lbp_score       = lbp_score,
            colour_score    = colour_score,
            freq_score      = freq_score,
            message         = msg,
        )

    def reset(self) -> None:
        """Clear temporal history (call when starting a new session)."""
        self._score_history.clear()

    # ─────────────────────────────────────────────────────────────────────
    # Method A – Laplacian Variance
    # ─────────────────────────────────────────────────────────────────────

    def _laplacian_score(self, roi: np.ndarray) -> float:
        """
        High variance in the Laplacian → sharp micro-texture (real face).
        Very low variance → flat/blurry (photo or far-away screen).

        Returns a score 0.0–1.0 where higher = more likely real.
        """
        gray    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Normalise: below LAPLACIAN_FLAT_THRESH is suspicious
        # Cap at 300 to avoid over-weighting extremely sharp frames
        score = np.clip(lap_var / 300.0, 0.0, 1.0)
        return float(score)

    # ─────────────────────────────────────────────────────────────────────
    # Method B – Local Binary Pattern histogram entropy
    # ─────────────────────────────────────────────────────────────────────

    def _lbp_score(self, roi: np.ndarray) -> float:
        """
        Compute the LBP histogram and measure its entropy.

        Real skin has a rich, varied LBP histogram (high entropy).
        Print/screen tends toward a more uniform or spiky distribution.

        Returns 0.0–1.0 (higher = more likely real).
        """
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        lbp  = self._compute_lbp(gray)

        hist, _ = np.histogram(lbp.ravel(), bins=LBP_HIST_BINS, range=(0, LBP_HIST_BINS))
        hist    = hist.astype(np.float64)
        hist   /= (hist.sum() + 1e-7)

        # Shannon entropy: H = -Σ p log p
        entropy = -np.sum(hist * np.log2(hist + 1e-10))

        # Normalise: entropy of uniform distribution over 256 bins ≈ 8 bits
        score = np.clip(entropy / 8.0, 0.0, 1.0)
        return float(score)

    @staticmethod
    def _compute_lbp(gray: np.ndarray, radius: int = 1) -> np.ndarray:
        """
        Compute a basic 8-neighbour LBP map.

        For each pixel, compare it to each of its 8 neighbours.
        Set bit k if neighbour k ≥ centre pixel.
        Result is an 8-bit code per pixel (0–255).
        """
        lbp = np.zeros_like(gray, dtype=np.uint8)
        h, w = gray.shape

        # 8 neighbours (clockwise from top-left)
        offsets = [(-1, -1), (-1, 0), (-1, 1),
                   ( 0,  1), ( 1,  1), ( 1, 0),
                   ( 1, -1), ( 0, -1)]

        for bit, (dy, dx) in enumerate(offsets):
            shifted = np.roll(np.roll(gray, dy, axis=0), dx, axis=1)
            lbp    |= ((shifted >= gray).astype(np.uint8) << bit)

        # Zero out border pixels (they used wrapped pixels)
        lbp[:radius, :]  = 0
        lbp[-radius:, :] = 0
        lbp[:, :radius]  = 0
        lbp[:, -radius:] = 0

        return lbp

    # ─────────────────────────────────────────────────────────────────────
    # Method C – Colour plane analysis
    # ─────────────────────────────────────────────────────────────────────

    def _colour_score(self, roi: np.ndarray) -> float:
        """
        Analyse per-channel statistics.

        Real faces:
          • Moderate saturation in HSV
          • Positive correlation between R and G channels (skin tones)
          • Local colour variance (shadows, highlights)

        Screens: over-saturated colours; uniform planes
        Photos:  may be desaturated or have flash artefacts

        Returns 0.0–1.0.
        """
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).astype(np.float32)
        sat_mean = hsv[:, :, 1].mean()      # 0–255
        sat_std  = hsv[:, :, 1].std()

        # Reasonable saturation range for skin: 30–180, std > 15
        sat_in_range = 1.0 if 20 < sat_mean < 200 else 0.5
        sat_varied   = np.clip(sat_std / 40.0, 0.0, 1.0)

        # Local colour variance (block-wise)
        blocks_var = []
        bsize = 32
        for r in range(0, roi.shape[0], bsize):
            for c in range(0, roi.shape[1], bsize):
                block = roi[r:r+bsize, c:c+bsize]
                if block.size > 0:
                    blocks_var.append(float(block.var()))
        mean_block_var = np.mean(blocks_var) if blocks_var else 0.0
        var_score = np.clip(mean_block_var / 1500.0, 0.0, 1.0)

        score = 0.4 * sat_in_range + 0.3 * sat_varied + 0.3 * var_score
        return float(np.clip(score, 0.0, 1.0))

    # ─────────────────────────────────────────────────────────────────────
    # Method D – Frequency / Moiré analysis
    # ─────────────────────────────────────────────────────────────────────

    def _frequency_score(self, roi: np.ndarray) -> float:
        """
        Apply 2-D FFT and look for periodic artefacts (moiré / pixel grids).

        Printed photos scanned under a camera can show moiré: periodic
        interference between the camera sensor grid and the print's halftone
        dot pattern.  This appears as symmetric peaks in the frequency domain
        away from the DC component (centre of the magnitude spectrum).

        If the high-frequency energy is dominated by a few sharp peaks,
        a grid structure is suspected → likely a screen or print.

        Returns 0.0–1.0 (higher = more likely real).
        """
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # 2-D DFT, shift DC to centre
        dft     = np.fft.fft2(gray)
        shifted = np.fft.fftshift(dft)
        mag     = np.log1p(np.abs(shifted))  # log scale for visualisation

        # Suppress DC component
        cx, cy = mag.shape[1] // 2, mag.shape[0] // 2
        mag[cy-5:cy+5, cx-5:cx+5] = 0

        # Peak-to-mean ratio: high ratio → periodic structure (suspicious)
        if mag.mean() < 1e-6:
            return 0.5
        peak_ratio = mag.max() / (mag.mean() + 1e-6)

        # Empirically: real faces have ratio < 50; screens/prints can exceed 150
        score = float(np.clip(1.0 - (peak_ratio - 50.0) / 200.0, 0.0, 1.0))
        return score
