"""
=============================================================================
  security_metrics.py  –  FAR/FRR Visualiser & Security Analysis Tool
=============================================================================

PURPOSE:
  Educational standalone script that:
    1. Generates a ROC / DET curve showing the FAR/FRR trade-off
    2. Reads the SQLite log database and shows authentication statistics
    3. Explains threshold tuning graphically

  Run independently of the main application:
    python security_metrics.py

EDUCATIONAL VALUE:
  Students can run this after accumulating authentication attempts to see
  how the system's security metrics change with the threshold.
=============================================================================
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def simulate_far_frr_curve():
    """
    Simulate how FAR and FRR change across different thresholds and print
    a text-based curve. (Avoids matplotlib dependency.)
    """
    print("\n" + "═"*62)
    print("  FAR / FRR vs THRESHOLD (simulated Gaussian distributions)")
    print("═"*62)

    # Simulate genuine match distances (normally distributed around 0.35)
    np.random.seed(42)
    genuine_distances   = np.random.normal(0.35, 0.08, 1000).clip(0, 1)
    # Simulate impostor distances (normally distributed around 0.65)
    impostor_distances  = np.random.normal(0.65, 0.10, 1000).clip(0, 1)

    thresholds = np.arange(0.30, 0.75, 0.05)

    print(f"\n  {'Threshold':>10}  {'FAR':>8}  {'FRR':>8}  {'EER?':>6}")
    print(f"  {'-'*10}  {'-'*8}  {'-'*8}  {'-'*6}")

    far_vals, frr_vals = [], []
    for t in thresholds:
        far = float(np.mean(impostor_distances <= t))
        frr = float(np.mean(genuine_distances  >  t))
        far_vals.append(far)
        frr_vals.append(frr)
        eer_marker = "← EER" if abs(far - frr) < 0.04 else ""
        print(f"  {t:>10.2f}  {far:>7.1%}  {frr:>7.1%}  {eer_marker}")

    print(f"""
  Interpretation:
    • Low threshold (0.30) → very strict → high FRR, very low FAR
    • High threshold (0.70) → very permissive → low FRR, high FAR
    • EER point: where FAR ≈ FRR (best balanced operating point)

  Default threshold in this system: 0.50
    → FAR ≈ {float(np.mean(impostor_distances <= 0.50)):.1%}
    → FRR ≈ {float(np.mean(genuine_distances   > 0.50)):.1%}
    """)


def show_db_stats():
    """Read the SQLite log and print statistics."""
    db_path = os.path.join("database", "database.db")
    if not os.path.exists(db_path):
        print("\n  [INFO] No database found – run the main app first to generate logs.")
        return

    from database.logs import LogManager
    lm = LogManager()
    lm.setup()
    stats = lm.compute_far_frr()
    rows  = lm.get_recent_attempts(20)

    print("\n" + "═"*62)
    print("  DATABASE STATISTICS")
    print("═"*62)
    print(f"  FAR  (False Acceptance Rate) : {stats['FAR']:.2%}")
    print(f"  FRR  (False Rejection Rate)  : {stats['FRR']:.2%}")
    print(f"\n  Genuine attempts  : {stats['genuine_total']}")
    print(f"    Correctly granted : {stats['genuine_total'] - stats['genuine_rejected']}")
    print(f"    Incorrectly rejected : {stats['genuine_rejected']}")
    print(f"\n  Impostor attempts : {stats['impostor_total']}")
    print(f"    Correctly denied  : {stats['impostor_total'] - stats['impostor_accepted']}")
    print(f"    Incorrectly accepted : {stats['impostor_accepted']}")

    print("\n  Recent attempts:")
    print(f"  {'Time':>8}  {'User':<16}  {'Result':>8}  {'Conf':>6}")
    print(f"  {'-'*8}  {'-'*16}  {'-'*8}  {'-'*6}")
    for r in rows[:15]:
        icon = "GRANTED" if r["granted"] else "DENIED "
        ts   = r["timestamp"][11:19]
        conf = f"{r['confidence']:.0%}" if r['confidence'] else "—"
        print(f"  {ts:>8}  {r['username']:<16}  {icon}  {conf:>6}")


def explain_attacks():
    """Print a structured explanation of spoofing attacks."""
    print("\n" + "═"*62)
    print("  SPOOFING ATTACK TAXONOMY")
    print("═"*62)
    attacks = [
        ("Printed Photo",   "2-D",   "Easy",   "Flat texture, low Laplacian variance, moiré pattern"),
        ("Screen Display",  "2-D",   "Easy",   "Pixel grid FFT peaks, unnatural saturation"),
        ("Video Replay",    "2-D",   "Medium", "Blink & head movement defeat static video; random challenge defeats looped video"),
        ("3-D Printed Mask","3-D",   "Hard",   "Texture analysis may miss; IR or depth sensor needed"),
        ("Silicone Mask",   "3-D",   "Hard",   "Defeats most optical methods; requires rPPG or IR"),
    ]
    for name, dim, difficulty, detection in attacks:
        print(f"\n  Attack : {name}")
        print(f"  Dim.   : {dim}   Difficulty: {difficulty}")
        print(f"  Detect : {detection}")


if __name__ == "__main__":
    print("\n" + "▓"*62)
    print("  BIOMETRIC SECURITY METRICS & EDUCATION MODULE")
    print("▓"*62)

    simulate_far_frr_curve()
    show_db_stats()
    explain_attacks()

    print("\n" + "═"*62)
    print("  Run  python main.py  to launch the full system.")
    print("═"*62 + "\n")
