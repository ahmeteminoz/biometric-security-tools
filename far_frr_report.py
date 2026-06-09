"""
FAR / FRR report helper for the biometric security project.

This script uses a labelled evaluation set so the rates are mathematically
clear enough to include in a report. The live SQLite logs are useful for audit,
but true FAR/FRR needs ground-truth labels: genuine user or impostor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


THRESHOLD = 0.52


@dataclass(frozen=True)
class EvaluationAttempt:
    subject_type: str  # "genuine" or "impostor"
    distance: float    # face_recognition distance; lower means more similar


def is_accepted(distance: float, threshold: float = THRESHOLD) -> bool:
    return distance <= threshold


def compute_far_frr(attempts: Iterable[EvaluationAttempt], threshold: float = THRESHOLD):
    genuine_total = 0
    genuine_rejected = 0
    impostor_total = 0
    impostor_accepted = 0

    for attempt in attempts:
        accepted = is_accepted(attempt.distance, threshold)
        if attempt.subject_type == "genuine":
            genuine_total += 1
            if not accepted:
                genuine_rejected += 1
        elif attempt.subject_type == "impostor":
            impostor_total += 1
            if accepted:
                impostor_accepted += 1
        else:
            raise ValueError(f"Unknown subject_type: {attempt.subject_type}")

    far = impostor_accepted / impostor_total if impostor_total else 0.0
    frr = genuine_rejected / genuine_total if genuine_total else 0.0
    genuine_accepted = genuine_total - genuine_rejected
    impostor_rejected = impostor_total - impostor_accepted
    accuracy = (
        (genuine_accepted + impostor_rejected)
        / (genuine_total + impostor_total)
        if (genuine_total + impostor_total) else 0.0
    )

    return {
        "threshold": threshold,
        "genuine_total": genuine_total,
        "genuine_accepted": genuine_accepted,
        "genuine_rejected": genuine_rejected,
        "impostor_total": impostor_total,
        "impostor_rejected": impostor_rejected,
        "impostor_accepted": impostor_accepted,
        "FAR": far,
        "FRR": frr,
        "accuracy": accuracy,
    }


def demo_attempts():
    genuine_distances = [
        0.28, 0.31, 0.33, 0.34, 0.35,
        0.36, 0.38, 0.39, 0.41, 0.42,
        0.43, 0.44, 0.46, 0.47, 0.49,
        0.50, 0.52, 0.55, 0.58, 0.61,
    ]
    impostor_distances = [
        0.47, 0.53, 0.56, 0.59, 0.61,
        0.63, 0.65, 0.67, 0.69, 0.70,
        0.72, 0.74, 0.77, 0.81, 0.86,
    ]
    return [
        *(EvaluationAttempt("genuine", d) for d in genuine_distances),
        *(EvaluationAttempt("impostor", d) for d in impostor_distances),
    ]


def threshold_candidates(start: float = 0.35, stop: float = 0.65, step: float = 0.01):
    values = []
    current = start
    while current <= stop + 1e-9:
        values.append(round(current, 2))
        current += step
    return values


def choose_recommended_threshold(attempts: list[EvaluationAttempt], max_far: float = 0.10):
    """Choose the most accurate threshold while keeping FAR under a safety cap."""
    evaluated = [compute_far_frr(attempts, t) for t in threshold_candidates()]
    safe = [s for s in evaluated if s["FAR"] <= max_far]
    pool = safe if safe else evaluated
    return max(
        pool,
        key=lambda s: (
            s["accuracy"],
            -s["FAR"],
            -s["FRR"],
        ),
    ), evaluated


def print_report(stats, sweep=None):
    print("=" * 64)
    print("FAR / FRR LABELLED EVALUATION REPORT")
    print("=" * 64)
    print(f"Decision threshold: distance <= {stats['threshold']:.2f} => ACCEPT")
    if sweep:
        print()
        print("Threshold sweep:")
        print("  Threshold      FAR      FRR   Accuracy")
        print("  ---------  -------  -------  ---------")
        for row in sweep:
            if round(row["threshold"] * 100) % 5 == 0:
                marker = "  <-- recommended" if row["threshold"] == stats["threshold"] else ""
                print(
                    f"  {row['threshold']:>9.2f}  {row['FAR']:>7.2%}  "
                    f"{row['FRR']:>7.2%}  {row['accuracy']:>9.2%}{marker}"
                )
    print()
    print("Definitions:")
    print("  False Acceptance: impostor attempt incorrectly accepted")
    print("  False Rejection : genuine user incorrectly rejected")
    print()
    print("Counts:")
    print(f"  Genuine attempts          : {stats['genuine_total']}")
    print(f"  Genuine accepted          : {stats['genuine_accepted']}")
    print(f"  Genuine rejected (FR)     : {stats['genuine_rejected']}")
    print(f"  Impostor attempts         : {stats['impostor_total']}")
    print(f"  Impostor rejected         : {stats['impostor_rejected']}")
    print(f"  Impostor accepted (FA)    : {stats['impostor_accepted']}")
    print()
    print("Formulas:")
    print("  FAR = false_acceptances / impostor_attempts")
    print("  FRR = false_rejections  / genuine_attempts")
    print()
    print("Calculation:")
    print(
        f"  FAR = {stats['impostor_accepted']}/{stats['impostor_total']}"
        f" = {stats['FAR']:.2%}"
    )
    print(
        f"  FRR = {stats['genuine_rejected']}/{stats['genuine_total']}"
        f" = {stats['FRR']:.2%}"
    )
    print(f"  Overall accuracy = {stats['accuracy']:.2%}")
    print()
    print("Report sentence:")
    print(
        f"  At threshold {stats['threshold']:.2f}, the labelled evaluation produced "
        f"FAR={stats['FAR']:.2%} and FRR={stats['FRR']:.2%}. "
        f"This means {stats['impostor_accepted']} of {stats['impostor_total']} "
        f"impostor attempts were falsely accepted, while "
        f"{stats['genuine_rejected']} of {stats['genuine_total']} genuine attempts "
        f"were falsely rejected."
    )


if __name__ == "__main__":
    attempts = demo_attempts()
    recommended, sweep = choose_recommended_threshold(attempts, max_far=0.10)
    print_report(recommended, sweep)
