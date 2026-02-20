"""Brier score computation for prediction accuracy."""

from __future__ import annotations


def brier_score(predicted_prob: float, outcome: int) -> float:
    """Compute Brier score for a single prediction.

    Args:
        predicted_prob: Predicted probability of YES (0.0 to 1.0)
        outcome: Actual outcome (1=YES, 0=NO)

    Returns:
        Brier score (0.0 = perfect, 1.0 = worst possible)
    """
    return (predicted_prob - outcome) ** 2


def average_brier(scores: list[float]) -> float:
    """Compute average Brier score over multiple predictions."""
    if not scores:
        return 0.0
    return sum(scores) / len(scores)
