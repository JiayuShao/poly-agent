"""Calibration analysis — predicted vs. actual probability bucketing.

Includes:
- compute_calibration_buckets: bin predictions for visualization
- get_calibration_adjustments: generate human-readable calibration table for LLM injection
- apply_calibration_adjustment: Platt-style post-hoc adjustment of consensus probability
"""

from __future__ import annotations

import math
from io import BytesIO

import structlog

logger = structlog.get_logger()

# Module-level cache for calibration data (refreshed periodically)
_calibration_cache: dict = {"buckets": [], "timestamp": 0}


def compute_calibration_buckets(
    predictions: list[tuple[float, int]],
    num_buckets: int = 10,
) -> list[dict]:
    """Bin predictions by probability and compute observed frequency.

    Args:
        predictions: list of (predicted_prob, outcome) tuples
        num_buckets: number of bins (default 10 = 0-10%, 10-20%, ...)

    Returns:
        List of dicts with keys: bin_center, predicted_avg, observed_freq, count
    """
    bucket_width = 1.0 / num_buckets
    buckets: list[dict] = []

    for i in range(num_buckets):
        low = i * bucket_width
        high = (i + 1) * bucket_width
        center = (low + high) / 2

        in_bucket = [(p, o) for p, o in predictions if low <= p < high]
        if not in_bucket:
            buckets.append({
                "bin_center": center,
                "predicted_avg": center,
                "observed_freq": 0.0,
                "count": 0,
            })
        else:
            predicted_avg = sum(p for p, _ in in_bucket) / len(in_bucket)
            observed_freq = sum(o for _, o in in_bucket) / len(in_bucket)
            buckets.append({
                "bin_center": center,
                "predicted_avg": predicted_avg,
                "observed_freq": observed_freq,
                "count": len(in_bucket),
            })

    return buckets


def generate_calibration_chart(
    buckets: list[dict],
    title: str = "Prediction Calibration",
) -> BytesIO:
    """Generate a calibration chart as PNG in a BytesIO buffer."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    # Perfect calibration diagonal
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")

    # Plot actual calibration
    centers = [b["bin_center"] for b in buckets if b["count"] > 0]
    observed = [b["observed_freq"] for b in buckets if b["count"] > 0]
    counts = [b["count"] for b in buckets if b["count"] > 0]

    if centers:
        # Size points by count
        sizes = [max(30, min(300, c * 20)) for c in counts]
        ax.scatter(centers, observed, s=sizes, color="#4C9AFF", zorder=5,
                   label="Our predictions", edgecolors="white", linewidth=1)

        # Connect with line
        ax.plot(centers, observed, color="#4C9AFF", alpha=0.5)

    ax.set_xlabel("Predicted Probability", fontsize=12)
    ax.set_ylabel("Observed Frequency", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    # Add count annotations
    for c, o, n in zip(centers, observed, counts):
        ax.annotate(f"n={n}", (c, o), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8, alpha=0.7)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    buf.name = "calibration.png"
    return buf


def _refresh_calibration_cache() -> list[dict]:
    """Load scored predictions from DB and compute calibration buckets.

    Uses synchronous-in-async pattern because this is called from sync context.
    Returns cached buckets.
    """
    import asyncio
    import time

    # Only refresh every 10 minutes
    if _calibration_cache["buckets"] and time.time() - _calibration_cache["timestamp"] < 600:
        return _calibration_cache["buckets"]

    try:
        from src.storage.database import async_session
        from src.storage.repositories import PredictionRepo

        async def _fetch():
            async with async_session() as session:
                repo = PredictionRepo(session)
                return await repo.get_scored_predictions()

        # Try to get/create event loop
        try:
            loop = asyncio.get_running_loop()
            # We're in an async context — can't call loop.run_until_complete
            # Return cached data or empty
            return _calibration_cache["buckets"]
        except RuntimeError:
            pairs = asyncio.run(_fetch())

        if len(pairs) < 5:
            return []

        buckets = compute_calibration_buckets(pairs, num_buckets=5)
        _calibration_cache["buckets"] = buckets
        _calibration_cache["timestamp"] = time.time()
        return buckets
    except Exception:
        return _calibration_cache["buckets"]


async def async_refresh_calibration_cache() -> list[dict]:
    """Async version of cache refresh for use from async contexts."""
    import time

    if _calibration_cache["buckets"] and time.time() - _calibration_cache["timestamp"] < 600:
        return _calibration_cache["buckets"]

    try:
        from src.storage.database import async_session
        from src.storage.repositories import PredictionRepo

        async with async_session() as session:
            repo = PredictionRepo(session)
            pairs = await repo.get_scored_predictions()

        if len(pairs) < 5:
            return []

        buckets = compute_calibration_buckets(pairs, num_buckets=5)
        _calibration_cache["buckets"] = buckets
        _calibration_cache["timestamp"] = time.time()
        return buckets
    except Exception:
        return _calibration_cache["buckets"]


def get_calibration_adjustments() -> str:
    """Generate a human-readable calibration table for LLM prompt injection.

    Returns a string like:
    "Historical calibration (N=42 scored predictions):
     When we predict 10%: actual outcome rate is 18% (we're underconfident)
     When we predict 50%: actual outcome rate is 43% (we're overconfident)
     ..."
    """
    buckets = _calibration_cache.get("buckets", [])
    if not buckets:
        return ""

    total = sum(b["count"] for b in buckets)
    if total < 10:
        return ""

    lines = [f"Historical calibration (N={total} scored predictions):"]
    for b in buckets:
        if b["count"] < 2:
            continue
        predicted = b["predicted_avg"]
        observed = b["observed_freq"]
        diff = observed - predicted
        if abs(diff) < 0.03:
            note = "well calibrated"
        elif diff > 0:
            note = "we're underconfident here — actual rate is higher"
        else:
            note = "we're overconfident here — actual rate is lower"
        lines.append(
            f"  When we predict ~{predicted:.0%}: actual rate = {observed:.0%} "
            f"(n={b['count']}, {note})"
        )

    return "\n".join(lines) if len(lines) > 1 else ""


def apply_calibration_adjustment(raw_prob: float) -> float | None:
    """Apply linear interpolation calibration adjustment to a raw probability.

    Uses the calibration buckets to map predicted → observed frequency.
    Returns adjusted probability, or None if insufficient calibration data.
    """
    buckets = _calibration_cache.get("buckets", [])
    if not buckets:
        return None

    # Only apply if we have decent sample size
    total = sum(b["count"] for b in buckets)
    if total < 20:
        return None

    # Build mapping from predicted_avg → observed_freq for non-empty buckets
    points = [
        (b["predicted_avg"], b["observed_freq"])
        for b in buckets
        if b["count"] >= 3
    ]

    if len(points) < 2:
        return None

    points.sort(key=lambda x: x[0])

    # Linear interpolation
    # Clamp to range of observed data
    if raw_prob <= points[0][0]:
        adjusted = points[0][1]
    elif raw_prob >= points[-1][0]:
        adjusted = points[-1][1]
    else:
        # Find bracketing points
        for i in range(len(points) - 1):
            x0, y0 = points[i]
            x1, y1 = points[i + 1]
            if x0 <= raw_prob <= x1:
                # Linear interpolation
                t = (raw_prob - x0) / (x1 - x0) if x1 != x0 else 0.5
                adjusted = y0 + t * (y1 - y0)
                break
        else:
            return None

    # Blend: 70% raw + 30% calibration-adjusted (conservative)
    blended = 0.7 * raw_prob + 0.3 * adjusted

    # Clamp to valid range
    return max(0.01, min(0.99, blended))
