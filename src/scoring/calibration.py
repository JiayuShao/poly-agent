"""Advanced calibration analysis and post-hoc probability adjustment.

Includes:
- compute_calibration_buckets: bin predictions for visualization
- generate_calibration_chart: PNG reliability diagram
- get_calibration_adjustments: human-readable table for LLM injection
- apply_calibration_adjustment: multi-method post-hoc correction
  - Temperature scaling (single learned parameter, robust with limited data)
  - Extremity correction (dampen overconfident extreme predictions)
  - Per-category calibration (different bias profiles for politics/crypto/sports)
  - Platt scaling fallback (linear interpolation from buckets)
"""

from __future__ import annotations

import asyncio
import math
from io import BytesIO

import structlog

logger = structlog.get_logger()

# Module-level cache for calibration data (refreshed periodically)
_calibration_cache: dict = {
    "buckets": [],
    "timestamp": 0,
    "temperature": None,
    "category_temperatures": {},
    "scored_predictions": [],
}
_cache_lock = asyncio.Lock()

# --- Extremity correction parameters ---
# LLMs are systematically overconfident at extremes (20-60% ECE per research)
# Dampen predictions beyond these thresholds toward the threshold
EXTREMITY_HIGH_THRESHOLD = 0.85
EXTREMITY_LOW_THRESHOLD = 0.15
EXTREMITY_DAMPEN_FACTOR = 0.6  # How much to pull back (0=no effect, 1=full clamp)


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


# === Temperature Scaling ===


def _fit_temperature(predictions: list[tuple[float, int]]) -> float | None:
    """Fit a temperature scaling parameter to minimize NLL.

    Temperature scaling (Guo et al. 2017): apply T to logits before sigmoid.
    A single parameter T is learned to minimize negative log-likelihood.

    T > 1 means model is overconfident (need to soften predictions)
    T < 1 means model is underconfident (need to sharpen predictions)

    Returns optimal temperature, or None if insufficient data.
    """
    if len(predictions) < 10:
        return None

    # Convert probabilities to logits
    logits = []
    outcomes = []
    for p, o in predictions:
        p_clamped = max(0.001, min(0.999, p))
        logits.append(math.log(p_clamped / (1 - p_clamped)))
        outcomes.append(o)

    # Grid search for optimal temperature (simple but effective)
    best_t = 1.0
    best_nll = float("inf")

    for t_int in range(10, 301):  # T from 0.1 to 3.0
        t = t_int / 100.0
        nll = 0.0
        for logit, outcome in zip(logits, outcomes):
            scaled_logit = logit / t
            # Numerically stable sigmoid
            if scaled_logit >= 0:
                p_scaled = 1 / (1 + math.exp(-scaled_logit))
            else:
                exp_l = math.exp(scaled_logit)
                p_scaled = exp_l / (1 + exp_l)
            p_scaled = max(1e-7, min(1 - 1e-7, p_scaled))
            if outcome == 1:
                nll -= math.log(p_scaled)
            else:
                nll -= math.log(1 - p_scaled)
        nll /= len(predictions)

        if nll < best_nll:
            best_nll = nll
            best_t = t

    return best_t


def _apply_temperature(prob: float, temperature: float) -> float:
    """Apply temperature scaling to a probability."""
    p_clamped = max(0.001, min(0.999, prob))
    logit = math.log(p_clamped / (1 - p_clamped))
    scaled_logit = logit / temperature

    # Numerically stable sigmoid
    if scaled_logit >= 0:
        result = 1 / (1 + math.exp(-scaled_logit))
    else:
        exp_l = math.exp(scaled_logit)
        result = exp_l / (1 + exp_l)

    return max(0.01, min(0.99, result))


# === Extremity Correction ===


def _apply_extremity_correction(prob: float) -> float:
    """Dampen predictions at extremes toward more moderate values.

    Research shows LLMs are systematically overconfident at extremes.
    This pulls high predictions toward EXTREMITY_HIGH_THRESHOLD and
    low predictions toward EXTREMITY_LOW_THRESHOLD.
    """
    if prob > EXTREMITY_HIGH_THRESHOLD:
        excess = prob - EXTREMITY_HIGH_THRESHOLD
        prob = EXTREMITY_HIGH_THRESHOLD + excess * (1 - EXTREMITY_DAMPEN_FACTOR)
    elif prob < EXTREMITY_LOW_THRESHOLD:
        excess = EXTREMITY_LOW_THRESHOLD - prob
        prob = EXTREMITY_LOW_THRESHOLD - excess * (1 - EXTREMITY_DAMPEN_FACTOR)
    return max(0.01, min(0.99, prob))


# === Cache Management ===


def _refresh_calibration_cache() -> list[dict]:
    """Load scored predictions from DB and compute calibration data.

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
            asyncio.get_running_loop()
            # We're in an async context -- can't call loop.run_until_complete
            # Return cached data or empty
            return _calibration_cache["buckets"]
        except RuntimeError:
            pairs = asyncio.run(_fetch())

        if len(pairs) < 5:
            return []

        buckets = compute_calibration_buckets(pairs, num_buckets=5)
        _calibration_cache["buckets"] = buckets
        _calibration_cache["scored_predictions"] = pairs
        _calibration_cache["timestamp"] = time.time()

        # Fit temperature scaling
        temperature = _fit_temperature(pairs)
        _calibration_cache["temperature"] = temperature

        return buckets
    except Exception:
        return _calibration_cache["buckets"]


async def async_refresh_calibration_cache() -> list[dict]:
    """Async version of cache refresh for use from async contexts.

    Uses a lock to prevent concurrent tasks from partially updating the cache.
    """
    import time

    if _calibration_cache["buckets"] and time.time() - _calibration_cache["timestamp"] < 600:
        return _calibration_cache["buckets"]

    async with _cache_lock:
        # Re-check after acquiring lock (another task may have refreshed)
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

            # Fit temperature scaling
            temperature = _fit_temperature(pairs)

            # Fit per-category temperatures
            cat_temps = {}
            try:
                async with async_session() as session:
                    repo = PredictionRepo(session)
                    cat_temps = await _fit_category_temperatures(repo)
            except Exception:
                pass

            # Atomic cache update: assign all fields together
            _calibration_cache["buckets"] = buckets
            _calibration_cache["scored_predictions"] = pairs
            _calibration_cache["temperature"] = temperature
            _calibration_cache["category_temperatures"] = cat_temps
            _calibration_cache["timestamp"] = time.time()

            return buckets
        except Exception:
            return _calibration_cache["buckets"]


async def _fit_category_temperatures(repo) -> dict[str, float]:
    """Fit per-category temperature parameters.

    Returns dict mapping category -> temperature.
    """
    category_temps = {}
    try:
        from src.storage.database import async_session

        # Get scored predictions with category info
        scored = await repo.get_scored_with_predictions()
        if not scored:
            return {}

        # Group by category
        by_category: dict[str, list[tuple[float, int]]] = {}
        for pred, score in scored:
            cat = getattr(pred, "market_id", "")
            # Try to get category from market
            try:
                async with async_session() as session:
                    from src.storage.repositories import MarketRepo
                    mkt_repo = MarketRepo(session)
                    market = await mkt_repo.get(pred.market_id)
                    cat = getattr(market, "category", "") if market else ""
            except Exception:
                cat = ""

            if cat:
                by_category.setdefault(cat, []).append(
                    (pred.predicted_prob, score.outcome)
                )

        # Fit temperature for each category with enough data
        for cat, preds in by_category.items():
            if len(preds) >= 15:
                temp = _fit_temperature(preds)
                if temp is not None:
                    category_temps[cat] = temp
    except Exception:
        pass

    return category_temps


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

    # Add temperature scaling info
    temperature = _calibration_cache.get("temperature")
    if temperature is not None:
        if temperature > 1.1:
            lines.append(f"  System tendency: OVERCONFIDENT (T={temperature:.2f})")
        elif temperature < 0.9:
            lines.append(f"  System tendency: UNDERCONFIDENT (T={temperature:.2f})")
        else:
            lines.append(f"  System tendency: WELL CALIBRATED (T={temperature:.2f})")

    for b in buckets:
        if b["count"] < 2:
            continue
        predicted = b["predicted_avg"]
        observed = b["observed_freq"]
        diff = observed - predicted
        if abs(diff) < 0.03:
            note = "well calibrated"
        elif diff > 0:
            note = "we're underconfident here -- actual rate is higher"
        else:
            note = "we're overconfident here -- actual rate is lower"
        lines.append(
            f"  When we predict ~{predicted:.0%}: actual rate = {observed:.0%} "
            f"(n={b['count']}, {note})"
        )

    return "\n".join(lines) if len(lines) > 1 else ""


def apply_calibration_adjustment(
    raw_prob: float,
    category: str = "",
) -> float | None:
    """Apply multi-method calibration adjustment to a raw probability.

    Adjustment pipeline (in order):
    1. Temperature scaling (if fitted) -- single learned parameter
    2. Extremity correction -- dampen overconfident extremes
    3. Platt scaling fallback -- linear interpolation from buckets (if no temperature)

    Returns adjusted probability, or None if insufficient calibration data.
    """
    buckets = _calibration_cache.get("buckets", [])
    if not buckets:
        return None

    total = sum(b["count"] for b in buckets)
    if total < 20:
        return None

    # 1. Temperature scaling (preferred method -- more robust with limited data)
    temperature = None

    # Try category-specific temperature first
    if category:
        cat_temps = _calibration_cache.get("category_temperatures", {})
        temperature = cat_temps.get(category)

    # Fall back to global temperature
    if temperature is None:
        temperature = _calibration_cache.get("temperature")

    if temperature is not None and temperature > 0:
        adjusted = _apply_temperature(raw_prob, temperature)
    else:
        # Platt scaling fallback -- linear interpolation from buckets
        adjusted = _platt_scaling_fallback(raw_prob, buckets)
        if adjusted is None:
            return None

    # 2. Extremity correction (always applied)
    adjusted = _apply_extremity_correction(adjusted)

    # 3. Blend with raw probability (conservative)
    # Blend ratio increases with data: more scored predictions = more trust in calibration.
    # Cap at 0.8 until 200+ data points to avoid over-trusting early calibration.
    max_blend = 0.8 if total < 200 else 1.0
    if temperature is not None:
        blend = min(0.4, max_blend)  # temperature-scaled: up to 40% calibration weight
        blended = (1.0 - blend) * raw_prob + blend * adjusted
    else:
        blend = min(0.3, max_blend)  # Platt fallback: up to 30% calibration weight
        blended = (1.0 - blend) * raw_prob + blend * adjusted

    return max(0.01, min(0.99, blended))


def _platt_scaling_fallback(raw_prob: float, buckets: list[dict]) -> float | None:
    """Original linear interpolation from calibration buckets."""
    points = [
        (b["predicted_avg"], b["observed_freq"])
        for b in buckets
        if b["count"] >= 3
    ]

    if len(points) < 2:
        return None

    points.sort(key=lambda x: x[0])

    if raw_prob <= points[0][0]:
        return points[0][1]
    elif raw_prob >= points[-1][0]:
        return points[-1][1]
    else:
        for i in range(len(points) - 1):
            x0, y0 = points[i]
            x1, y1 = points[i + 1]
            if x0 <= raw_prob <= x1:
                t = (raw_prob - x0) / (x1 - x0) if x1 != x0 else 0.5
                return y0 + t * (y1 - y0)

    return None
