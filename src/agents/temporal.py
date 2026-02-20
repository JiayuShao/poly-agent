"""Temporal reasoning -- time-aware context for forecasting.

Provides:
- Time-to-resolution analysis for adjusting probabilities
- Foreknowledge bias detection (training data contamination checks)
"""

from __future__ import annotations

from datetime import datetime, timezone

import structlog

logger = structlog.get_logger()

# Model training data cutoff dates (approximate)
# These are conservative estimates -- actual cutoffs may be slightly later
MODEL_KNOWLEDGE_CUTOFFS = {
    "claude-haiku-4-5-20251001": datetime(2025, 4, 1, tzinfo=timezone.utc),
    "claude-sonnet-4-20250514": datetime(2025, 4, 1, tzinfo=timezone.utc),
    "claude-opus-4-20250514": datetime(2025, 4, 1, tzinfo=timezone.utc),
    # Default fallback for unknown models
    "default": datetime(2025, 4, 1, tzinfo=timezone.utc),
}


def compute_temporal_context(market) -> str:
    """Compute temporal context string for a market.

    Analyzes time remaining until market resolution and returns
    a human-readable description for forecaster prompt injection.

    Args:
        market: MarketRow with end_date field

    Returns:
        Temporal context string, or empty string if no end_date.
    """
    end_date = getattr(market, "end_date", None)
    if not end_date:
        return ""

    now = datetime.now(timezone.utc)

    # Handle naive datetimes by assuming UTC
    if end_date.tzinfo is None:
        end_date = end_date.replace(tzinfo=timezone.utc)

    remaining = end_date - now

    if remaining.total_seconds() <= 0:
        return (
            "TEMPORAL NOTE: This market's end date has PASSED. "
            "The outcome may already be determined. "
            "Strongly anchor to current market price or known outcome."
        )

    days = remaining.days
    hours = remaining.seconds // 3600

    # Classify temporal regime
    if days == 0 and hours < 6:
        regime = "IMMINENT"
        description = (
            f"Only {hours}h remaining. At this point, most information is priced in. "
            f"Major surprises are unlikely unless a breaking event occurs. "
            f"Strong prior: market price is likely close to correct. "
            f"If the event hasn't happened yet, lean toward NO outcome."
        )
    elif days <= 1:
        regime = "VERY_SHORT"
        description = (
            f"~{days}d {hours}h remaining. Very little time for new developments. "
            f"Weight current trajectory heavily. Events not yet materializing "
            f"should significantly lower YES probability."
        )
    elif days <= 7:
        regime = "SHORT"
        description = (
            f"{days} days remaining. Limited window for developments. "
            f"Base rates for 'will X happen within a week' are typically lower "
            f"than people intuitively expect. Be skeptical of dramatic predictions."
        )
    elif days <= 30:
        regime = "MEDIUM"
        description = (
            f"{days} days remaining (~{days // 7} weeks). "
            f"Moderate time for developments. Balance current signals with "
            f"possibility of change. Consider analogous situations that "
            f"resolved in similar timeframes."
        )
    elif days <= 90:
        regime = "LONG"
        description = (
            f"{days} days remaining (~{days // 30} months). "
            f"Significant time for new developments. Anchor less to current "
            f"state, more to base rates. Many things can change."
        )
    else:
        regime = "VERY_LONG"
        description = (
            f"{days} days remaining (~{days // 30} months). "
            f"Very long horizon -- heavy uncertainty. "
            f"Anchor primarily to historical base rates. "
            f"Current news and market prices are less predictive."
        )

    closing_str = end_date.strftime("%Y-%m-%d %H:%M UTC")
    return (
        f"TEMPORAL CONTEXT [regime={regime}]: Market closes {closing_str}. "
        f"{description}"
    )


def check_foreknowledge_bias(market, model: str = "default") -> dict | None:
    """Check if a market's resolution date falls before the model's training cutoff.

    LLMs may "know" resolved outcomes from training data, producing
    artificially confident predictions. This function detects potential
    contamination and returns a discount factor.

    Args:
        market: MarketRow with end_date field
        model: Model identifier for cutoff lookup

    Returns:
        dict with is_contaminated, warning, confidence_discount, end_date
        or None if no end_date available.
    """
    end_date = getattr(market, "end_date", None)
    if not end_date:
        return None

    # Handle naive datetimes
    if end_date.tzinfo is None:
        end_date = end_date.replace(tzinfo=timezone.utc)

    # Get knowledge cutoff for this model
    cutoff = MODEL_KNOWLEDGE_CUTOFFS.get(model, MODEL_KNOWLEDGE_CUTOFFS["default"])

    now = datetime.now(timezone.utc)

    # Case 1: Market already resolved before model training cutoff
    if end_date < cutoff:
        return {
            "is_contaminated": True,
            "warning": (
                f"Market end date ({end_date.strftime('%Y-%m-%d')}) is BEFORE "
                f"model training cutoff ({cutoff.strftime('%Y-%m-%d')}). "
                f"The model may have seen the outcome during training. "
                f"Confidence should be heavily discounted."
            ),
            "confidence_discount": 0.5,  # Pull 50% toward 50%
            "end_date": end_date.isoformat(),
        }

    # Case 2: Market end date is close to training cutoff (within 30 days)
    # The model might have partial information
    days_after_cutoff = (end_date - cutoff).days
    if days_after_cutoff < 30 and end_date < now:
        return {
            "is_contaminated": True,
            "warning": (
                f"Market end date ({end_date.strftime('%Y-%m-%d')}) is close to "
                f"model training cutoff ({cutoff.strftime('%Y-%m-%d')}). "
                f"The model may have partial knowledge of the outcome."
            ),
            "confidence_discount": 0.25,  # Pull 25% toward 50%
            "end_date": end_date.isoformat(),
        }

    # Case 3: No contamination detected
    return {
        "is_contaminated": False,
        "warning": "",
        "confidence_discount": 0.0,
        "end_date": end_date.isoformat(),
    }
