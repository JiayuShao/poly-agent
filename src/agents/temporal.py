"""Temporal reasoning — time-aware context for forecasting.

Provides time-to-resolution analysis to help forecasters adjust probabilities
based on how much time remains before a market closes.
"""

from __future__ import annotations

from datetime import datetime, timezone

import structlog

logger = structlog.get_logger()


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
            f"Very long horizon — heavy uncertainty. "
            f"Anchor primarily to historical base rates. "
            f"Current news and market prices are less predictive."
        )

    closing_str = end_date.strftime("%Y-%m-%d %H:%M UTC")
    return (
        f"TEMPORAL CONTEXT [regime={regime}]: Market closes {closing_str}. "
        f"{description}"
    )
