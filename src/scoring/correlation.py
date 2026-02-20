"""Multi-market correlation tracking.

Tracks price correlation between related markets to enable
cross-market reasoning during forecasting. For example:
- "Trump wins nomination" ↔ "Trump wins election"
- "Fed raises rates" ↔ "S&P drops 10%"
- "Bitcoin > 100k" ↔ "Ethereum > 5k"

Correlations are computed from historical price snapshots and stored
for efficient retrieval during prediction.
"""

from __future__ import annotations

import json
import math

import structlog

logger = structlog.get_logger()

# Minimum overlapping snapshots required to compute correlation
MIN_SAMPLES = 5

# Minimum absolute correlation to consider markets as related
CORRELATION_THRESHOLD = 0.3


def pearson_correlation(xs: list[float], ys: list[float]) -> float | None:
    """Compute Pearson correlation coefficient between two series.

    Returns None if fewer than MIN_SAMPLES points or zero variance.
    """
    n = min(len(xs), len(ys))
    if n < MIN_SAMPLES:
        return None

    xs, ys = xs[:n], ys[:n]

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n

    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)

    if var_x == 0 or var_y == 0:
        return None

    return cov / (math.sqrt(var_x) * math.sqrt(var_y))


async def compute_market_correlations(
    market_id: str,
    max_related: int = 10,
) -> list[dict]:
    """Compute and store correlations between a market and all others.

    Uses overlapping price snapshot timestamps to compute Pearson
    correlation of YES prices.

    Returns list of correlated markets sorted by |correlation|.
    """
    try:
        from sqlalchemy import select

        from src.storage.database import async_session
        from src.storage.orm_models import (
            MarketCorrelationRow,
            MarketRow,
            PriceSnapshotRow,
        )

        async with async_session() as session:
            # Get price history for target market
            stmt = (
                select(PriceSnapshotRow)
                .where(PriceSnapshotRow.market_id == market_id)
                .order_by(PriceSnapshotRow.timestamp.asc())
            )
            result = await session.execute(stmt)
            target_snaps = result.scalars().all()

            if len(target_snaps) < MIN_SAMPLES:
                return []

            # Build timestamp -> price mapping for target
            target_prices = {
                snap.timestamp.isoformat(): snap.yes_price
                for snap in target_snaps
            }

            # Get all other active markets in the same category or with shared tags
            target_market_stmt = select(MarketRow).where(
                MarketRow.condition_id == market_id
            )
            target_result = await session.execute(target_market_stmt)
            target_market = target_result.scalar_one_or_none()

            if not target_market:
                return []

            # Find candidate markets (same category or similar tags)
            conditions = [
                MarketRow.condition_id != market_id,
                MarketRow.active == True,
            ]
            if target_market.category:
                conditions.append(MarketRow.category == target_market.category)

            candidate_stmt = (
                select(MarketRow)
                .where(*conditions)
                .limit(50)
            )
            cand_result = await session.execute(candidate_stmt)
            candidates = cand_result.scalars().all()

            if not candidates:
                return []

            correlations = []
            for cand in candidates:
                # Get price history for candidate
                cand_snap_stmt = (
                    select(PriceSnapshotRow)
                    .where(PriceSnapshotRow.market_id == cand.condition_id)
                    .order_by(PriceSnapshotRow.timestamp.asc())
                )
                cand_snap_result = await session.execute(cand_snap_stmt)
                cand_snaps = cand_snap_result.scalars().all()

                cand_prices = {
                    snap.timestamp.isoformat(): snap.yes_price
                    for snap in cand_snaps
                }

                # Find overlapping timestamps
                overlap_times = set(target_prices.keys()) & set(cand_prices.keys())
                if len(overlap_times) < MIN_SAMPLES:
                    continue

                sorted_times = sorted(overlap_times)
                xs = [target_prices[t] for t in sorted_times]
                ys = [cand_prices[t] for t in sorted_times]

                corr = pearson_correlation(xs, ys)
                if corr is None or abs(corr) < CORRELATION_THRESHOLD:
                    continue

                correlations.append({
                    "market_id": cand.condition_id,
                    "question": cand.question,
                    "correlation": round(corr, 3),
                    "sample_size": len(sorted_times),
                    "current_price": cand.yes_price,
                    "category": cand.category,
                })

                # Upsert correlation record
                existing = await session.execute(
                    select(MarketCorrelationRow).where(
                        MarketCorrelationRow.market_a_id == market_id,
                        MarketCorrelationRow.market_b_id == cand.condition_id,
                    )
                )
                row = existing.scalar_one_or_none()
                if row:
                    row.correlation = corr
                    row.sample_size = len(sorted_times)
                else:
                    session.add(MarketCorrelationRow(
                        market_a_id=market_id,
                        market_b_id=cand.condition_id,
                        correlation=corr,
                        sample_size=len(sorted_times),
                    ))

            await session.commit()

            # Sort by absolute correlation
            correlations.sort(key=lambda x: abs(x["correlation"]), reverse=True)
            return correlations[:max_related]

    except Exception as e:
        logger.warning("correlation_computation_failed", market_id=market_id, error=str(e))
        return []


async def get_cached_correlations(market_id: str, limit: int = 5) -> list[dict]:
    """Get previously computed correlations from the database.

    Faster than recomputing -- use this during prediction time.
    """
    try:
        from sqlalchemy import select

        from src.storage.database import async_session
        from src.storage.orm_models import MarketCorrelationRow, MarketRow

        async with async_session() as session:
            stmt = (
                select(MarketCorrelationRow)
                .where(MarketCorrelationRow.market_a_id == market_id)
                .order_by(MarketCorrelationRow.correlation.desc())
                .limit(limit * 2)  # Fetch extra to filter
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()

            if not rows:
                return []

            # Enrich with market data
            correlated = []
            for row in rows:
                if abs(row.correlation) < CORRELATION_THRESHOLD:
                    continue

                mkt_stmt = select(MarketRow).where(
                    MarketRow.condition_id == row.market_b_id
                )
                mkt_result = await session.execute(mkt_stmt)
                market = mkt_result.scalar_one_or_none()

                if market:
                    correlated.append({
                        "market_id": market.condition_id,
                        "question": market.question,
                        "correlation": round(row.correlation, 3),
                        "current_price": market.yes_price,
                        "category": market.category,
                    })

            correlated.sort(key=lambda x: abs(x["correlation"]), reverse=True)
            return correlated[:limit]

    except Exception:
        return []


def format_correlation_context(correlations: list[dict]) -> str:
    """Format correlation data as context for forecaster injection."""
    if not correlations:
        return ""

    parts = ["CORRELATED MARKETS (price movements are historically linked):"]
    for c in correlations:
        direction = "positive" if c["correlation"] > 0 else "negative"
        strength = "strong" if abs(c["correlation"]) > 0.7 else "moderate"
        parts.append(
            f"- [{strength} {direction} r={c['correlation']:+.2f}] "
            f"\"{c['question']}\" (currently {c['current_price']:.0%})"
        )
    return "\n".join(parts)
