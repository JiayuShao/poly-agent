"""Automated benchmarking -- ForecastBench-style performance tracking.

Measures system performance over time:
- Brier score (primary metric)
- Log loss (secondary metric, penalizes extreme misses more)
- Expected Calibration Error (ECE)
- Comparison against market baseline (using market price as predictor)
- Per-category breakdown
- Edge analysis (do we beat the market?)

Run periodically to track improvement trends.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone

import structlog

logger = structlog.get_logger()

# ECE bucket boundaries (10 bins)
ECE_BINS = 10


def log_loss_single(predicted: float, outcome: int) -> float:
    """Compute log loss for a single prediction. Clips to avoid log(0)."""
    p = max(0.001, min(0.999, predicted))
    if outcome == 1:
        return -math.log(p)
    return -math.log(1 - p)


def expected_calibration_error(
    predictions: list[tuple[float, int]],
    n_bins: int = ECE_BINS,
) -> float:
    """Compute Expected Calibration Error (ECE).

    Bins predictions by predicted probability and computes weighted
    average of |avg_predicted - avg_outcome| per bin.
    """
    if not predictions:
        return 0.0

    bins: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for pred, outcome in predictions:
        bin_idx = min(int(pred * n_bins), n_bins - 1)
        bins[bin_idx].append((pred, outcome))

    n = len(predictions)
    ece = 0.0
    for bin_preds in bins.values():
        if not bin_preds:
            continue
        avg_pred = sum(p for p, _ in bin_preds) / len(bin_preds)
        avg_outcome = sum(o for _, o in bin_preds) / len(bin_preds)
        ece += (len(bin_preds) / n) * abs(avg_pred - avg_outcome)

    return ece


async def run_benchmark() -> dict | None:
    """Run a full benchmark analysis on all scored predictions.

    Returns a comprehensive report dict and stores it as a BenchmarkRunRow.
    """
    try:
        from sqlalchemy import select

        from src.storage.database import async_session
        from src.storage.orm_models import (
            BenchmarkRunRow,
            MarketRow,
            PredictionRow,
            PredictionScoreRow,
        )

        async with async_session() as session:
            # Get all scored predictions with their market data
            stmt = (
                select(PredictionRow, PredictionScoreRow, MarketRow)
                .join(PredictionScoreRow, PredictionRow.id == PredictionScoreRow.prediction_id)
                .join(MarketRow, PredictionRow.market_id == MarketRow.condition_id)
            )
            result = await session.execute(stmt)
            rows = result.all()

            if not rows:
                logger.info("benchmark_no_scored_predictions")
                return None

            # Collect metrics
            brier_scores = []
            log_losses = []
            market_briers = []
            predictions_data = []  # (predicted, outcome) for ECE
            category_stats: dict[str, dict] = defaultdict(
                lambda: {"brier": [], "log_loss": [], "market_brier": [], "count": 0}
            )

            for pred, score, market in rows:
                outcome = score.outcome
                predicted = pred.predicted_prob
                market_price = pred.market_price_at_prediction

                brier = score.brier_score
                ll = log_loss_single(predicted, outcome)
                market_brier = (market_price - outcome) ** 2

                brier_scores.append(brier)
                log_losses.append(ll)
                market_briers.append(market_brier)
                predictions_data.append((predicted, outcome))

                cat = market.category or "uncategorized"
                category_stats[cat]["brier"].append(brier)
                category_stats[cat]["log_loss"].append(ll)
                category_stats[cat]["market_brier"].append(market_brier)
                category_stats[cat]["count"] += 1

            n = len(brier_scores)
            avg_brier = sum(brier_scores) / n
            sorted_briers = sorted(brier_scores)
            median_brier = sorted_briers[n // 2]
            avg_log_loss = sum(log_losses) / n
            avg_market_brier = sum(market_briers) / n
            ece = expected_calibration_error(predictions_data)
            edge = avg_market_brier - avg_brier  # Positive = we beat market

            # Category breakdown
            category_breakdown = {}
            for cat, stats in category_stats.items():
                cat_n = stats["count"]
                cat_brier = sum(stats["brier"]) / cat_n
                cat_market = sum(stats["market_brier"]) / cat_n
                category_breakdown[cat] = {
                    "count": cat_n,
                    "avg_brier": round(cat_brier, 4),
                    "avg_market_brier": round(cat_market, 4),
                    "edge": round(cat_market - cat_brier, 4),
                    "avg_log_loss": round(sum(stats["log_loss"]) / cat_n, 4),
                }

            # Generate human-readable report
            report_lines = [
                f"=== Benchmark Report ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}) ===",
                f"",
                f"Total scored predictions: {n}",
                f"",
                f"--- Overall Metrics ---",
                f"Avg Brier Score:    {avg_brier:.4f} (lower is better, 0=perfect)",
                f"Median Brier Score: {median_brier:.4f}",
                f"Avg Log Loss:       {avg_log_loss:.4f}",
                f"Calibration (ECE):  {ece:.4f} (lower is better)",
                f"",
                f"--- vs Market Baseline ---",
                f"Market Brier:       {avg_market_brier:.4f}",
                f"Our Edge:           {edge:+.4f} {'(BEATING market)' if edge > 0 else '(TRAILING market)'}",
                f"",
                f"--- Category Breakdown ---",
            ]

            for cat, stats in sorted(category_breakdown.items(), key=lambda x: x[1]["count"], reverse=True):
                edge_str = f"{stats['edge']:+.4f}"
                report_lines.append(
                    f"  {cat}: n={stats['count']}, brier={stats['avg_brier']:.4f}, "
                    f"market={stats['avg_market_brier']:.4f}, edge={edge_str}"
                )

            # Performance tiers
            report_lines.extend([
                f"",
                f"--- Performance Tiers ---",
            ])
            excellent = sum(1 for b in brier_scores if b < 0.05)
            good = sum(1 for b in brier_scores if 0.05 <= b < 0.15)
            fair = sum(1 for b in brier_scores if 0.15 <= b < 0.30)
            poor = sum(1 for b in brier_scores if b >= 0.30)
            report_lines.extend([
                f"  Excellent (<0.05): {excellent} ({excellent/n:.0%})",
                f"  Good (0.05-0.15):  {good} ({good/n:.0%})",
                f"  Fair (0.15-0.30):  {fair} ({fair/n:.0%})",
                f"  Poor (>0.30):      {poor} ({poor/n:.0%})",
            ])

            report = "\n".join(report_lines)

            # Count total predictions (including unscored)
            total_stmt = select(PredictionRow)
            total_result = await session.execute(total_stmt)
            total_predictions = len(total_result.scalars().all())

            # Store benchmark run
            benchmark_row = BenchmarkRunRow(
                total_predictions=total_predictions,
                scored_predictions=n,
                avg_brier_score=round(avg_brier, 6),
                median_brier_score=round(median_brier, 6),
                calibration_error=round(ece, 6),
                avg_log_loss=round(avg_log_loss, 6),
                market_baseline_brier=round(avg_market_brier, 6),
                edge_over_market=round(edge, 6),
                category_breakdown=json.dumps(category_breakdown),
                report=report,
            )
            session.add(benchmark_row)
            await session.commit()

            logger.info(
                "benchmark_complete",
                scored=n,
                brier=f"{avg_brier:.4f}",
                edge=f"{edge:+.4f}",
                ece=f"{ece:.4f}",
            )

            return {
                "total_predictions": total_predictions,
                "scored_predictions": n,
                "avg_brier_score": round(avg_brier, 4),
                "median_brier_score": round(median_brier, 4),
                "avg_log_loss": round(avg_log_loss, 4),
                "calibration_error": round(ece, 4),
                "market_baseline_brier": round(avg_market_brier, 4),
                "edge_over_market": round(edge, 4),
                "category_breakdown": category_breakdown,
                "report": report,
            }

    except Exception as e:
        logger.warning("benchmark_failed", error=str(e))
        return None


async def get_benchmark_history(limit: int = 10) -> list[dict]:
    """Get recent benchmark runs for trend analysis."""
    try:
        from sqlalchemy import select

        from src.storage.database import async_session
        from src.storage.orm_models import BenchmarkRunRow

        async with async_session() as session:
            stmt = (
                select(BenchmarkRunRow)
                .order_by(BenchmarkRunRow.run_date.desc())
                .limit(limit)
            )
            result = await session.execute(stmt)
            runs = result.scalars().all()

            return [
                {
                    "date": run.run_date.isoformat() if run.run_date else "",
                    "scored": run.scored_predictions,
                    "brier": run.avg_brier_score,
                    "ece": run.calibration_error,
                    "edge": run.edge_over_market,
                }
                for run in runs
            ]

    except Exception:
        return []
