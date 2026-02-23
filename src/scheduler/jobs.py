"""All scheduled job functions using PTB JobQueue.

Job callbacks receive context with access to context.bot for sending messages.
Each job tracks consecutive failures and alerts admins after repeated failures.
"""

from __future__ import annotations

import asyncio

import structlog
from telegram.ext import ContextTypes

from config.settings import settings

logger = structlog.get_logger()

# Track consecutive failures per job for alerting
_job_failure_counts: dict[str, int] = {}
_job_locks: dict[str, asyncio.Lock] = {}

# Alert after this many consecutive failures
_FAILURE_ALERT_THRESHOLD = 3


def _get_job_lock(job_name: str) -> asyncio.Lock:
    """Get or create an asyncio.Lock for a job to prevent overlap."""
    if job_name not in _job_locks:
        _job_locks[job_name] = asyncio.Lock()
    return _job_locks[job_name]


async def _track_job_failure(job_name: str, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Track consecutive job failures and alert admins after threshold."""
    _job_failure_counts[job_name] = _job_failure_counts.get(job_name, 0) + 1
    count = _job_failure_counts[job_name]

    if count >= _FAILURE_ALERT_THRESHOLD and count % _FAILURE_ALERT_THRESHOLD == 0:
        logger.error(
            "job_repeated_failures",
            job=job_name,
            consecutive_failures=count,
        )
        # Try to alert via Telegram channel
        try:
            await context.bot.send_message(
                chat_id=settings.telegram_channel_id,
                text=f"⚠️ <b>Job Alert:</b> <code>{job_name}</code> has failed "
                     f"{count} consecutive times. Check logs.",
                parse_mode="HTML",
            )
        except Exception:
            pass


def _track_job_success(job_name: str) -> None:
    """Reset failure counter on success."""
    _job_failure_counts[job_name] = 0


async def job_sync_markets(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Sync markets from Gamma API."""
    lock = _get_job_lock("sync_markets")
    if lock.locked():
        logger.debug("job_sync_markets_skipped_already_running")
        return
    async with lock:
        try:
            from src.polymarket.gamma_client import GammaClient
            from src.storage.database import async_session
            from src.storage.repositories import MarketRepo

            gamma = GammaClient(settings.gamma_api_url)
            markets = await gamma.get_all_active_markets(batch_size=100)
            await gamma.close()

            async with async_session() as session:
                repo = MarketRepo(session)
                for market in markets:
                    await repo.upsert(market)
                await session.commit()

            logger.info("job_sync_markets", count=len(markets))
            _track_job_success("sync_markets")
        except Exception:
            logger.exception("job_sync_markets_failed")
            await _track_job_failure("sync_markets", context)


async def job_snapshot_prices(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Take price snapshots for tracked markets."""
    try:
        from src.storage.database import async_session
        from src.storage.orm_models import PriceSnapshotRow
        from src.storage.repositories import MarketRepo

        async with async_session() as session:
            repo = MarketRepo(session)
            markets = await repo.get_trending(limit=50)

            for market in markets:
                snapshot = PriceSnapshotRow(
                    market_id=market.condition_id,
                    yes_price=market.yes_price,
                    no_price=market.no_price,
                    volume_24h=market.volume_24h,
                    liquidity=market.liquidity,
                )
                session.add(snapshot)

            await session.commit()
        logger.debug("job_snapshot_prices", count=len(markets))
    except Exception:
        logger.exception("job_snapshot_prices_failed")


async def job_check_alerts(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Check all active alerts against current prices."""
    try:
        from datetime import datetime, timedelta

        from src.storage.database import async_session
        from src.storage.repositories import AlertRepo, MarketRepo
        from src.telegram_bot.formatters import format_alert_notification
        from src.telegram_bot.keyboards import alert_notification_keyboard

        async with async_session() as session:
            alert_repo = AlertRepo(session)
            mkt_repo = MarketRepo(session)
            alerts = await alert_repo.get_active()

            for alert in alerts:
                # Check cooldown
                if alert.last_triggered:
                    cooldown_end = alert.last_triggered + timedelta(seconds=alert.cooldown_seconds)
                    if datetime.utcnow() < cooldown_end:
                        continue

                market = await mkt_repo.get(alert.market_id)
                if not market:
                    continue

                current_price = market.yes_price
                old_price = alert.last_price
                change_pct = abs(current_price - old_price) * 100

                if change_pct < alert.threshold_pct:
                    continue

                # Check direction
                if alert.direction == "up" and current_price <= old_price:
                    continue
                if alert.direction == "down" and current_price >= old_price:
                    continue

                # Send alert notification
                text = format_alert_notification(
                    market, old_price, current_price, alert.threshold_pct
                )
                keyboard = alert_notification_keyboard(market.condition_id, alert.id)

                try:
                    await context.bot.send_message(
                        chat_id=alert.chat_id,
                        text=text,
                        parse_mode="HTML",
                        reply_markup=keyboard,
                    )
                except Exception:
                    logger.warning("alert_send_failed", chat_id=alert.chat_id)

                # Update alert
                await alert_repo.update_triggered(alert.id, current_price)

            await session.commit()
    except Exception:
        logger.exception("job_check_alerts_failed")


async def job_ingest_news(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Ingest news from RSS + NewsAPI."""
    lock = _get_job_lock("ingest_news")
    if lock.locked():
        logger.debug("job_ingest_news_skipped_already_running")
        return
    async with lock:
        try:
            from src.rag.ingestion import run_ingestion_pipeline
        except ImportError:
            logger.warning("job_ingest_news_skipped_chromadb_unavailable")
            return

        try:
            chunks = await run_ingestion_pipeline()
            logger.info("job_ingest_news", chunks=chunks)
            _track_job_success("ingest_news")
        except Exception:
            logger.exception("job_ingest_news_failed")
            await _track_job_failure("ingest_news", context)


async def job_generate_predictions(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Generate predictions for top markets."""
    lock = _get_job_lock("generate_predictions")
    if lock.locked():
        logger.debug("job_generate_predictions_skipped_already_running")
        return
    async with lock:
        try:
            from src.agents.consensus import run_consensus_prediction
            from src.agents.llm_client import llm
            from src.storage.database import async_session
            from src.storage.repositories import MarketRepo

            # Check budget first
            within_budget, _ = await llm.check_budget()
            if not within_budget:
                logger.warning("prediction_skipped_budget")
                return

            async with async_session() as session:
                repo = MarketRepo(session)
                markets = await repo.get_trending(limit=10)

            for market in markets:
                try:
                    prediction = await run_consensus_prediction(market.condition_id)
                    if prediction:
                        logger.info(
                            "prediction_generated",
                            market_id=market.condition_id,
                            prob=prediction.predicted_prob,
                        )
                except Exception:
                    logger.warning("prediction_failed", market_id=market.condition_id)

                # Re-check budget between predictions
                within_budget, _ = await llm.check_budget()
                if not within_budget:
                    break

            _track_job_success("generate_predictions")
        except Exception:
            logger.exception("job_generate_predictions_failed")
            await _track_job_failure("generate_predictions", context)


async def job_prepare_digest_predictions(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Generate fresh predictions for top markets ahead of the daily digest."""
    lock = _get_job_lock("prepare_digest_predictions")
    if lock.locked():
        logger.debug("job_prepare_digest_skipped_already_running")
        return
    async with lock:
        try:
            from src.agents.consensus import run_consensus_prediction
            from src.agents.llm_client import llm
            from src.storage.database import async_session
            from src.storage.repositories import MarketRepo

            within_budget, _ = await llm.check_budget()
            if not within_budget:
                logger.warning("digest_prediction_skipped_budget")
                return

            async with async_session() as session:
                repo = MarketRepo(session)
                markets = await repo.get_trending(limit=settings.digest_prediction_count)

            generated = 0
            for market in markets:
                try:
                    prediction = await run_consensus_prediction(market.condition_id)
                    if prediction:
                        generated += 1
                        logger.info(
                            "digest_prediction_generated",
                            n=f"{generated}/{len(markets)}",
                            market_id=market.condition_id,
                            edge=f"{prediction.edge:+.2f}",
                        )
                except Exception:
                    logger.warning(
                        "digest_prediction_failed",
                        market_id=market.condition_id,
                    )

                within_budget, _ = await llm.check_budget()
                if not within_budget:
                    logger.warning("digest_prediction_stopped_budget", generated=generated)
                    break

            logger.info("digest_predictions_complete", generated=generated, total=len(markets))
            _track_job_success("prepare_digest_predictions")
        except Exception:
            logger.exception("job_prepare_digest_predictions_failed")
            await _track_job_failure("prepare_digest_predictions", context)


async def job_daily_digest(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Generate and post daily digest to channel with alpha signals."""
    try:
        from src.storage.database import async_session
        from src.storage.repositories import MarketRepo, PredictionRepo
        from src.telegram_bot.channel import ChannelPoster
        from src.telegram_bot.formatters import format_daily_digest_v2

        async with async_session() as session:
            mkt_repo = MarketRepo(session)
            pred_repo = PredictionRepo(session)

            trending = await mkt_repo.get_trending(limit=settings.digest_prediction_count)
            active_count = await mkt_repo.count_active()

            # Fresh predictions for trending markets (last 4 hours)
            predictions: list = []
            for m in trending:
                preds = await pred_repo.get_for_market(m.condition_id, limit=1)
                if preds:
                    predictions.append((preds[0], m))

            # Alpha signals: high-edge predictions
            alpha_rows = await pred_repo.get_high_edge_predictions(
                min_edge=settings.digest_edge_threshold, hours=4, limit=5,
            )
            alpha_signals: list = []
            for pred in alpha_rows:
                mkt = await mkt_repo.get(pred.market_id)
                if mkt:
                    alpha_signals.append((pred, mkt))

            # Real top movers from price snapshots
            try:
                top_movers = await mkt_repo.get_top_movers(limit=5, hours=24)
            except Exception:
                logger.warning("top_movers_query_failed")
                top_movers = []

            # Real average Brier score
            avg_brier = await pred_repo.get_avg_brier(days=30)

            stats = {
                "total_markets": active_count,
                "predictions_today": len(predictions),
                "avg_brier": avg_brier,
            }

        messages = format_daily_digest_v2(top_movers, predictions, alpha_signals, stats)

        poster = ChannelPoster(context.bot)
        for msg in messages:
            await poster.post_message(msg)

        logger.info("daily_digest_posted", messages=len(messages))
    except Exception:
        logger.exception("job_daily_digest_failed")


async def job_weekly_report(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Generate and post weekly report to channel."""
    try:
        from src.agents.llm_client import llm
        from src.agents.prompts.system_prompts import REPORT_WRITER
        from src.storage.database import async_session
        from src.storage.repositories import MarketRepo, PredictionRepo
        from src.telegram_bot.channel import ChannelPoster

        async with async_session() as session:
            mkt_repo = MarketRepo(session)
            pred_repo = PredictionRepo(session)

            trending = await mkt_repo.get_trending(limit=20)
            scores = await pred_repo.get_scores(days=7)

        # Generate report with Sonnet
        context_text = f"Markets: {len(trending)} active\n"
        context_text += f"Predictions scored this week: {len(scores)}\n"
        if scores:
            avg_brier = sum(s.brier_score for s in scores) / len(scores)
            context_text += f"Average Brier score: {avg_brier:.4f}\n"

        report = await llm.sonnet(
            f"Write a weekly prediction market report based on:\n{context_text}\n\n"
            "Include sections: Market Overview, Top Movers, Prediction Performance, Outlook.\n"
            "Format in HTML for Telegram.",
            system=REPORT_WRITER,
            max_tokens=2000,
        )

        poster = ChannelPoster(context.bot)
        await poster.post_weekly_report(report)

        logger.info("weekly_report_posted")
    except Exception:
        logger.exception("job_weekly_report_failed")


async def job_resolve_predictions(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Check for resolved markets and score predictions."""
    lock = _get_job_lock("resolve_predictions")
    if lock.locked():
        logger.debug("job_resolve_predictions_skipped_already_running")
        return
    async with lock:
        try:
            from src.scoring.tracker import resolve_and_score

            scored = await resolve_and_score()
            if scored:
                logger.info("predictions_resolved", count=scored)
            _track_job_success("resolve_predictions")
        except Exception:
            logger.exception("job_resolve_predictions_failed")
            await _track_job_failure("resolve_predictions", context)


async def job_health_check(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Periodic health check — log status."""
    try:
        from src.storage.database import async_session
        from src.storage.repositories import CostTrackingRepo, MarketRepo

        async with async_session() as session:
            mkt_repo = MarketRepo(session)
            cost_repo = CostTrackingRepo(session)
            count = await mkt_repo.count_active()
            daily_cost = await cost_repo.get_daily_total()

        logger.info("health_check", markets=count, daily_cost=f"${daily_cost:.2f}")
    except Exception:
        logger.exception("health_check_failed")


async def job_prune_vector_db(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Prune old articles from ChromaDB."""
    try:
        from src.rag.ingestion import prune_old_articles

        removed = await prune_old_articles(days=7)
        logger.info("vector_db_pruned", removed=removed)
    except Exception:
        logger.exception("job_prune_vector_db_failed")
