"""All scheduled job functions using PTB JobQueue.

Job callbacks receive context with access to context.bot for sending messages.
"""

from __future__ import annotations

import structlog
from telegram.ext import ContextTypes

from config.settings import settings

logger = structlog.get_logger()


async def job_sync_markets(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Sync markets from Gamma API."""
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
    except Exception:
        logger.exception("job_sync_markets_failed")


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
    try:
        from src.rag.ingestion import run_ingestion_pipeline

        chunks = await run_ingestion_pipeline()
        logger.info("job_ingest_news", chunks=chunks)
    except Exception:
        logger.exception("job_ingest_news_failed")


async def job_generate_predictions(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Generate predictions for top markets."""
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

    except Exception:
        logger.exception("job_generate_predictions_failed")


async def job_daily_digest(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Generate and post daily digest to channel."""
    try:
        from src.storage.database import async_session
        from src.storage.repositories import MarketRepo, PredictionRepo
        from src.telegram_bot.channel import ChannelPoster
        from src.telegram_bot.formatters import format_daily_digest

        async with async_session() as session:
            mkt_repo = MarketRepo(session)
            pred_repo = PredictionRepo(session)

            trending = await mkt_repo.get_trending(limit=10)
            active_count = await mkt_repo.count_active()

            # Get recent predictions with high confidence
            # Build top movers (simplified - would need price comparison in production)
            top_movers = [(m, 0.0) for m in trending[:5]]

            predictions = []
            for m in trending[:5]:
                preds = await pred_repo.get_for_market(m.condition_id, limit=1)
                if preds:
                    predictions.append((preds[0], m))

            stats = {
                "total_markets": active_count,
                "predictions_today": len(predictions),
                "avg_brier": "N/A",
            }

        text = format_daily_digest(top_movers, predictions, stats)

        poster = ChannelPoster(context.bot)
        await poster.post_daily_digest(text)

        logger.info("daily_digest_posted")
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
    try:
        from src.scoring.tracker import resolve_and_score

        scored = await resolve_and_score()
        if scored:
            logger.info("predictions_resolved", count=scored)
    except Exception:
        logger.exception("job_resolve_predictions_failed")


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
