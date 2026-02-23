"""PTB Application setup, handler registration, lifecycle."""

from __future__ import annotations

import structlog
from telegram import BotCommand
from telegram.ext import Application, CallbackQueryHandler

from config.settings import settings

logger = structlog.get_logger()


def create_bot() -> Application:
    """Build the PTB Application with all handlers and scheduled jobs."""
    if not settings.telegram_bot_token:
        raise ValueError("TELEGRAM_BOT_TOKEN not set in environment")

    builder = Application.builder().token(settings.telegram_bot_token)
    app = builder.build()

    _register_handlers(app)
    _register_jobs(app)
    app.post_init = _set_bot_commands

    # Global error handler — logs all unhandled exceptions in handlers
    app.add_error_handler(_error_handler)

    logger.info("bot_created", handlers=len(app.handlers.get(0, [])))
    return app


def _register_handlers(app: Application) -> None:
    """Register all command and callback handlers."""
    from src.telegram_bot.handlers import start, predictions, research, alerts, accuracy, browse, admin, topics

    handler_modules = [start, predictions, research, alerts, accuracy, browse, admin, topics]

    for module in handler_modules:
        for handler in module.get_handlers():
            app.add_handler(handler)

    # Catch-all noop callback to prevent "query not answered" warnings
    app.add_handler(CallbackQueryHandler(_noop_callback, pattern="^noop$"))

    logger.info("handlers_registered", count=sum(len(m.get_handlers()) for m in handler_modules))


def _register_jobs(app: Application) -> None:
    """Register scheduled jobs using PTB's JobQueue (APScheduler)."""
    from src.scheduler.jobs import (
        job_sync_markets,
        job_snapshot_prices,
        job_check_alerts,
        job_ingest_news,
        job_generate_predictions,
        job_prepare_digest_predictions,
        job_daily_digest,
        job_weekly_report,
        job_resolve_predictions,
        job_health_check,
        job_prune_vector_db,
    )

    jq = app.job_queue
    if jq is None:
        logger.warning("job_queue_unavailable")
        return

    jq.run_repeating(job_sync_markets, interval=settings.market_sync_interval, first=10)
    jq.run_repeating(job_snapshot_prices, interval=settings.price_snapshot_interval, first=30)
    jq.run_repeating(job_check_alerts, interval=settings.alert_check_interval, first=60)
    jq.run_repeating(job_ingest_news, interval=settings.news_ingest_interval, first=120)

    # Independent repeating prediction job (off by default; digest prep replaces it)
    if settings.prediction_job_enabled:
        jq.run_repeating(
            job_generate_predictions, interval=settings.prediction_interval, first=300
        )

    jq.run_repeating(job_resolve_predictions, interval=settings.resolve_interval, first=600)
    jq.run_repeating(job_health_check, interval=settings.health_check_interval, first=30)

    from datetime import time as dt_time

    # Digest prediction prep: runs N minutes before digest time
    digest_hour = settings.digest_time_hour
    digest_minute = settings.digest_time_minute
    lead = settings.digest_prediction_lead_minutes
    # Compute prep time by subtracting lead minutes
    total_minutes = digest_hour * 60 + digest_minute - lead
    if total_minutes < 0:
        total_minutes += 24 * 60
    prep_hour, prep_minute = divmod(total_minutes, 60)
    jq.run_daily(
        job_prepare_digest_predictions,
        time=dt_time(hour=prep_hour, minute=prep_minute),
    )

    # Daily digest
    jq.run_daily(
        job_daily_digest,
        time=dt_time(hour=digest_hour, minute=digest_minute),
    )
    # Weekly report on Mondays at digest time
    jq.run_daily(
        job_weekly_report,
        time=dt_time(hour=digest_hour, minute=digest_minute),
        days=(0,),
    )
    # Prune vector DB at 3:00 AM UTC daily
    jq.run_daily(job_prune_vector_db, time=dt_time(hour=3, minute=0))

    logger.info("jobs_registered")


async def _set_bot_commands(app: Application) -> None:
    """Set the Telegram command menu.

    Only lists commands that work WITHOUT arguments so mobile users
    don't accidentally send bare commands. Commands needing args
    (e.g. /market, /predict, /research, /events) are omitted from the
    menu but still work when typed manually with arguments.
    """
    commands = [
        BotCommand("start", "Welcome & main menu"),
        BotCommand("trending", "Top markets by volume"),
        BotCommand("topics", "Browse markets by topic"),
        BotCommand("categories", "Browse by category"),
        BotCommand("watchlist", "Your watched markets"),
        BotCommand("myalerts", "Your active alerts"),
        BotCommand("accuracy", "Prediction track record"),
        BotCommand("health", "Bot status & diagnostics"),
        BotCommand("settings", "Notification preferences"),
        BotCommand("help", "Command reference"),
    ]
    try:
        await app.bot.set_my_commands(commands)
        logger.info("bot_commands_set", count=len(commands))
    except Exception:
        logger.warning("bot_commands_set_failed")


async def _error_handler(update, context) -> None:
    """Log errors from handlers so they don't silently disappear."""
    logger.exception(
        "handler_error",
        error=str(context.error),
        update_id=update.update_id if update else None,
    )
    # Try to notify the user
    if update and update.effective_chat:
        try:
            await context.bot.send_message(
                chat_id=update.effective_chat.id,
                text="⚠️ Something went wrong. Please try again.",
            )
        except Exception:
            pass


async def _noop_callback(update, context) -> None:
    """Handle noop callbacks (pagination counter, etc.)."""
    if update.callback_query:
        await update.callback_query.answer()
