"""Entry point: wire all components and start the Telegram bot."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import structlog

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings
from src.polymarket.gamma_client import GammaClient
from src.polymarket.clob_client import ClobClient
from src.storage.database import init_db, async_session
from src.storage.repositories import MarketRepo

import logging

_log_level = getattr(logging, settings.log_level.upper(), logging.INFO)
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(_log_level),
)

logger = structlog.get_logger()


async def sync_markets() -> int:
    """Fetch markets from Gamma API and store in database."""
    gamma = GammaClient(settings.gamma_api_url)
    try:
        markets = await gamma.get_all_active_markets(batch_size=100)
        logger.info("fetched_markets", count=len(markets))

        async with async_session() as session:
            repo = MarketRepo(session)
            for market in markets:
                await repo.upsert(market)
            await session.commit()

        logger.info("markets_synced", count=len(markets))
        return len(markets)
    finally:
        await gamma.close()


async def run_bot() -> None:
    """Start the Telegram bot with all handlers and scheduled jobs."""
    from telegram.error import InvalidToken

    from src.telegram_bot.bot import create_bot

    logger.info("starting_bot")
    app = create_bot()

    # Initialize and start the bot
    try:
        await app.initialize()
    except InvalidToken:
        logger.error(
            "invalid_telegram_token",
            hint="Set a valid TELEGRAM_BOT_TOKEN in .env (get one from @BotFather)",
        )
        return

    await app.start()

    # Set the Telegram command menu (only standalone commands)
    if app.post_init:
        await app.post_init(app)

    await app.updater.start_polling()

    logger.info("bot_running", channel=settings.telegram_channel_id)

    # Keep running until interrupted
    try:
        await asyncio.Event().wait()
    except (KeyboardInterrupt, SystemExit):
        logger.info("shutting_down")
    finally:
        await app.updater.stop()
        await app.stop()
        await app.shutdown()


async def async_main() -> None:
    """Initialize database, sync markets, start WebSocket monitor, then start the bot."""
    logger.info("initializing", database=settings.database_url)

    # Initialize database tables
    await init_db()

    # Initial market sync
    count = await sync_markets()
    logger.info("initial_sync_complete", markets=count)

    # Start WebSocket live monitor if enabled
    monitor = None
    if settings.ws_enabled:
        try:
            from src.polymarket.live_monitor import start_live_monitor

            monitor = await start_live_monitor()
            logger.info("live_monitor_started")
        except Exception:
            logger.warning("live_monitor_start_failed")

    # Start bot
    try:
        await run_bot()
    finally:
        # Ensure WebSocket monitor is stopped on shutdown
        if monitor is not None:
            try:
                await monitor.stop()
                logger.info("live_monitor_stopped")
            except Exception:
                logger.warning("live_monitor_stop_failed")


def main() -> None:
    """CLI entry point."""
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
