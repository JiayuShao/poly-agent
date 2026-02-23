"""/settings, /health, /help admin commands."""

from __future__ import annotations

import time
from datetime import datetime

import structlog
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import CallbackQueryHandler, CommandHandler, ContextTypes

from config.settings import settings
from src.storage.database import async_session
from src.storage.repositories import CostTrackingRepo, MarketRepo, SubscriberRepo
from src.telegram_bot.formatters import format_health, format_help
from src.telegram_bot.keyboards import settings_keyboard

logger = structlog.get_logger()

# Track bot start time
_start_time = time.time()


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help."""
    await update.message.reply_text(format_help(), parse_mode=ParseMode.HTML)


async def help_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle help from inline menu."""
    query = update.callback_query
    if query:
        await query.edit_message_text(format_help(), parse_mode=ParseMode.HTML)


async def health_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /health — bot status & diagnostics."""
    uptime_seconds = int(time.time() - _start_time)
    hours, remainder = divmod(uptime_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    uptime_str = f"{hours}h {minutes}m {seconds}s"

    # Check API health
    api_status = {"gamma": False, "clob": False, "database": False}

    try:
        from src.polymarket.gamma_client import GammaClient

        gamma = GammaClient(settings.gamma_api_url)
        markets = await gamma.get_markets(limit=1)
        api_status["gamma"] = len(markets) > 0
        await gamma.close()
    except Exception:
        pass

    try:
        from src.polymarket.clob_client import ClobClient

        clob = ClobClient(settings.clob_api_url)
        try:
            await clob._get("/markets", params={"limit": 1})
            api_status["clob"] = True
        finally:
            await clob.close()
    except Exception:
        pass

    try:
        async with async_session() as session:
            repo = MarketRepo(session)
            count = await repo.count_active()
            api_status["database"] = True
    except Exception:
        count = 0

    # Get daily cost
    try:
        async with async_session() as session:
            cost_repo = CostTrackingRepo(session)
            daily_cost = await cost_repo.get_daily_total()
    except Exception:
        daily_cost = 0.0

    text = format_health(
        uptime=uptime_str,
        markets_count=count,
        last_sync=datetime.utcnow().strftime("%H:%M UTC"),
        api_status=api_status,
        daily_cost=daily_cost,
    )
    await update.message.reply_text(text, parse_mode=ParseMode.HTML)


async def settings_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /settings."""
    await show_settings(update, context)


async def show_settings(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show settings menu."""
    chat_id = update.effective_chat.id

    async with async_session() as session:
        repo = SubscriberRepo(session)
        sub = await repo.get_or_create(chat_id)
        await session.commit()

        sub_dict = {
            "digest_enabled": sub.digest_enabled,
            "timezone": sub.timezone,
            "alert_threshold": sub.alert_threshold,
        }

    text = "⚙️ <b>Settings</b>"
    keyboard = settings_keyboard(sub_dict)

    if update.callback_query:
        await update.callback_query.edit_message_text(
            text, parse_mode=ParseMode.HTML, reply_markup=keyboard
        )
    elif update.message:
        await update.message.reply_text(
            text, parse_mode=ParseMode.HTML, reply_markup=keyboard
        )


async def toggle_digest_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Toggle daily digest on/off."""
    query = update.callback_query
    if not query:
        return
    await query.answer()

    chat_id = update.effective_chat.id

    async with async_session() as session:
        repo = SubscriberRepo(session)
        sub = await repo.get_or_create(chat_id)
        new_value = not sub.digest_enabled
        await repo.update_preferences(chat_id, digest_enabled=new_value)
        await session.commit()

    status = "enabled ✅" if new_value else "disabled ❌"
    await query.answer(f"Daily digest {status}")
    await show_settings(update, context)


def get_handlers() -> list:
    """Return handlers for admin commands."""
    return [
        CommandHandler("help", help_command),
        CommandHandler("health", health_command),
        CommandHandler("settings", settings_command),
        CallbackQueryHandler(toggle_digest_callback, pattern="^toggle_digest$"),
    ]
