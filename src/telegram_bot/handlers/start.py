"""/start flow: welcome message + subscription setup."""

from __future__ import annotations

import structlog
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import CallbackQueryHandler, CommandHandler, ContextTypes

from src.storage.database import async_session
from src.storage.repositories import SubscriberRepo
from src.telegram_bot.formatters import format_welcome
from src.telegram_bot.keyboards import category_keyboard, main_menu_keyboard

logger = structlog.get_logger()


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start — welcome + register subscriber."""
    if not update.effective_chat:
        return

    chat_id = update.effective_chat.id
    username = update.effective_user.username if update.effective_user else ""

    # Register subscriber
    async with async_session() as session:
        repo = SubscriberRepo(session)
        await repo.get_or_create(chat_id, username or "")
        await session.commit()

    await update.message.reply_text(
        format_welcome(),
        parse_mode=ParseMode.HTML,
        reply_markup=main_menu_keyboard(),
    )
    logger.info("user_started", chat_id=chat_id, username=username)


async def main_menu_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle main menu button presses."""
    query = update.callback_query
    if not query:
        return
    await query.answer()

    data = query.data
    if data == "browse_markets":
        await query.edit_message_text(
            "<b>📂 Select a category:</b>",
            parse_mode=ParseMode.HTML,
            reply_markup=category_keyboard(),
        )
    elif data == "my_alerts":
        # Delegate to alerts handler
        from src.telegram_bot.handlers.alerts import show_user_alerts

        await show_user_alerts(update, context)
    elif data == "my_watchlist":
        from src.telegram_bot.handlers.browse import show_watchlist

        await show_watchlist(update, context)
    elif data == "settings":
        from src.telegram_bot.handlers.admin import show_settings

        await show_settings(update, context)
    elif data == "accuracy":
        from src.telegram_bot.handlers.accuracy import show_accuracy

        await show_accuracy(update, context)
    elif data == "help":
        from src.telegram_bot.handlers.admin import help_callback

        await help_callback(update, context)


def get_handlers() -> list:
    """Return handlers for start flow."""
    return [
        CommandHandler("start", start_command),
        CallbackQueryHandler(main_menu_callback, pattern="^(browse_markets|my_alerts|my_watchlist|settings|accuracy|help)$"),
    ]
