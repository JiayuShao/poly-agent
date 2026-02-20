"""/alerts command + ConversationHandler for multi-step config."""

from __future__ import annotations

import html as html_module

import structlog
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import (
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
    MessageHandler,
    filters,
)

from src.storage.database import async_session
from src.storage.repositories import AlertRepo, MarketRepo, SubscriberRepo
from src.telegram_bot.keyboards import (
    alert_config_keyboard,
    confirm_keyboard,
    direction_keyboard,
)

logger = structlog.get_logger()

# Conversation states
SELECT_MARKET, SELECT_THRESHOLD, SELECT_DIRECTION, CONFIRM = range(4)


async def alerts_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """Handle /alerts — start alert configuration flow."""
    await update.message.reply_text(
        "🔔 <b>Configure Alert</b>\n\n"
        "Type a market name or question to search for:",
        parse_mode=ParseMode.HTML,
    )
    return SELECT_MARKET


async def select_market(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """User typed a market query — find and present matches."""
    query = update.message.text.strip()

    async with async_session() as session:
        repo = MarketRepo(session)
        markets = await repo.search(query, limit=5)

    if not markets:
        await update.message.reply_text(
            "No markets found. Try a different search term, or /cancel to exit.",
            parse_mode=ParseMode.HTML,
        )
        return SELECT_MARKET

    # Store matches for later
    context.user_data["alert_markets"] = {
        str(i): m.condition_id for i, m in enumerate(markets)
    }

    text = "Select a market:\n\n"
    for i, m in enumerate(markets):
        pct = m.yes_price * 100
        pct_str = f"{pct:.0f}%" if pct >= 1 else (f"{pct:.1f}%" if pct >= 0.1 else "&lt;0.1%")
        text += f"/{i} — {html_module.escape(m.question[:70])} ({pct_str})\n"

    text += "\nType the number (e.g., /0) or /cancel to exit."
    await update.message.reply_text(text, parse_mode=ParseMode.HTML)
    return SELECT_THRESHOLD


async def select_threshold(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """User selected a market — ask for threshold."""
    text = update.message.text.strip()

    # Parse market selection
    idx = text.lstrip("/")
    alert_markets = context.user_data.get("alert_markets", {})
    market_id = alert_markets.get(idx)

    if not market_id:
        await update.message.reply_text(
            "Invalid selection. Try again or /cancel.",
            parse_mode=ParseMode.HTML,
        )
        return SELECT_THRESHOLD

    context.user_data["alert_market_id"] = market_id

    await update.message.reply_text(
        "📊 <b>Set price movement threshold</b>\n\n"
        "How much should the price change before alerting you?",
        parse_mode=ParseMode.HTML,
        reply_markup=alert_config_keyboard(),
    )
    return SELECT_DIRECTION


async def threshold_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """User selected a threshold via inline button."""
    query = update.callback_query
    if not query or not query.data:
        return SELECT_DIRECTION
    await query.answer()

    if query.data == "cancel_alert":
        await query.edit_message_text("Alert setup cancelled.")
        return ConversationHandler.END

    threshold = int(query.data.split(":")[1])
    context.user_data["alert_threshold"] = threshold

    await query.edit_message_text(
        f"Threshold: <b>{threshold}%</b>\n\n"
        "Which direction should trigger the alert?",
        parse_mode=ParseMode.HTML,
        reply_markup=direction_keyboard(),
    )
    return CONFIRM


async def direction_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """User selected alert direction."""
    query = update.callback_query
    if not query or not query.data:
        return CONFIRM
    await query.answer()

    direction = query.data.split(":")[1]
    context.user_data["alert_direction"] = direction

    market_id = context.user_data.get("alert_market_id", "")
    threshold = context.user_data.get("alert_threshold", 10)
    dir_label = {"up": "📈 Up Only", "down": "📉 Down Only", "both": "↕️ Both"}.get(
        direction, direction
    )

    await query.edit_message_text(
        f"<b>Confirm Alert</b>\n\n"
        f"Market: <code>{market_id[:20]}...</code>\n"
        f"Threshold: {threshold}%\n"
        f"Direction: {dir_label}",
        parse_mode=ParseMode.HTML,
        reply_markup=confirm_keyboard("alert_confirm"),
    )
    return CONFIRM


async def confirm_alert(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """User confirmed or cancelled the alert."""
    query = update.callback_query
    if not query or not query.data:
        return ConversationHandler.END
    await query.answer()

    if "no" in query.data:
        await query.edit_message_text("Alert setup cancelled.")
        return ConversationHandler.END

    # Create the alert
    chat_id = update.effective_chat.id
    market_id = context.user_data.get("alert_market_id", "")
    threshold = context.user_data.get("alert_threshold", 10)
    direction = context.user_data.get("alert_direction", "both")

    async with async_session() as session:
        # Ensure subscriber exists
        sub_repo = SubscriberRepo(session)
        await sub_repo.get_or_create(chat_id)

        # Get current price for baseline
        mkt_repo = MarketRepo(session)
        market = await mkt_repo.get(market_id)
        current_price = market.yes_price if market else 0

        alert_repo = AlertRepo(session)
        await alert_repo.create(
            chat_id=chat_id,
            market_id=market_id,
            threshold_pct=float(threshold),
            direction=direction,
            last_price=current_price,
        )
        await session.commit()

    await query.edit_message_text(
        "✅ <b>Alert created!</b>\n\n"
        f"You'll be notified when the price moves ≥{threshold}%.\n"
        "Use /myalerts to manage your alerts.",
        parse_mode=ParseMode.HTML,
    )

    # Clear user data
    context.user_data.pop("alert_markets", None)
    context.user_data.pop("alert_market_id", None)
    context.user_data.pop("alert_threshold", None)
    context.user_data.pop("alert_direction", None)

    return ConversationHandler.END


async def cancel_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    """Handle /cancel within conversation."""
    await update.message.reply_text("Alert setup cancelled.")
    return ConversationHandler.END


async def myalerts_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /myalerts — list active alerts."""
    await show_user_alerts(update, context)


async def show_user_alerts(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show user's active alerts (used by both /myalerts and menu callback)."""
    chat_id = update.effective_chat.id

    async with async_session() as session:
        alert_repo = AlertRepo(session)
        alerts = await alert_repo.get_for_user(chat_id)

        mkt_repo = MarketRepo(session)

        if not alerts:
            text = "🔔 <b>My Alerts</b>\n\nNo active alerts. Use /alerts to create one."
        else:
            text = "🔔 <b>My Alerts</b>\n\n"
            for alert in alerts:
                market = await mkt_repo.get(alert.market_id)
                q = html_module.escape(market.question[:60]) if market else alert.market_id[:20]
                dir_emoji = {"up": "📈", "down": "📉", "both": "↕️"}.get(
                    alert.direction, "↕️"
                )
                text += (
                    f"• {q}\n"
                    f"  Threshold: {int(alert.threshold_pct)}% {dir_emoji}\n\n"
                )

    if update.callback_query:
        await update.callback_query.edit_message_text(text, parse_mode=ParseMode.HTML)
    elif update.message:
        await update.message.reply_text(text, parse_mode=ParseMode.HTML)


async def mute_alert_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Mute an alert from a notification inline button."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer("Alert muted.")

    alert_id = int(query.data.split(":")[1])

    async with async_session() as session:
        repo = AlertRepo(session)
        await repo.deactivate(alert_id)
        await session.commit()

    await query.edit_message_text(
        query.message.text + "\n\n<i>🔇 Alert muted.</i>",
        parse_mode=ParseMode.HTML,
    )


def get_handlers() -> list:
    """Return handlers for alerts."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        conv_handler = ConversationHandler(
            entry_points=[CommandHandler("alerts", alerts_command)],
            per_message=False,
            states={
            SELECT_MARKET: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, select_market),
            ],
            SELECT_THRESHOLD: [
                MessageHandler(filters.TEXT, select_threshold),
            ],
            SELECT_DIRECTION: [
                CallbackQueryHandler(threshold_callback, pattern=r"^(threshold:|cancel_alert)"),
            ],
            CONFIRM: [
                CallbackQueryHandler(direction_callback, pattern=r"^direction:"),
                CallbackQueryHandler(confirm_alert, pattern=r"^alert_confirm:"),
            ],
        },
            fallbacks=[CommandHandler("cancel", cancel_command)],
        )

    return [
        conv_handler,
        CommandHandler("myalerts", myalerts_command),
        CallbackQueryHandler(mute_alert_callback, pattern=r"^mute_alert:"),
    ]
