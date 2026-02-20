"""/research and /deepdive commands."""

from __future__ import annotations

import structlog
from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import CallbackQueryHandler, CommandHandler, ContextTypes

from src.storage.database import async_session
from src.storage.repositories import MarketRepo

logger = structlog.get_logger()

MAX_QUERY_LENGTH = 500


async def research_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /research <topic> — full Opus orchestrator pipeline."""
    if not update.message or not context.args:
        if update.message:
            await update.message.reply_text(
                "Usage: /research &lt;topic&gt;\n"
                "Example: /research Fed rate cut impact on crypto markets",
                parse_mode=ParseMode.HTML,
            )
        return

    topic = " ".join(context.args)[:MAX_QUERY_LENGTH]
    await update.message.reply_chat_action(ChatAction.TYPING)

    # Send initial "working on it" message
    status_msg = await update.message.reply_text(
        f"🔬 <b>Researching:</b> <i>{topic}</i>\n\n"
        "This may take a minute — I'm coordinating multiple analysts...",
        parse_mode=ParseMode.HTML,
    )

    try:
        from src.agents.orchestrator import Orchestrator

        orchestrator = Orchestrator()
        result = await orchestrator.research(topic)

        await status_msg.edit_text(
            result,
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )
    except Exception:
        logger.exception("research_failed", topic=topic)
        await status_msg.edit_text(
            f"⚠️ Research on <i>{topic}</i> failed. The orchestrator encountered an error.\n"
            "Try again or try /predict for a specific market.",
            parse_mode=ParseMode.HTML,
        )


async def deepdive_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /deepdive <market> — extended multi-agent analysis."""
    if not update.message or not context.args:
        if update.message:
            await update.message.reply_text(
                "Usage: /deepdive &lt;market&gt;\n"
                "Example: /deepdive Will BTC hit 100k?",
                parse_mode=ParseMode.HTML,
            )
        return

    query = " ".join(context.args)[:MAX_QUERY_LENGTH]
    await update.message.reply_chat_action(ChatAction.TYPING)

    # Find matching market
    async with async_session() as session:
        repo = MarketRepo(session)
        markets = await repo.search(query, limit=1)

    if not markets:
        await update.message.reply_text(
            f"No markets found matching: <i>{query}</i>",
            parse_mode=ParseMode.HTML,
        )
        return

    market = markets[0]

    status_msg = await update.message.reply_text(
        f"🔬 <b>Deep dive:</b> <i>{market.question}</i>\n\n"
        "Running extended multi-agent analysis...",
        parse_mode=ParseMode.HTML,
    )

    try:
        from src.agents.orchestrator import Orchestrator

        orchestrator = Orchestrator()
        result = await orchestrator.deep_dive(market.condition_id)

        await status_msg.edit_text(
            result,
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )
    except Exception:
        logger.exception("deepdive_failed", market=market.condition_id)
        await status_msg.edit_text(
            "⚠️ Deep dive failed. Try /predict for a quicker analysis.",
            parse_mode=ParseMode.HTML,
        )


async def deepdive_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle inline deep dive button."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer("Starting deep dive...")

    market_id = query.data.split(":", 1)[1]

    try:
        from src.agents.orchestrator import Orchestrator

        orchestrator = Orchestrator()
        result = await orchestrator.deep_dive(market_id)

        await query.edit_message_text(
            result,
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )
    except Exception:
        logger.exception("deepdive_callback_failed", market_id=market_id)
        await query.edit_message_text("⚠️ Deep dive failed. Try again later.")


def get_handlers() -> list:
    """Return handlers for research commands."""
    return [
        CommandHandler("research", research_command),
        CommandHandler("deepdive", deepdive_command),
        CallbackQueryHandler(deepdive_callback, pattern=r"^deepdive:"),
    ]
