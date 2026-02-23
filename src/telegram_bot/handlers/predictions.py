"""/predict and /market commands + inline keyboard flows."""

from __future__ import annotations

import time

import structlog
from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import CallbackQueryHandler, CommandHandler, ContextTypes

from src.storage.database import async_session
from src.storage.repositories import MarketRepo
from src.telegram_bot.formatters import format_market_info, format_prediction
from src.telegram_bot.keyboards import prediction_keyboard

logger = structlog.get_logger()

MAX_QUERY_LENGTH = 500

# Per-user rate limiting: {chat_id: last_predict_timestamp}
_predict_cooldowns: dict[int, float] = {}
_PREDICT_COOLDOWN_SECONDS = 30  # Min seconds between /predict calls per user


async def predict_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /predict <market query> — run consensus prediction."""
    if not update.message or not context.args:
        if update.message:
            await update.message.reply_text(
                "Usage: /predict &lt;market query&gt;\n"
                "Example: /predict Will BTC hit 100k?",
                parse_mode=ParseMode.HTML,
            )
        return

    query = " ".join(context.args)[:MAX_QUERY_LENGTH]

    # Rate limit: prevent spamming expensive predictions
    chat_id = update.effective_chat.id
    now = time.time()
    last_call = _predict_cooldowns.get(chat_id, 0)
    if now - last_call < _PREDICT_COOLDOWN_SECONDS:
        remaining = int(_PREDICT_COOLDOWN_SECONDS - (now - last_call))
        await update.message.reply_text(
            f"Please wait {remaining}s before requesting another prediction."
        )
        return
    _predict_cooldowns[chat_id] = now

    await update.message.reply_chat_action(ChatAction.TYPING)

    # Find matching market
    async with async_session() as session:
        repo = MarketRepo(session)
        markets = await repo.search(query, limit=1)

    if not markets:
        await update.message.reply_text(
            f"No markets found matching: <i>{query}</i>\n"
            "Try /trending to see active markets.",
            parse_mode=ParseMode.HTML,
        )
        return

    market = markets[0]

    # Run prediction via analysis engine
    try:
        from src.agents.consensus import run_consensus_prediction

        prediction = await run_consensus_prediction(market.condition_id)

        async with async_session() as session:
            mkt_repo = MarketRepo(session)
            mkt = await mkt_repo.get(market.condition_id)

        if prediction and mkt:
            text = format_prediction(prediction, mkt)
            keyboard = prediction_keyboard(market.condition_id, market.slug)
            await update.message.reply_text(
                text, parse_mode=ParseMode.HTML, reply_markup=keyboard
            )
        else:
            await update.message.reply_text("Failed to generate prediction. Try again later.")
    except Exception:
        logger.exception("prediction_failed", market=market.condition_id)
        # Fallback: show market data
        text = format_market_info(market)
        await update.message.reply_text(
            text + "\n\n<i>⚠️ AI prediction unavailable. Showing market data.</i>",
            parse_mode=ParseMode.HTML,
        )


async def market_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /market <query> — quick data lookup, no AI."""
    if not update.message or not context.args:
        if update.message:
            await update.message.reply_text(
                "Usage: /market &lt;query&gt;\nExample: /market bitcoin",
                parse_mode=ParseMode.HTML,
            )
        return

    query = " ".join(context.args)[:MAX_QUERY_LENGTH]
    query_lower = query.lower()

    # Map common short queries to Polymarket tag slugs
    TAG_MAP = {
        "ai": "ai",
        "artificial intelligence": "ai",
        "crypto": "crypto",
        "bitcoin": "bitcoin",
        "btc": "bitcoin",
        "ethereum": "ethereum",
        "eth": "ethereum",
        "politics": "politics",
        "trump": "trump",
        "election": "elections",
        "sports": "sports",
        "nba": "nba",
        "nfl": "nfl",
        "soccer": "soccer",
        "finance": "finance",
        "fed": "fed",
        "tech": "tech",
        "china": "china",
        "ukraine": "ukraine",
        "russia": "russia",
        "openai": "openai",
        "chatgpt": "chatgpt",
    }

    from config.settings import settings
    from src.polymarket.gamma_client import GammaClient
    from src.polymarket.tag_cache import tag_cache

    markets = []
    tag_slug = TAG_MAP.get(query_lower)

    # Fuzzy fallback: if not in TAG_MAP, try fuzzy match against cached tags
    if not tag_slug:
        try:
            await tag_cache.ensure_loaded()
            tag_slug = tag_cache.fuzzy_match_tag(query_lower)
        except Exception:
            pass

    try:
        gamma = GammaClient(settings.gamma_api_url)
        try:
            if tag_slug:
                # Use tag-based search (reliable)
                api_markets = await gamma.search_markets_by_tag(tag_slug, limit=20)
            else:
                api_markets = []

            # Filter to meaningful markets
            api_markets = [
                m for m in api_markets
                if m.volume_24h > 0
                and 0.01 < m.yes_price < 0.99
            ][:5]

            if api_markets:
                async with async_session() as session:
                    repo = MarketRepo(session)
                    for m in api_markets:
                        await repo.upsert(m)
                    await session.commit()
                    for m in api_markets:
                        row = await repo.get(m.condition_id)
                        if row:
                            markets.append(row)
        finally:
            await gamma.close()
    except Exception:
        pass

    # Fall back to local DB search
    if not markets:
        async with async_session() as session:
            repo = MarketRepo(session)
            markets = await repo.search(query, limit=5)

    if not markets:
        await update.message.reply_text(
            f"No markets found matching: <i>{query}</i>",
            parse_mode=ParseMode.HTML,
        )
        return

    if len(markets) == 1:
        text = format_market_info(markets[0])
        await update.message.reply_text(text, parse_mode=ParseMode.HTML)
    else:
        from src.telegram_bot.formatters import format_market_list

        text = format_market_list(markets, title=f"Results for '{query}'")
        await update.message.reply_text(text, parse_mode=ParseMode.HTML)


async def predict_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle inline button to trigger prediction for a market."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer("Generating prediction...")

    market_id = query.data.split(":", 1)[1]

    try:
        from src.agents.consensus import run_consensus_prediction

        prediction = await run_consensus_prediction(market_id)

        async with async_session() as session:
            mkt_repo = MarketRepo(session)
            mkt = await mkt_repo.get(market_id)

        if prediction and mkt:
            text = format_prediction(prediction, mkt)
            keyboard = prediction_keyboard(market_id, mkt.slug)
            await query.edit_message_text(
                text, parse_mode=ParseMode.HTML, reply_markup=keyboard
            )
    except Exception:
        logger.exception("predict_callback_failed", market_id=market_id)
        await query.edit_message_text("⚠️ Prediction failed. Try again later.")


def get_handlers() -> list:
    """Return handlers for prediction commands."""
    return [
        CommandHandler("predict", predict_command),
        CommandHandler("market", market_command),
        CallbackQueryHandler(predict_callback, pattern=r"^predict:"),
    ]
