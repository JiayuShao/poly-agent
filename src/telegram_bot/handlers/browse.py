"""/trending, /categories with inline keyboard navigation."""

from __future__ import annotations

import html as html_module

import structlog
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import CallbackQueryHandler, CommandHandler, ContextTypes

from src.storage.database import async_session
from src.storage.repositories import MarketRepo, WatchlistRepo
from src.telegram_bot.formatters import format_market_info, format_market_list
from src.telegram_bot.keyboards import (
    category_keyboard,
    market_list_keyboard,
    watchlist_keyboard,
)

logger = structlog.get_logger()

PAGE_SIZE = 5


async def trending_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /trending — top markets by 24h volume."""
    async with async_session() as session:
        repo = MarketRepo(session)
        markets = await repo.get_trending(limit=10)

    if not markets:
        await update.message.reply_text("No trending markets found. Try syncing first.")
        return

    text = format_market_list(markets, title="🔥 Trending Markets")
    market_items = [
        (m.condition_id, f"📊 {m.question[:50]}") for m in markets[:PAGE_SIZE]
    ]
    keyboard = market_list_keyboard(market_items, page=0, total_pages=2, prefix="market")

    await update.message.reply_text(text, parse_mode=ParseMode.HTML, reply_markup=keyboard)


async def categories_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /categories — browse by category (dynamic from API)."""
    from src.polymarket.tag_cache import tag_cache

    try:
        await tag_cache.ensure_loaded()
        categories = tag_cache.get_top_categories()
    except Exception:
        categories = None

    await update.message.reply_text(
        "<b>📂 Browse by Category</b>\n\nSelect a category:",
        parse_mode=ParseMode.HTML,
        reply_markup=category_keyboard(dynamic_categories=categories or None),
    )


async def category_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle category selection — fetches markets via tag_slug from API."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()

    category = query.data.split(":")[1]

    # Try API tag-based search first, fall back to local DB
    markets = []
    try:
        from config.settings import settings
        from src.polymarket.gamma_client import GammaClient

        gamma = GammaClient(settings.gamma_api_url)
        try:
            api_markets = await gamma.search_markets_by_tag(category, limit=10)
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
        logger.exception("category_api_fetch_failed", category=category)

    # Fallback to local DB
    if not markets:
        async with async_session() as session:
            repo = MarketRepo(session)
            markets = await repo.get_by_category(category, limit=10)

    if not markets:
        await query.edit_message_text(
            f"No markets found in category: <b>{html_module.escape(category)}</b>",
            parse_mode=ParseMode.HTML,
        )
        return

    text = format_market_list(markets, title=f"📂 {category.title()} Markets")
    await query.edit_message_text(text, parse_mode=ParseMode.HTML)


async def market_detail_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle market detail view from list."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()

    market_id = query.data.split(":", 1)[1]

    async with async_session() as session:
        repo = MarketRepo(session)
        market = await repo.get(market_id)

    if not market:
        await query.edit_message_text("Market not found.")
        return

    text = format_market_info(market)
    from src.telegram_bot.keyboards import prediction_keyboard

    keyboard = prediction_keyboard(market_id, market.slug)
    await query.edit_message_text(text, parse_mode=ParseMode.HTML, reply_markup=keyboard)


async def page_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle pagination."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()

    parts = query.data.split(":")
    prefix = parts[1]
    page = int(parts[2])

    async with async_session() as session:
        repo = MarketRepo(session)
        markets = await repo.get_trending(limit=PAGE_SIZE * 5)

    start = page * PAGE_SIZE
    end = start + PAGE_SIZE
    page_markets = markets[start:end]
    total_pages = (len(markets) + PAGE_SIZE - 1) // PAGE_SIZE

    text = format_market_list(page_markets, title="🔥 Trending Markets")
    market_items = [
        (m.condition_id, f"📊 {m.question[:50]}") for m in page_markets
    ]
    keyboard = market_list_keyboard(market_items, page=page, total_pages=total_pages, prefix=prefix)

    await query.edit_message_text(text, parse_mode=ParseMode.HTML, reply_markup=keyboard)


async def watchlist_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /watchlist."""
    await show_watchlist(update, context)


async def show_watchlist(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show user's watchlist."""
    chat_id = update.effective_chat.id

    async with async_session() as session:
        watch_repo = WatchlistRepo(session)
        watched = await watch_repo.get_for_user(chat_id)

        mkt_repo = MarketRepo(session)
        items = []
        for w in watched:
            market = await mkt_repo.get(w.market_id)
            if market:
                label = f"📊 {market.question[:50]}"
                items.append((w.market_id, label))

    if not items:
        text = "⭐ <b>My Watchlist</b>\n\nNo markets watched yet.\nUse /market to find markets to watch."
    else:
        text = "⭐ <b>My Watchlist</b>"

    if update.callback_query:
        if items:
            await update.callback_query.edit_message_text(
                text, parse_mode=ParseMode.HTML, reply_markup=watchlist_keyboard(items)
            )
        else:
            await update.callback_query.edit_message_text(text, parse_mode=ParseMode.HTML)
    elif update.message:
        if items:
            await update.message.reply_text(
                text, parse_mode=ParseMode.HTML, reply_markup=watchlist_keyboard(items)
            )
        else:
            await update.message.reply_text(text, parse_mode=ParseMode.HTML)


async def unwatch_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Remove a market from watchlist."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer("Removed from watchlist.")

    market_id = query.data.split(":", 1)[1]
    chat_id = update.effective_chat.id

    async with async_session() as session:
        repo = WatchlistRepo(session)
        await repo.remove(chat_id, market_id)
        await session.commit()

    # Refresh watchlist
    await show_watchlist(update, context)


async def set_alert_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle set_alert inline button — show threshold picker."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()

    market_id = query.data.split(":", 1)[1]
    context.user_data["alert_market_id"] = market_id

    from src.telegram_bot.keyboards import alert_config_keyboard

    await query.edit_message_text(
        "🔔 <b>Set Alert</b>\n\nSelect price movement threshold:",
        parse_mode=ParseMode.HTML,
        reply_markup=alert_config_keyboard(),
    )


def get_handlers() -> list:
    """Return handlers for browsing."""
    return [
        CommandHandler("trending", trending_command),
        CommandHandler("categories", categories_command),
        CommandHandler("watchlist", watchlist_command),
        CallbackQueryHandler(category_callback, pattern=r"^category:"),
        CallbackQueryHandler(market_detail_callback, pattern=r"^market:"),
        CallbackQueryHandler(page_callback, pattern=r"^page:"),
        CallbackQueryHandler(unwatch_callback, pattern=r"^unwatch:"),
        CallbackQueryHandler(set_alert_callback, pattern=r"^set_alert:"),
    ]
