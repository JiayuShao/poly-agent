"""/topics and /events commands — browse markets via Polymarket's tag system."""

from __future__ import annotations

import structlog
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import CallbackQueryHandler, CommandHandler, ContextTypes

from src.polymarket.tag_cache import tag_cache
from src.telegram_bot.formatters import format_event_detail, format_event_list
from src.telegram_bot.keyboards import (
    event_list_keyboard,
    subtopics_keyboard,
    topics_keyboard,
)

logger = structlog.get_logger()


async def topics_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /topics — show top-level categories as inline keyboard."""
    if not update.message:
        return

    await tag_cache.ensure_loaded()
    categories = tag_cache.get_top_categories()

    if not categories:
        await update.message.reply_text(
            "Could not load topics. Try again later.",
        )
        return

    await update.message.reply_text(
        "<b>🗂️ Browse by Topic</b>\n\nSelect a category:",
        parse_mode=ParseMode.HTML,
        reply_markup=topics_keyboard(categories),
    )


async def topic_category_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Handle t_cat:<slug> — show tags within a category."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()

    slug = query.data.split(":", 1)[1]

    await tag_cache.ensure_loaded()

    # Show tags belonging to this category
    tags = tag_cache.get_tags_for_category(slug)

    # Also check for child categories
    children = tag_cache.get_children(slug)

    if not tags and not children:
        # No tags/children — try fetching events directly by category slug
        await _show_events_for_tag(query, slug)
        return

    if tags:
        cat = next(
            (c for c in tag_cache.get_top_categories() if c.slug == slug),
            None,
        )
        label = cat.label if cat else slug.title()
        await query.edit_message_text(
            f"<b>🗂️ {label}</b>\n\nSelect a topic:",
            parse_mode=ParseMode.HTML,
            reply_markup=subtopics_keyboard(tags, parent_label=label),
        )
    elif children:
        # Show child categories as buttons (reuse subtopics_keyboard with CategoryInfo -> TagInfo)
        from src.polymarket.tag_cache import TagInfo

        pseudo_tags = [TagInfo(slug=c.slug, label=c.label) for c in children]
        cat = next(
            (c for c in tag_cache.get_top_categories() if c.slug == slug),
            None,
        )
        label = cat.label if cat else slug.title()
        await query.edit_message_text(
            f"<b>🗂️ {label}</b>\n\nSelect a subcategory:",
            parse_mode=ParseMode.HTML,
            reply_markup=subtopics_keyboard(pseudo_tags, parent_label=label),
        )


async def topic_tag_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Handle t_tag:<slug> — fetch and show events for this tag."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer("Loading events...")

    slug = query.data.split(":", 1)[1]
    await _show_events_for_tag(query, slug)


async def _show_events_for_tag(query, tag_slug: str) -> None:
    """Fetch events by tag_slug and display them."""
    from config.settings import settings
    from src.polymarket.gamma_client import GammaClient

    try:
        gamma = GammaClient(settings.gamma_api_url)
        try:
            events = await gamma.get_events_by_tag(tag_slug, limit=5)
        finally:
            await gamma.close()
    except Exception:
        logger.exception("topic_events_fetch_failed", tag=tag_slug)
        await query.edit_message_text(
            f"Failed to load events for <b>{tag_slug}</b>. Try again later.",
            parse_mode=ParseMode.HTML,
        )
        return

    if not events:
        await query.edit_message_text(
            f"No active events found for <b>{tag_slug}</b>.",
            parse_mode=ParseMode.HTML,
        )
        return

    text = format_event_list(events, title=f"{tag_slug.replace('-', ' ').title()} Events")

    # Store events in context for detail view
    event_items = []
    for evt in events:
        label = evt.title[:50] + ("..." if len(evt.title) > 50 else "")
        event_items.append((evt.id, f"📋 {label}"))

    # Stash events for detail lookup (keyed by event ID)
    if query.message and hasattr(query, "_bot"):
        pass  # We'll re-fetch on detail click

    await query.edit_message_text(
        text,
        parse_mode=ParseMode.HTML,
        reply_markup=event_list_keyboard(event_items),
    )


async def topic_event_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Handle t_evt:<id> — show all markets in an event."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer("Loading event details...")

    event_id = query.data.split(":", 1)[1]

    from config.settings import settings
    from src.polymarket.gamma_client import GammaClient

    try:
        gamma = GammaClient(settings.gamma_api_url)
        try:
            data = await gamma._get(f"/events/{event_id}")
            if data:
                from src.polymarket.gamma_client import _parse_event

                event = _parse_event(data)
            else:
                event = None
        finally:
            await gamma.close()
    except Exception:
        logger.exception("topic_event_detail_failed", event_id=event_id)
        await query.edit_message_text("Failed to load event details. Try again later.")
        return

    if not event:
        await query.edit_message_text("Event not found.")
        return

    text = format_event_detail(event)
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup

    keyboard = InlineKeyboardMarkup(
        [[InlineKeyboardButton("< Back to Topics", callback_data="t_back")]]
    )
    await query.edit_message_text(
        text,
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard,
        disable_web_page_preview=True,
    )


async def events_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /events [tag] — show events, optionally filtered by tag."""
    if not update.message:
        return

    tag_slug = ""
    if context.args:
        query_text = " ".join(context.args).strip().lower()
        # Try exact match first, then fuzzy
        await tag_cache.ensure_loaded()
        matched = tag_cache.fuzzy_match_tag(query_text)
        tag_slug = matched or query_text.replace(" ", "-")

    from config.settings import settings
    from src.polymarket.gamma_client import GammaClient

    try:
        gamma = GammaClient(settings.gamma_api_url)
        try:
            if tag_slug:
                events = await gamma.get_events_by_tag(tag_slug, limit=5)
            else:
                events = await gamma.get_events(limit=5, active=True)
        finally:
            await gamma.close()
    except Exception:
        logger.exception("events_command_failed")
        await update.message.reply_text("Failed to load events. Try again later.")
        return

    title = f"{tag_slug.replace('-', ' ').title()} Events" if tag_slug else "Top Events"
    text = format_event_list(events, title=title)

    event_items = []
    for evt in events:
        label = evt.title[:50] + ("..." if len(evt.title) > 50 else "")
        event_items.append((evt.id, f"📋 {label}"))

    await update.message.reply_text(
        text,
        parse_mode=ParseMode.HTML,
        reply_markup=event_list_keyboard(event_items) if event_items else None,
    )


async def back_to_topics_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Handle t_back — return to top-level category list."""
    query = update.callback_query
    if not query:
        return
    await query.answer()

    await tag_cache.ensure_loaded()
    categories = tag_cache.get_top_categories()

    if not categories:
        await query.edit_message_text("Could not load topics. Try again later.")
        return

    await query.edit_message_text(
        "<b>🗂️ Browse by Topic</b>\n\nSelect a category:",
        parse_mode=ParseMode.HTML,
        reply_markup=topics_keyboard(categories),
    )


def get_handlers() -> list:
    """Return handlers for topic browsing."""
    return [
        CommandHandler("topics", topics_command),
        CommandHandler("events", events_command),
        CallbackQueryHandler(topic_category_callback, pattern=r"^t_cat:"),
        CallbackQueryHandler(topic_tag_callback, pattern=r"^t_tag:"),
        CallbackQueryHandler(topic_event_callback, pattern=r"^t_evt:"),
        CallbackQueryHandler(back_to_topics_callback, pattern=r"^t_back$"),
    ]
