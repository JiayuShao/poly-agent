"""InlineKeyboardMarkup builders for Telegram bot interactions."""

from __future__ import annotations

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from src.polymarket.tag_cache import CategoryInfo, TagInfo


def main_menu_keyboard() -> InlineKeyboardMarkup:
    """Main menu shown after /start."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("📈 Browse Markets", callback_data="browse_markets"),
                InlineKeyboardButton("🔔 My Alerts", callback_data="my_alerts"),
            ],
            [
                InlineKeyboardButton("⭐ My Watchlist", callback_data="my_watchlist"),
                InlineKeyboardButton("⚙️ Settings", callback_data="settings"),
            ],
            [
                InlineKeyboardButton("🎯 Accuracy", callback_data="accuracy"),
                InlineKeyboardButton("❓ Help", callback_data="help"),
            ],
        ]
    )


def prediction_keyboard(market_id: str, slug: str = "") -> InlineKeyboardMarkup:
    """Inline keyboard shown below a prediction result."""
    polymarket_url = f"https://polymarket.com/event/{slug}" if slug else "https://polymarket.com"
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("🔔 Set Alert", callback_data=f"set_alert:{market_id}"),
                InlineKeyboardButton("🔬 Deep Dive", callback_data=f"deepdive:{market_id}"),
                InlineKeyboardButton("🌐 Polymarket", url=polymarket_url),
            ],
        ]
    )


def alert_notification_keyboard(market_id: str, alert_id: int) -> InlineKeyboardMarkup:
    """Inline keyboard for alert notifications."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("📊 Predict", callback_data=f"predict:{market_id}"),
                InlineKeyboardButton("📈 View Market", callback_data=f"market:{market_id}"),
                InlineKeyboardButton("🔇 Mute Alert", callback_data=f"mute_alert:{alert_id}"),
            ],
        ]
    )


def market_list_keyboard(
    markets: list[tuple[str, str]],
    page: int = 0,
    total_pages: int = 1,
    prefix: str = "market",
) -> InlineKeyboardMarkup:
    """Paginated list of markets.

    Args:
        markets: list of (market_id, short_label) tuples
        page: current page (0-indexed)
        total_pages: total number of pages
        prefix: callback_data prefix for market selection
    """
    buttons = []
    for market_id, label in markets:
        buttons.append([InlineKeyboardButton(label, callback_data=f"{prefix}:{market_id}")])

    # Pagination row
    nav = []
    if page > 0:
        nav.append(InlineKeyboardButton("◀️ Prev", callback_data=f"page:{prefix}:{page - 1}"))
    nav.append(InlineKeyboardButton(f"{page + 1}/{total_pages}", callback_data="noop"))
    if page < total_pages - 1:
        nav.append(InlineKeyboardButton("Next ▶️", callback_data=f"page:{prefix}:{page + 1}"))
    if nav:
        buttons.append(nav)

    return InlineKeyboardMarkup(buttons)


def category_keyboard(
    dynamic_categories: list[CategoryInfo] | None = None,
) -> InlineKeyboardMarkup:
    """Category selection keyboard.

    Uses dynamic categories from TagCache if provided, otherwise falls back
    to a hardcoded default set.
    """
    if dynamic_categories:
        items = [(c.label, c.slug) for c in dynamic_categories]
    else:
        items = [
            ("Politics", "politics"),
            ("Crypto", "crypto"),
            ("Sports", "sports"),
            ("Science", "science"),
            ("Finance", "finance"),
            ("Entertainment", "entertainment"),
        ]

    buttons = []
    row = []
    for label, slug in items:
        row.append(InlineKeyboardButton(label, callback_data=f"category:{slug}"))
        if len(row) == 2:
            buttons.append(row)
            row = []
    if row:
        buttons.append(row)
    return InlineKeyboardMarkup(buttons)


def topics_keyboard(categories: list[CategoryInfo]) -> InlineKeyboardMarkup:
    """Top-level category grid for /topics. Callback: t_cat:<slug>."""
    buttons = []
    row = []
    for cat in categories:
        row.append(
            InlineKeyboardButton(cat.label, callback_data=f"t_cat:{cat.slug}")
        )
        if len(row) == 2:
            buttons.append(row)
            row = []
    if row:
        buttons.append(row)
    return InlineKeyboardMarkup(buttons)


def subtopics_keyboard(
    tags: list[TagInfo], parent_label: str = ""
) -> InlineKeyboardMarkup:
    """Tag buttons within a category + Back button. Callback: t_tag:<slug>."""
    buttons = []
    row = []
    for tag in tags:
        row.append(
            InlineKeyboardButton(tag.label, callback_data=f"t_tag:{tag.slug}")
        )
        if len(row) == 2:
            buttons.append(row)
            row = []
    if row:
        buttons.append(row)
    buttons.append([InlineKeyboardButton("< Back to Topics", callback_data="t_back")])
    return InlineKeyboardMarkup(buttons)


def event_list_keyboard(
    events: list[tuple[str, str]],
) -> InlineKeyboardMarkup:
    """Event selection buttons. Callback: t_evt:<event_id>.

    Args:
        events: list of (event_id, short_label) tuples
    """
    buttons = []
    for event_id, label in events:
        buttons.append(
            [InlineKeyboardButton(label, callback_data=f"t_evt:{event_id}")]
        )
    buttons.append([InlineKeyboardButton("< Back to Topics", callback_data="t_back")])
    return InlineKeyboardMarkup(buttons)


def accuracy_period_keyboard() -> InlineKeyboardMarkup:
    """Toggle between accuracy time periods."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("7 Days", callback_data="accuracy:7"),
                InlineKeyboardButton("30 Days", callback_data="accuracy:30"),
                InlineKeyboardButton("All Time", callback_data="accuracy:all"),
            ],
        ]
    )


def alert_config_keyboard(thresholds: list[int] | None = None) -> InlineKeyboardMarkup:
    """Threshold selection for alert configuration."""
    if thresholds is None:
        thresholds = [5, 10, 15, 20]
    buttons = [
        [InlineKeyboardButton(f"{t}%", callback_data=f"threshold:{t}") for t in thresholds]
    ]
    buttons.append([InlineKeyboardButton("❌ Cancel", callback_data="cancel_alert")])
    return InlineKeyboardMarkup(buttons)


def direction_keyboard() -> InlineKeyboardMarkup:
    """Alert direction selection."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("📈 Up Only", callback_data="direction:up"),
                InlineKeyboardButton("📉 Down Only", callback_data="direction:down"),
                InlineKeyboardButton("↕️ Both", callback_data="direction:both"),
            ],
        ]
    )


def confirm_keyboard(action: str = "confirm") -> InlineKeyboardMarkup:
    """Generic confirm/cancel keyboard."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("✅ Confirm", callback_data=f"{action}:yes"),
                InlineKeyboardButton("❌ Cancel", callback_data=f"{action}:no"),
            ],
        ]
    )


def watchlist_keyboard(markets: list[tuple[str, str]]) -> InlineKeyboardMarkup:
    """Watchlist with remove buttons."""
    buttons = []
    for market_id, label in markets:
        buttons.append(
            [
                InlineKeyboardButton(label, callback_data=f"market:{market_id}"),
                InlineKeyboardButton("❌", callback_data=f"unwatch:{market_id}"),
            ]
        )
    buttons.append([InlineKeyboardButton("➕ Add Market", callback_data="watch_add")])
    return InlineKeyboardMarkup(buttons)


def settings_keyboard(subscriber: dict) -> InlineKeyboardMarkup:
    """Settings menu."""
    digest_status = "✅" if subscriber.get("digest_enabled", True) else "❌"
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    f"Daily Digest: {digest_status}",
                    callback_data="toggle_digest",
                ),
            ],
            [
                InlineKeyboardButton("📂 Categories", callback_data="edit_categories"),
                InlineKeyboardButton("🔔 Alert Threshold", callback_data="edit_threshold"),
            ],
            [
                InlineKeyboardButton("🌍 Timezone", callback_data="edit_timezone"),
            ],
        ]
    )
