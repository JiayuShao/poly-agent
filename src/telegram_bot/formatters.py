"""HTML message builders for Telegram messages.

All messages use HTML parse_mode for easier escaping than MarkdownV2.
"""

from __future__ import annotations

import html
import json
from datetime import datetime

from src.storage.orm_models import MarketRow, PredictionRow

# Telegram maximum message length
TELEGRAM_MAX_LENGTH = 4096


def truncate_message(text: str, max_length: int = TELEGRAM_MAX_LENGTH) -> str:
    """Truncate a message to fit within Telegram's limit, preserving valid HTML."""
    if len(text) <= max_length:
        return text
    truncated = text[: max_length - 30]
    # Try to cut at a newline to avoid breaking mid-tag
    last_newline = truncated.rfind("\n")
    if last_newline > max_length // 2:
        truncated = truncated[:last_newline]
    return truncated + "\n\n<i>... (truncated)</i>"


def format_prediction(prediction: PredictionRow, market: MarketRow) -> str:
    """Format a prediction result as an HTML message."""
    prob_str = _format_pct(prediction.predicted_prob)
    market_str = _format_pct(prediction.market_price_at_prediction)
    edge_pct = int(prediction.edge * 100)
    edge_sign = "+" if edge_pct >= 0 else ""

    confidence = prediction.confidence
    confidence_emoji = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}.get(confidence, "⚪")

    factors = json.loads(prediction.key_factors) if prediction.key_factors else []
    sources = json.loads(prediction.sources) if prediction.sources else []

    factors_text = ""
    if factors:
        factors_text = "\n<b>Key Factors:</b>\n"
        for f in factors[:5]:
            factors_text += f"  • {html.escape(str(f))}\n"

    sources_text = ""
    if sources:
        sources_text = f"\n<i>Sources: {html.escape(', '.join(str(s) for s in sources[:5]))}</i>"

    end_date = ""
    if market.end_date:
        end_date = f" | Closes: {market.end_date.strftime('%b %d')}"

    return truncate_message(
        f"<b>📊 PREDICTION</b>\n\n"
        f"<b>{html.escape(market.question)}</b>\n\n"
        f"Our Estimate:  <b>{prob_str} YES</b>\n"
        f"Confidence: {confidence_emoji} {confidence}\n"
        f"Market Price:  {market_str} YES\n"
        f"Edge: <b>{edge_sign}{edge_pct}%</b>\n"
        f"{factors_text}"
        f"{sources_text}\n"
        f"<i>Updated: {prediction.timestamp.strftime('%H:%M UTC')}{end_date}</i>"
    )


def format_market_info(market: MarketRow) -> str:
    """Format a market data card (no AI, just data)."""
    yes_str = _format_pct(market.yes_price)
    no_str = _format_pct(1.0 - market.yes_price)
    vol_str = _format_usd(market.volume_24h)
    liq_str = _format_usd(market.liquidity)

    end_date = ""
    if market.end_date:
        end_date = f"\n📅 Closes: {market.end_date.strftime('%b %d, %Y')}"

    status = "🟢 Active" if market.active else ("🔴 Resolved" if market.resolved else "🟡 Closed")

    return (
        f"<b>📈 {html.escape(market.question)}</b>\n\n"
        f"Price: <b>{yes_str}</b> YES / {no_str} NO\n"
        f"Volume (24h): {vol_str}\n"
        f"Liquidity: {liq_str}\n"
        f"Status: {status}"
        f"{end_date}"
    )


def format_market_list(markets: list[MarketRow], title: str = "Markets") -> str:
    """Format a list of markets for browsing."""
    if not markets:
        return f"<b>{html.escape(title)}</b>\n\nNo markets found."

    lines = [f"<b>📋 {html.escape(title)}</b>\n"]
    for i, m in enumerate(markets, 1):
        yes_str = _format_pct(m.yes_price)
        vol = _format_usd(m.volume_24h)
        q = html.escape(m.question[:80] + ("..." if len(m.question) > 80 else ""))
        lines.append(f"{i}. {q}\n   💰 {yes_str} YES | Vol: {vol}")

    return truncate_message("\n".join(lines))


def format_alert_notification(
    market: MarketRow,
    old_price: float,
    new_price: float,
    threshold: float,
) -> str:
    """Format an alert notification message."""
    old_str = _format_pct(old_price)
    new_str = _format_pct(new_price)
    change_pct = (new_price - old_price) * 100
    change_sign = "+" if change_pct >= 0 else ""
    direction = "📈" if change_pct > 0 else "📉"

    vol_str = _format_usd(market.volume_24h)

    return (
        f"<b>🚨 ALERT: Price {'Spike' if change_pct > 0 else 'Drop'}</b>\n\n"
        f"<b>{html.escape(market.question)}</b>\n"
        f"{old_str} → <b>{new_str}</b> YES ({change_sign}{change_pct:.0f}%) {direction}\n\n"
        f"Volume: {vol_str} (24h)\n"
        f"Triggered: your {int(threshold)}% threshold"
    )


def format_daily_digest(
    top_movers: list[tuple[MarketRow, float]],
    predictions: list[tuple[PredictionRow, MarketRow]],
    stats: dict,
) -> str:
    """Format a daily digest for channel broadcast."""
    date = datetime.utcnow().strftime("%B %d, %Y")

    lines = [
        f"<b>📰 Daily Polymarket Digest — {date}</b>\n",
    ]

    if top_movers:
        lines.append("<b>🔥 Top Movers</b>")
        for market, change in top_movers[:5]:
            yes_str = _format_pct(market.yes_price)
            sign = "+" if change >= 0 else ""
            lines.append(
                f"  • {html.escape(market.question[:60])}\n"
                f"    {yes_str} YES ({sign}{int(change * 100)}%)"
            )
        lines.append("")

    if predictions:
        lines.append("<b>🎯 AI Predictions</b>")
        for pred, mkt in predictions[:5]:
            prob_str = _format_pct(pred.predicted_prob)
            conf = pred.confidence
            lines.append(
                f"  • {html.escape(mkt.question[:60])}\n"
                f"    {prob_str} YES (Confidence: {conf})"
            )
        lines.append("")

    if stats:
        lines.append(
            f"<i>Markets tracked: {stats.get('total_markets', 0)} | "
            f"Predictions today: {stats.get('predictions_today', 0)} | "
            f"Avg Brier: {stats.get('avg_brier', 'N/A')}</i>"
        )

    return truncate_message("\n".join(lines))


def format_accuracy_report(
    brier_7d: float | None,
    brier_30d: float | None,
    brier_all: float | None,
    total_predictions: int,
    total_scored: int,
) -> str:
    """Format accuracy report text."""

    def _fmt(v: float | None) -> str:
        return f"{v:.4f}" if v is not None else "N/A"

    return (
        f"<b>🎯 Prediction Accuracy</b>\n\n"
        f"<b>Brier Scores</b> (lower = better, 0 = perfect)\n"
        f"  7-day:   <code>{_fmt(brier_7d)}</code>\n"
        f"  30-day:  <code>{_fmt(brier_30d)}</code>\n"
        f"  All-time: <code>{_fmt(brier_all)}</code>\n\n"
        f"Total predictions: {total_predictions}\n"
        f"Scored (resolved): {total_scored}\n\n"
        f"<i>A Brier score of 0.25 = random guessing for binary markets.\n"
        f"Below 0.20 = good calibration.</i>"
    )


def format_health(
    uptime: str,
    markets_count: int,
    last_sync: str,
    api_status: dict,
    daily_cost: float,
) -> str:
    """Format a health check message."""
    gamma_ok = "✅" if api_status.get("gamma") else "❌"
    clob_ok = "✅" if api_status.get("clob") else "❌"
    db_ok = "✅" if api_status.get("database") else "❌"

    return (
        f"<b>🏥 Bot Health</b>\n\n"
        f"Uptime: {uptime}\n"
        f"Markets tracked: {markets_count}\n"
        f"Last sync: {last_sync}\n\n"
        f"<b>Services</b>\n"
        f"  Gamma API: {gamma_ok}\n"
        f"  CLOB API: {clob_ok}\n"
        f"  Database: {db_ok}\n\n"
        f"Daily API cost: ${daily_cost:.2f}"
    )


def format_welcome() -> str:
    """Format the /start welcome message."""
    return (
        "<b>🤖 Welcome to Polymarket AI Agent!</b>\n\n"
        "I monitor prediction markets, generate analyst-grade predictions, "
        "and deliver insights right here in Telegram.\n\n"
        "<b>Quick Start:</b>\n"
        "📊 /predict — Get AI predictions for any market\n"
        "🔍 /research — Deep research on any topic\n"
        "📈 /market — Quick market data lookup\n"
        "🔥 /trending — See what's hot right now\n"
        "🔔 /alerts — Set up price movement alerts\n"
        "🎯 /accuracy — See my prediction track record\n\n"
        "Use the buttons below to get started, or type any command!"
    )


def format_help() -> str:
    """Format the /help message."""
    return (
        "<b>📖 Command Reference</b>\n\n"
        "<b>Market Data</b>\n"
        "/market &lt;query&gt; — Quick data lookup\n"
        "/trending — Top markets by volume\n"
        "/categories — Browse by category\n\n"
        "<b>AI Analysis</b>\n"
        "/predict &lt;market&gt; — Consensus prediction\n"
        "/research &lt;topic&gt; — Deep research report\n"
        "/deepdive &lt;market&gt; — Extended analysis\n\n"
        "<b>Alerts &amp; Tracking</b>\n"
        "/alerts — Configure price alerts\n"
        "/myalerts — Manage active alerts\n"
        "/watchlist — Your watched markets\n\n"
        "<b>Performance</b>\n"
        "/accuracy — Brier scores &amp; calibration\n\n"
        "<b>Settings</b>\n"
        "/settings — Notification preferences\n"
        "/health — Bot status &amp; diagnostics\n"
        "/help — This message"
    )


def _format_pct(price: float) -> str:
    """Format a probability price as a readable percentage."""
    pct = price * 100
    if pct >= 1:
        return f"{pct:.0f}%"
    if pct >= 0.1:
        return f"{pct:.1f}%"
    return "<0.1%"


def _format_usd(amount: float) -> str:
    if amount >= 1_000_000:
        return f"${amount / 1_000_000:.1f}M"
    if amount >= 1_000:
        return f"${amount / 1_000:.1f}K"
    return f"${amount:.0f}"
