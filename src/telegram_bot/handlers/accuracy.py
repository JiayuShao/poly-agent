"""/accuracy command — Brier score + calibration chart."""

from __future__ import annotations

import structlog
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import CallbackQueryHandler, CommandHandler, ContextTypes

from src.scoring.calibration import compute_calibration_buckets, generate_calibration_chart
from src.storage.database import async_session
from src.storage.repositories import PredictionRepo
from src.telegram_bot.formatters import format_accuracy_report
from src.telegram_bot.keyboards import accuracy_period_keyboard

logger = structlog.get_logger()


async def accuracy_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /accuracy — show prediction accuracy with chart."""
    await show_accuracy(update, context)


async def show_accuracy(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    days: int | None = None,
) -> None:
    """Show accuracy report, optionally filtered by period."""
    async with async_session() as session:
        repo = PredictionRepo(session)

        scores_7d = await repo.get_scores(days=7)
        scores_30d = await repo.get_scores(days=30)
        scores_all = await repo.get_scores()
        unresolved = await repo.get_unresolved()

    brier_7d = _avg_brier(scores_7d) if scores_7d else None
    brier_30d = _avg_brier(scores_30d) if scores_30d else None
    brier_all = _avg_brier(scores_all) if scores_all else None

    total_predictions = len(scores_all) + len(unresolved)
    total_scored = len(scores_all)

    text = format_accuracy_report(brier_7d, brier_30d, brier_all, total_predictions, total_scored)

    # Generate calibration chart from actual predicted probabilities
    chart_buf = None
    async with async_session() as session:
        repo = PredictionRepo(session)
        scored_pairs = await repo.get_scored_predictions()
    if scored_pairs:
        buckets = compute_calibration_buckets(scored_pairs)
        chart_buf = generate_calibration_chart(buckets)

    if update.callback_query:
        if chart_buf:
            await update.callback_query.message.reply_photo(
                photo=chart_buf,
                caption=text,
                parse_mode=ParseMode.HTML,
                reply_markup=accuracy_period_keyboard(),
            )
            await update.callback_query.delete_message()
        else:
            await update.callback_query.edit_message_text(
                text,
                parse_mode=ParseMode.HTML,
                reply_markup=accuracy_period_keyboard(),
            )
    elif update.message:
        if chart_buf:
            await update.message.reply_photo(
                photo=chart_buf,
                caption=text,
                parse_mode=ParseMode.HTML,
                reply_markup=accuracy_period_keyboard(),
            )
        else:
            await update.message.reply_text(
                text,
                parse_mode=ParseMode.HTML,
                reply_markup=accuracy_period_keyboard(),
            )


async def accuracy_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle accuracy period toggle."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()

    period = query.data.split(":")[1]
    days = int(period) if period != "all" else None
    await show_accuracy(update, context, days=days)


def _avg_brier(scores) -> float:
    if not scores:
        return 0.0
    return sum(s.brier_score for s in scores) / len(scores)


def get_handlers() -> list:
    """Return handlers for accuracy commands."""
    return [
        CommandHandler("accuracy", accuracy_command),
        CallbackQueryHandler(accuracy_callback, pattern=r"^accuracy:"),
    ]
