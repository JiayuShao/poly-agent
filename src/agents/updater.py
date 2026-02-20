"""Incremental prediction updater — cheap single-model update checks.

Instead of running the full 3-forecaster consensus pipeline (~$0.05-0.10),
this module uses a single Sonnet call to decide:
- MAINTAIN: No change needed, keep current prediction
- ADJUST: Apply a delta to the current prediction
- RECALCULATE: Trigger full consensus re-run

Expected cost: ~$0.01 per update check (70% reduction vs full pipeline).
"""

from __future__ import annotations

import json

import structlog

from config.settings import settings
from src.agents.llm_client import llm
from src.storage.database import async_session
from src.storage.orm_models import PredictionRow
from src.storage.repositories import MarketRepo, PredictionRepo

logger = structlog.get_logger()


async def check_for_update(market_id: str) -> dict:
    """Check if an existing prediction needs updating.

    Returns:
        dict with keys:
        - action: "MAINTAIN" | "ADJUST" | "RECALCULATE"
        - delta: float (only if ADJUST)
        - reason: str
        - cost_usd: float
    """
    # Get latest prediction and current market state
    async with async_session() as session:
        pred_repo = PredictionRepo(session)
        mkt_repo = MarketRepo(session)

        predictions = await pred_repo.get_for_market(market_id, limit=1)
        market = await mkt_repo.get(market_id)

    if not predictions or not market:
        return {"action": "RECALCULATE", "reason": "no_existing_prediction", "cost_usd": 0}

    prediction = predictions[0]

    # Quick check: if market price hasn't moved much, likely MAINTAIN
    price_change = abs(market.yes_price - prediction.market_price_at_prediction)
    if price_change < 0.02:
        return {
            "action": "MAINTAIN",
            "reason": "price_stable",
            "cost_usd": 0,
        }

    # Get latest news context
    news_context = ""
    try:
        from src.rag.retriever import retrieve_context
        news_context = await retrieve_context(market.question)
    except Exception:
        pass

    prompt = (
        f"You are reviewing an existing prediction to decide if it needs updating.\n\n"
        f"Market: {market.question}\n"
        f"Previous prediction: {prediction.predicted_prob:.0%} YES "
        f"(made when market was at {prediction.market_price_at_prediction:.0%})\n"
        f"Current market price: {market.yes_price:.0%}\n"
        f"Our edge was: {prediction.edge:+.0%}\n"
        f"Confidence: {prediction.confidence}\n\n"
        f"Previous reasoning:\n{prediction.reasoning[:500]}\n\n"
    )

    if news_context:
        prompt += f"Latest news:\n{news_context[:500]}\n\n"

    prompt += (
        f"Based on the market movement and any new information, decide:\n"
        f"1. MAINTAIN — prediction is still valid, no update needed\n"
        f"2. ADJUST — apply a small delta (±1-10%) to current prediction\n"
        f"3. RECALCULATE — significant new info requires full re-analysis\n\n"
        f"Output JSON:\n"
        f'{{"action": "MAINTAIN|ADJUST|RECALCULATE", '
        f'"delta": 0.0, '
        f'"new_probability": 0.XX, '
        f'"reason": "Brief explanation"}}'
    )

    result = await llm.chat(
        messages=[{"role": "user", "content": prompt}],
        model=settings.model_sonnet,
        system=(
            "You are a prediction market analyst reviewing existing predictions. "
            "Be conservative — only ADJUST if there's a clear reason. "
            "RECALCULATE only if fundamentally new information has emerged."
        ),
        temperature=0.3,
        max_tokens=512,
    )

    try:
        content = result["content"]
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        parsed = json.loads(content.strip())
        parsed["cost_usd"] = result["cost_usd"]
        return parsed
    except (json.JSONDecodeError, IndexError):
        return {
            "action": "MAINTAIN",
            "reason": "parse_failed",
            "cost_usd": result["cost_usd"],
        }


async def apply_delta(market_id: str, delta: float, reason: str, cost_usd: float) -> PredictionRow | None:
    """Apply a delta adjustment to the latest prediction, creating a new linked prediction.

    Args:
        market_id: Market condition ID
        delta: Probability adjustment (e.g., +0.05 or -0.03)
        reason: Why the adjustment was made
        cost_usd: Cost of the update check

    Returns:
        New PredictionRow, or None on failure.
    """
    async with async_session() as session:
        pred_repo = PredictionRepo(session)
        mkt_repo = MarketRepo(session)

        predictions = await pred_repo.get_for_market(market_id, limit=1)
        market = await mkt_repo.get(market_id)

        if not predictions or not market:
            return None

        parent = predictions[0]
        new_prob = max(0.01, min(0.99, parent.predicted_prob + delta))
        edge = new_prob - market.yes_price

        prediction = await pred_repo.create(
            market_id=market_id,
            predicted_prob=new_prob,
            market_price_at_prediction=market.yes_price,
            edge=edge,
            confidence=parent.confidence,
            reasoning=f"[UPDATE from {parent.predicted_prob:.0%}] {reason}",
            key_factors=parent.key_factors,
            sources=parent.sources,
            forecaster_estimates=parent.forecaster_estimates,
            model_used="incremental_update",
            cost_usd=cost_usd,
            parent_prediction_id=parent.id,
        )
        await session.commit()
        await session.refresh(prediction)

    logger.info(
        "prediction_updated",
        market_id=market_id,
        old_prob=f"{parent.predicted_prob:.2f}",
        new_prob=f"{new_prob:.2f}",
        delta=f"{delta:+.2f}",
    )

    return prediction


async def update_prediction(market_id: str) -> PredictionRow | None:
    """Full update flow: check → decide → apply.

    Returns new prediction if ADJUST, None if MAINTAIN, or triggers
    full consensus if RECALCULATE.
    """
    result = await check_for_update(market_id)
    action = result.get("action", "MAINTAIN")

    if action == "MAINTAIN":
        logger.debug("prediction_maintained", market_id=market_id, reason=result.get("reason"))
        return None
    elif action == "ADJUST":
        delta = result.get("delta", 0)
        if abs(delta) < 0.005:
            return None
        return await apply_delta(
            market_id, delta, result.get("reason", ""), result.get("cost_usd", 0)
        )
    elif action == "RECALCULATE":
        logger.info("recalculation_triggered", market_id=market_id, reason=result.get("reason"))
        from src.agents.consensus import run_consensus_prediction
        return await run_consensus_prediction(market_id)
    else:
        return None
