"""Prediction resolution and scoring tracker.

Checks for resolved markets and computes Brier scores.
"""

from __future__ import annotations

import structlog

from config.settings import settings
from src.polymarket.gamma_client import GammaClient
from src.scoring.brier import brier_score
from src.storage.database import async_session
from src.storage.repositories import MarketRepo, PredictionRepo

logger = structlog.get_logger()


async def resolve_and_score() -> int:
    """Check for resolved markets and score outstanding predictions.

    Returns number of predictions scored.
    """
    scored = 0
    gamma = GammaClient(settings.gamma_api_url)

    try:
        async with async_session() as session:
            pred_repo = PredictionRepo(session)
            mkt_repo = MarketRepo(session)

            # Get all unresolved predictions
            unresolved = await pred_repo.get_unresolved()

            for prediction in unresolved:
                # Check if market has resolved
                market = await mkt_repo.get(prediction.market_id)
                if not market:
                    continue

                if not market.resolved:
                    # Re-fetch from API to check resolution
                    fresh = await gamma.get_market(prediction.market_id)
                    if fresh and fresh.resolved:
                        # Update local market data
                        await mkt_repo.upsert(fresh)
                        market = await mkt_repo.get(prediction.market_id)
                    else:
                        continue

                # Market is resolved — determine outcome
                import json
                tokens = json.loads(market.tokens_json) if market.tokens_json else []
                outcome = 0  # Default NO
                for t in tokens:
                    if isinstance(t, dict) and t.get("outcome", "").lower() == "yes" and t.get("winner"):
                        outcome = 1
                        break

                # Compute Brier score
                score = brier_score(prediction.predicted_prob, outcome)

                # Record score
                await pred_repo.mark_resolved(prediction.id, score, outcome)
                scored += 1

                logger.info(
                    "prediction_scored",
                    prediction_id=prediction.id,
                    market_id=prediction.market_id,
                    predicted=prediction.predicted_prob,
                    outcome=outcome,
                    brier=score,
                )

                # Generate post-resolution reflection (async, non-blocking)
                reflection_lesson = ""
                try:
                    from src.scoring.reflection import generate_reflection

                    ref_result = await generate_reflection(
                        prediction_id=prediction.id,
                        question=market.question,
                        predicted_prob=prediction.predicted_prob,
                        outcome=outcome,
                        brier_score=score,
                        reasoning=prediction.reasoning,
                        category=getattr(market, "category", ""),
                    )
                    if ref_result:
                        reflection_lesson = ref_result.get("lesson", "")
                except Exception:
                    logger.debug("reflection_skipped", prediction_id=prediction.id)

                # Store episode for episodic memory (B1)
                try:
                    from src.memory.episodic import episodic_memory

                    await episodic_memory.store_episode(
                        prediction_id=prediction.id,
                        question=market.question,
                        predicted_prob=prediction.predicted_prob,
                        outcome=outcome,
                        brier_score=score,
                        lesson=reflection_lesson,
                        category=getattr(market, "category", ""),
                    )
                except Exception:
                    logger.debug("episode_store_skipped", prediction_id=prediction.id)

                # Score individual forecasters (B4)
                try:
                    import json as _json
                    from src.storage.repositories import ForecasterScoreRepo

                    estimates = _json.loads(prediction.forecaster_estimates or "[]")
                    perspectives = ["base_rate", "news_driven", "market_signal"]
                    fs_repo = ForecasterScoreRepo(session)
                    for est, persp in zip(estimates, perspectives):
                        fs_brier = (est - outcome) ** 2
                        await fs_repo.create(
                            prediction_id=prediction.id,
                            perspective=persp,
                            estimated_prob=est,
                            outcome=outcome,
                            brier_score=fs_brier,
                            category=getattr(market, "category", ""),
                        )
                except Exception:
                    logger.debug("forecaster_scoring_skipped", prediction_id=prediction.id)

            await session.commit()
    finally:
        await gamma.close()

    logger.info("scoring_complete", scored=scored)
    return scored
