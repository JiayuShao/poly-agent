"""3-way forecaster consensus → confidence levels.

Runs 3 independent Sonnet forecasters with different perspectives,
combines their estimates, and derives confidence from agreement spread.

Diversity enforcement (MAST):
- base_rate: NO news context, NO market data → pure prior reasoning
- market_signal: market data only, NO news → pure price/volume analysis
- news_driven: full context (news + market data)
- Different temperatures per forecaster
- Devil's Advocate check when spread < 5%
"""

from __future__ import annotations

import asyncio
import json

import structlog

from src.agents.workers.forecaster import Forecaster
from src.storage.database import async_session
from src.storage.orm_models import PredictionRow
from src.storage.repositories import MarketRepo, PredictionRepo

logger = structlog.get_logger()

# Devil's Advocate threshold — when all forecasters agree within this spread,
# run an adversarial challenge to prevent hallucination cascade
DEVILS_ADVOCATE_SPREAD = 0.05


async def _run_devils_advocate(
    question: str,
    consensus_prob: float,
    reasoning_summary: str,
) -> dict | None:
    """Run a Devil's Advocate challenge when forecasters converge too tightly.

    Returns a dict with adjusted_prob and challenge reasoning, or None.
    """
    from src.agents.llm_client import llm

    prompt = (
        f"Three independent forecasters all estimated ~{consensus_prob:.0%} "
        f"for this question:\n\n"
        f'"{question}"\n\n'
        f"Their reasoning:\n{reasoning_summary}\n\n"
        f"Your task: Play Devil's Advocate. Find the STRONGEST counter-argument "
        f"that the forecasters may have missed. Consider:\n"
        f"- What information might they all be anchoring on?\n"
        f"- What base rate or historical precedent contradicts this?\n"
        f"- What tail risks are they ignoring?\n\n"
        f"Output JSON:\n"
        f'{{"challenge": "Your counter-argument", '
        f'"adjustment_direction": "higher|lower|none", '
        f'"suggested_adjustment": 0.XX}}'
    )

    try:
        from config.settings import settings

        result = await llm.chat(
            messages=[{"role": "user", "content": prompt}],
            model=settings.model_haiku,
            system="You are a skeptical analyst who challenges groupthink. Be specific and evidence-based.",
            temperature=0.9,
            max_tokens=1024,
        )
        content = result["content"]
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        parsed = json.loads(content.strip())
        parsed["cost_usd"] = result["cost_usd"]
        return parsed
    except Exception:
        logger.warning("devils_advocate_failed")
        return None


async def run_consensus_prediction(market_id: str) -> PredictionRow | None:
    """Run a full consensus prediction for a market.

    1. Fetch market data
    2. Optionally fetch news context from RAG
    3. Gather enhancement contexts (calibration, temporal, episodic, reflections)
    4. Run 3 independent forecasters in parallel (with diversity enforcement)
    5. Run Devil's Advocate if spread < 5%
    6. Compute consensus, confidence, edge
    7. Apply calibration adjustment if available
    8. Store prediction in DB

    Returns the created PredictionRow, or None on failure.
    """
    # Fetch market data
    async with async_session() as session:
        mkt_repo = MarketRepo(session)
        market = await mkt_repo.get(market_id)

    if not market:
        logger.error("consensus_market_not_found", market_id=market_id)
        return None

    market_data = {
        "yes_price": market.yes_price,
        "no_price": market.no_price,
        "volume_24h": market.volume_24h,
        "liquidity": market.liquidity,
    }

    # Try to get news context from RAG (optional — may not be initialized yet)
    news_context = ""
    try:
        from src.rag.retriever import retrieve_context

        news_context = await retrieve_context(market.question)
    except Exception:
        logger.debug("rag_not_available")

    # === Enhancement contexts (optional — each feature degrades gracefully) ===

    # Calibration feedback (A1) — refresh cache, then get human-readable table
    calibration_context = ""
    try:
        from src.scoring.calibration import async_refresh_calibration_cache, get_calibration_adjustments

        await async_refresh_calibration_cache()
        calibration_context = get_calibration_adjustments()
    except Exception:
        pass

    # Temporal reasoning (B2)
    temporal_context = ""
    try:
        from src.agents.temporal import compute_temporal_context

        temporal_context = compute_temporal_context(market)
    except Exception:
        pass

    # Episodic memory (B1)
    episodic_context = ""
    try:
        from src.memory.episodic import episodic_memory

        episodes = await episodic_memory.recall_similar(market.question, top_k=3)
        if episodes:
            episodic_context = "\n".join(
                f"- [{ep['outcome']}] {ep['question']}: {ep['lesson']}"
                for ep in episodes
            )
    except Exception:
        pass

    # Reflection context (A2)
    reflection_context = ""
    try:
        from src.storage.repositories import ReflectionRepo

        async with async_session() as session:
            ref_repo = ReflectionRepo(session)
            reflections = await ref_repo.get_similar(market.question, limit=3)
            if reflections:
                reflection_context = "\n".join(
                    f"- {r.lesson}" for r in reflections
                )
    except Exception:
        pass

    # === Run 3 forecasters with DIVERSITY ENFORCEMENT ===
    # Different temperatures + different information diets
    forecasters = [
        Forecaster("base_rate", temperature=0.5),
        Forecaster("news_driven", temperature=0.7),
        Forecaster("market_signal", temperature=0.4),
    ]

    # Diversity: each forecaster gets DIFFERENT context
    forecast_kwargs = [
        # base_rate: NO news, NO market data — pure reference class reasoning
        {
            "market_data": None,
            "news_context": "",
            "calibration_context": calibration_context,
            "temporal_context": temporal_context,
            "episodic_context": episodic_context,
            "reflection_context": reflection_context,
        },
        # news_driven: full news + market data
        {
            "market_data": market_data,
            "news_context": news_context,
            "calibration_context": calibration_context,
            "temporal_context": temporal_context,
            "episodic_context": episodic_context,
            "reflection_context": reflection_context,
        },
        # market_signal: market data only, NO news — pure price/volume analysis
        {
            "market_data": market_data,
            "news_context": "",
            "calibration_context": calibration_context,
            "temporal_context": temporal_context,
            "episodic_context": "",
            "reflection_context": "",
        },
    ]

    results = await asyncio.gather(
        *[
            f.forecast(market.question, **kwargs)
            for f, kwargs in zip(forecasters, forecast_kwargs)
        ],
        return_exceptions=True,
    )

    # Filter out failures
    valid_results = []
    for r in results:
        if isinstance(r, Exception):
            logger.warning("forecaster_failed", error=str(r))
        elif isinstance(r, dict) and "probability" in r:
            valid_results.append(r)

    if not valid_results:
        logger.error("all_forecasters_failed", market_id=market_id)
        return None

    # Compute consensus — use performance-weighted average if available (B4)
    probabilities = [r["probability"] for r in valid_results]
    weights = None
    try:
        from src.storage.repositories import ForecasterScoreRepo

        async with async_session() as session:
            fs_repo = ForecasterScoreRepo(session)
            category = getattr(market, "category", "")
            weight_map = await fs_repo.get_optimal_weights(category)
            weights = [
                weight_map.get(r.get("perspective", ""), 1 / 3)
                for r in valid_results
            ]
            # Normalize weights to sum to 1
            w_total = sum(weights)
            if w_total > 0:
                weights = [w / w_total for w in weights]

        logger.debug("forecaster_weights", weights=weights)
    except Exception:
        weights = None

    if weights and len(weights) == len(probabilities):
        consensus_prob = sum(p * w for p, w in zip(probabilities, weights))
    else:
        consensus_prob = sum(probabilities) / len(probabilities)

    # Confidence from spread
    spread = max(probabilities) - min(probabilities)

    # Build reasoning summary (needed for Devil's Advocate)
    reasoning_parts = []
    for r in valid_results:
        reasoning_parts.append(
            f"[{r.get('perspective', 'unknown')}] "
            f"P={r['probability']:.2f}: {r.get('reasoning', '')[:200]}"
        )
    reasoning = "\n\n".join(reasoning_parts)

    # === Devil's Advocate check when spread < 5% ===
    total_cost = sum(r.get("cost_usd", 0) for r in valid_results)
    devils_advocate_note = ""

    if spread < DEVILS_ADVOCATE_SPREAD and len(valid_results) >= 3:
        logger.info(
            "devils_advocate_triggered",
            spread=f"{spread:.3f}",
            consensus=f"{consensus_prob:.2f}",
        )
        da_result = await _run_devils_advocate(
            market.question, consensus_prob, reasoning
        )
        if da_result and da_result.get("adjustment_direction") != "none":
            adjustment = da_result.get("suggested_adjustment", 0)
            # Cap Devil's Advocate adjustment at ±5%
            adjustment = max(-0.05, min(0.05, adjustment))
            if da_result["adjustment_direction"] == "lower":
                adjustment = -abs(adjustment)
            else:
                adjustment = abs(adjustment)
            consensus_prob = max(0.01, min(0.99, consensus_prob + adjustment))
            devils_advocate_note = (
                f"\n\n[Devil's Advocate] {da_result.get('challenge', '')[:200]}"
                f" → adjustment: {adjustment:+.2f}"
            )
            total_cost += da_result.get("cost_usd", 0)

    # Determine confidence after potential DA adjustment
    if spread < 0.10:
        confidence = "HIGH"
    elif spread < 0.25:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    # === Calibration post-hoc adjustment (A1) ===
    try:
        from src.scoring.calibration import apply_calibration_adjustment

        adjusted = apply_calibration_adjustment(consensus_prob)
        if adjusted is not None:
            logger.debug(
                "calibration_adjusted",
                raw=f"{consensus_prob:.3f}",
                adjusted=f"{adjusted:.3f}",
            )
            consensus_prob = adjusted
    except Exception:
        pass

    # Edge = our estimate - market price
    edge = consensus_prob - market.yes_price

    # Collect key factors and sources from all forecasters
    all_factors = []
    all_sources = []
    for r in valid_results:
        all_factors.extend(r.get("key_factors", []))
        all_sources.extend(r.get("sources_used", []))
    # Deduplicate
    unique_factors = list(dict.fromkeys(all_factors))[:10]
    unique_sources = list(dict.fromkeys(all_sources))[:10]

    reasoning += devils_advocate_note

    # Store prediction
    async with async_session() as session:
        pred_repo = PredictionRepo(session)
        prediction = await pred_repo.create(
            market_id=market_id,
            predicted_prob=consensus_prob,
            market_price_at_prediction=market.yes_price,
            edge=edge,
            confidence=confidence,
            reasoning=reasoning,
            key_factors=json.dumps(unique_factors),
            sources=json.dumps(unique_sources),
            forecaster_estimates=json.dumps(probabilities),
            model_used="consensus_3x_sonnet",
            cost_usd=total_cost,
        )
        await session.commit()

        # Refresh to get the ID
        await session.refresh(prediction)

    logger.info(
        "consensus_prediction",
        market_id=market_id,
        prob=f"{consensus_prob:.2f}",
        confidence=confidence,
        edge=f"{edge:+.2f}",
        spread=f"{spread:.3f}",
        cost=f"${total_cost:.4f}",
    )

    return prediction
