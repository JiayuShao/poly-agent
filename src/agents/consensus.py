"""3-way forecaster consensus with meta-evaluation.

Runs 3 independent Sonnet forecasters with different perspectives,
evaluates reasoning quality via meta-evaluator, and derives
confidence from agreement spread.

Diversity enforcement (MAST):
- base_rate: NO news context, NO market data -> pure prior reasoning
- market_signal: market data only, NO news -> pure price/volume analysis
- news_driven: full context (news + market data)
- Different temperatures per forecaster
- Devil's Advocate check when spread < 5%
- Agentic search: each forecaster can independently search for evidence

Intelligence enhancements:
- Meta-evaluator: scores reasoning quality (Free-MAD inspired)
- Advanced calibration: temperature scaling + extremity correction
- Foreknowledge detection: flags potentially contaminated predictions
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

# Devil's Advocate threshold -- when all forecasters agree within this spread,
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


async def _check_foreknowledge(market) -> dict | None:
    """Check if market resolution date falls before model training cutoff.

    Returns a dict with warning info if foreknowledge is detected, else None.
    """
    try:
        from src.agents.temporal import check_foreknowledge_bias

        return check_foreknowledge_bias(market)
    except (ImportError, ValueError) as e:
        logger.warning("foreknowledge_check_failed", error=str(e))
        return None


async def run_consensus_prediction(
    market_id: str,
    agentic_search: bool = True,
) -> PredictionRow | None:
    """Run a full consensus prediction for a market.

    1. Fetch market data
    2. Check for foreknowledge bias
    3. Optionally fetch news context from RAG (seed context)
    4. Gather enhancement contexts (calibration, temporal, episodic, reflections)
    5. Run 3 independent forecasters in parallel (with agentic search + diversity)
    6. Run meta-evaluator to score reasoning quality
    7. Run Devil's Advocate if spread < 5%
    8. Apply advanced calibration adjustment
    9. Store prediction in DB

    Args:
        market_id: The market condition_id to predict.
        agentic_search: If True, forecasters can autonomously search for evidence.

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

    # === Foreknowledge detection ===
    foreknowledge_warning = ""
    foreknowledge_info = await _check_foreknowledge(market)
    if foreknowledge_info and foreknowledge_info.get("is_contaminated"):
        foreknowledge_warning = (
            f"\n\n[FOREKNOWLEDGE WARNING] {foreknowledge_info['warning']}"
        )
        logger.warning(
            "foreknowledge_detected",
            market_id=market_id,
            end_date=foreknowledge_info.get("end_date"),
        )

    # Try to get news context from RAG (seed context for non-agentic mode,
    # or initial context for agentic mode)
    news_context = ""
    try:
        from src.rag.retriever import retrieve_context

        news_context = await retrieve_context(market.question)
    except (ImportError, RuntimeError) as e:
        logger.warning("rag_not_available", error=str(e))

    # === Enhancement contexts (optional -- each feature degrades gracefully) ===

    # Calibration feedback (A1) -- refresh cache, then get human-readable table
    calibration_context = ""
    try:
        from src.scoring.calibration import async_refresh_calibration_cache, get_calibration_adjustments

        await async_refresh_calibration_cache()
        calibration_context = get_calibration_adjustments()
    except (ImportError, RuntimeError) as e:
        logger.warning("calibration_context_unavailable", error=str(e))

    # Temporal reasoning (B2)
    temporal_context = ""
    try:
        from src.agents.temporal import compute_temporal_context

        temporal_context = compute_temporal_context(market)
    except (ImportError, ValueError) as e:
        logger.warning("temporal_context_unavailable", error=str(e))

    # Episodic memory with knowledge graph (B1 + A-MEM)
    episodic_context = ""
    try:
        from src.memory.episodic import episodic_memory

        episodes = await episodic_memory.recall_similar(
            market.question, top_k=3, multi_hop=True
        )
        if episodes:
            direct = [ep for ep in episodes if ep.get("source", "").startswith("direct")]
            linked = [ep for ep in episodes if ep.get("source", "").startswith("linked")]

            parts = []
            if direct:
                parts.append("Similar past predictions:")
                parts.extend(
                    f"- [{ep['outcome']}] {ep['question']}: {ep['lesson']}"
                    for ep in direct
                )
            if linked:
                parts.append("Cross-linked insights (via knowledge graph):")
                parts.extend(
                    f"- [{ep['outcome']}] {ep['question']}: {ep['lesson']}"
                    for ep in linked
                )
            episodic_context = "\n".join(parts)
    except (ImportError, KeyError) as e:
        logger.warning("episodic_context_unavailable", error=str(e))

    # Cross-market insights from knowledge graph
    try:
        from src.memory.knowledge_graph import infer_tags, knowledge_graph

        category = getattr(market, "category", "")
        market_tags = infer_tags(market.question, category=category)
        cross_insights = await knowledge_graph.get_cross_market_insights(
            category=category, tags=market_tags, limit=3
        )
        if cross_insights:
            cross_parts = ["Cross-market patterns:"]
            cross_parts.extend(
                f"- [{ins['outcome']}] {ins['question']}: {ins['lesson']}"
                for ins in cross_insights
            )
            episodic_context += "\n" + "\n".join(cross_parts) if episodic_context else "\n".join(cross_parts)
    except (ImportError, KeyError) as e:
        logger.warning("cross_market_insights_unavailable", error=str(e))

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
    except (ImportError, Exception) as e:
        logger.warning("reflection_context_unavailable", error=str(e))

    # Market correlation context (Tier 3)
    correlation_context = ""
    try:
        from src.scoring.correlation import format_correlation_context, get_cached_correlations

        correlations = await get_cached_correlations(market_id, limit=3)
        correlation_context = format_correlation_context(correlations)
    except (ImportError, Exception) as e:
        logger.warning("correlation_context_unavailable", error=str(e))

    # === Run 3 forecasters with DIVERSITY ENFORCEMENT ===
    # Different temperatures + different information diets
    forecasters = [
        Forecaster("base_rate", temperature=0.5),
        Forecaster("news_driven", temperature=0.7),
        Forecaster("market_signal", temperature=0.4),
    ]

    # Diversity: each forecaster gets DIFFERENT context
    # In agentic mode, seed context is minimal; forecasters search independently
    forecast_kwargs = [
        # base_rate: NO news, NO market data -- pure reference class reasoning
        {
            "market_data": None,
            "news_context": "",
            "calibration_context": calibration_context,
            "temporal_context": temporal_context,
            "episodic_context": episodic_context,
            "reflection_context": reflection_context,
            "agentic_search": agentic_search,
        },
        # news_driven: full news + market data
        {
            "market_data": market_data,
            "news_context": news_context,
            "calibration_context": calibration_context,
            "temporal_context": temporal_context,
            "episodic_context": episodic_context,
            "reflection_context": reflection_context,
            "agentic_search": agentic_search,
        },
        # market_signal: market data only, NO news -- pure price/volume analysis
        {
            "market_data": market_data,
            "news_context": "",
            "calibration_context": calibration_context,
            "temporal_context": temporal_context,
            "episodic_context": "",
            "reflection_context": correlation_context,  # correlations as market signal context
            "agentic_search": agentic_search,
        },
    ]

    # Run difficulty estimation in parallel with forecasters
    async def _estimate_difficulty():
        try:
            from src.agents.workers.difficulty_estimator import estimate_difficulty

            return await estimate_difficulty(
                market.question,
                category=getattr(market, "category", ""),
                market_data=market_data,
            )
        except (ImportError, Exception) as e:
            logger.warning("difficulty_estimation_unavailable", error=str(e))
            return None

    results = await asyncio.gather(
        *[
            f.forecast(market.question, **kwargs)
            for f, kwargs in zip(forecasters, forecast_kwargs)
        ],
        _estimate_difficulty(),
        return_exceptions=True,
    )

    # Separate difficulty result from forecaster results
    difficulty_result = results[-1] if not isinstance(results[-1], Exception) else None
    results = results[:-1]

    # Filter out failures and parse-failed forecasters
    valid_results = []
    failed_results = []
    for r in results:
        if isinstance(r, Exception):
            logger.warning("forecaster_failed", error=str(r))
        elif isinstance(r, dict) and "probability" in r:
            if r.get("parse_failed"):
                # JSON parse failed — don't include 0.5 default in consensus
                logger.warning(
                    "forecaster_excluded_parse_failure",
                    perspective=r.get("perspective"),
                )
                failed_results.append(r)
            else:
                valid_results.append(r)

    # If all forecasters failed to parse, use them anyway as last resort
    if not valid_results and failed_results:
        logger.warning("all_forecasters_parse_failed_using_fallback", market_id=market_id)
        valid_results = failed_results

    if not valid_results:
        logger.error("all_forecasters_failed", market_id=market_id)
        return None

    # === Meta-evaluation: score reasoning quality (Free-MAD inspired) ===
    probabilities = [r["probability"] for r in valid_results]
    meta_result = None
    meta_weights = None
    meta_eval_note = ""
    try:
        from src.agents.workers.meta_evaluator import evaluate_reasoning_quality

        meta_result = await evaluate_reasoning_quality(
            market.question, valid_results
        )
        if meta_result:
            meta_weights = meta_result.get("weights")
            meta_eval_note = meta_result.get("evaluation_summary", "")
            logger.debug(
                "meta_evaluation_complete",
                weights=meta_weights,
                summary=meta_eval_note[:100],
            )
    except Exception:
        logger.warning("meta_evaluation_unavailable")

    # Compute consensus -- priority: meta-evaluator > performance weights > equal
    weights = None

    # First try meta-evaluator weights
    if meta_weights and len(meta_weights) == len(probabilities):
        weights = meta_weights
        weight_source = "meta_evaluator"
    else:
        # Fall back to performance-weighted average (B4)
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
                w_total = sum(weights)
                if w_total > 0:
                    weights = [w / w_total for w in weights]
                weight_source = "performance"
            logger.debug("forecaster_weights", weights=weights, source=weight_source)
        except (ImportError, Exception) as e:
            logger.warning("performance_weights_unavailable", error=str(e))
            weights = None
            weight_source = "equal"

    if weights and len(weights) == len(probabilities):
        consensus_prob = sum(p * w for p, w in zip(probabilities, weights))
    else:
        consensus_prob = sum(probabilities) / len(probabilities)
        weight_source = "equal"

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
    if meta_weights:
        total_cost += meta_result.get("cost_usd", 0)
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
            # Cap Devil's Advocate adjustment at +/-5%
            adjustment = max(-0.05, min(0.05, adjustment))
            if da_result["adjustment_direction"] == "lower":
                adjustment = -abs(adjustment)
            else:
                adjustment = abs(adjustment)
            consensus_prob = max(0.01, min(0.99, consensus_prob + adjustment))
            devils_advocate_note = (
                f"\n\n[Devil's Advocate] {da_result.get('challenge', '')[:200]}"
                f" -> adjustment: {adjustment:+.2f}"
            )
            total_cost += da_result.get("cost_usd", 0)

    # Determine confidence after potential DA adjustment
    if spread < 0.10:
        confidence = "HIGH"
    elif spread < 0.25:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    # === Advanced calibration post-hoc adjustment ===
    try:
        from src.scoring.calibration import apply_calibration_adjustment

        category = getattr(market, "category", "")
        adjusted = apply_calibration_adjustment(consensus_prob, category=category)
        if adjusted is not None:
            logger.debug(
                "calibration_adjusted",
                raw=f"{consensus_prob:.3f}",
                adjusted=f"{adjusted:.3f}",
            )
            consensus_prob = adjusted
    except (ImportError, ValueError) as e:
        logger.warning("calibration_adjustment_failed", error=str(e))

    # === Difficulty-based adjustment ===
    difficulty_note = ""
    if difficulty_result and isinstance(difficulty_result, dict):
        try:
            from src.agents.workers.difficulty_estimator import apply_difficulty_adjustment

            difficulty = difficulty_result.get("overall_difficulty", "moderate")
            if difficulty in ("hard", "very_hard"):
                pre_adjust = consensus_prob
                consensus_prob = apply_difficulty_adjustment(consensus_prob, difficulty_result)
                difficulty_note = (
                    f"\n\n[Difficulty: {difficulty}] {difficulty_result.get('brief_reasoning', '')}"
                )
                if difficulty_result.get("confidence_recommendation") == "very_cautious":
                    confidence = "LOW"
                elif difficulty_result.get("confidence_recommendation") == "cautious" and confidence == "HIGH":
                    confidence = "MEDIUM"
                logger.debug(
                    "difficulty_adjustment",
                    difficulty=difficulty,
                    pre=f"{pre_adjust:.3f}",
                    post=f"{consensus_prob:.3f}",
                )
            total_cost += difficulty_result.get("cost_usd", 0)
        except (ImportError, ValueError, KeyError) as e:
            logger.warning("difficulty_adjustment_failed", error=str(e))

    # === Foreknowledge discount ===
    if foreknowledge_info and foreknowledge_info.get("is_contaminated"):
        discount = foreknowledge_info.get("confidence_discount", 0)
        if discount > 0:
            # Pull toward 50% by the discount factor
            consensus_prob = consensus_prob + discount * (0.5 - consensus_prob)
            confidence = "LOW"  # Force low confidence for potentially contaminated
            logger.info(
                "foreknowledge_discount_applied",
                discount=discount,
                adjusted_prob=f"{consensus_prob:.3f}",
            )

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

    reasoning += devils_advocate_note + foreknowledge_warning + difficulty_note
    if meta_eval_note:
        reasoning += f"\n\n[Meta-Evaluation] {meta_eval_note}"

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
            model_used=f"consensus_3x_sonnet_{weight_source}",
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
        weight_source=weight_source,
        agentic=agentic_search,
    )

    return prediction
