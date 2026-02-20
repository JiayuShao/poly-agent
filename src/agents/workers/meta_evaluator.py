"""Meta-evaluator: scores forecaster reasoning quality.

Inspired by Free-MAD (ICLR 2026) -- instead of simple weighted averaging,
evaluate the quality of each forecaster's reasoning trajectory to produce
quality-weighted consensus.

Key scoring dimensions:
- Evidence quality: Are claims supported by specific data/sources?
- Logical coherence: Does the reasoning follow logically?
- Base rate awareness: Does the forecaster ground in reference classes?
- Counter-argument consideration: Are opposing views addressed?
- Anti-conformity: Penalize forecasters that anchor to obvious priors
  without independent reasoning
"""

from __future__ import annotations

import json

import structlog

from config.settings import settings
from src.agents.llm_client import llm

logger = structlog.get_logger()

META_EVALUATOR_PROMPT = """You are a meta-evaluator assessing the quality of probability forecasts.

You will receive a market question and multiple independent forecaster outputs. Your job is to evaluate each forecaster's REASONING QUALITY (not whether you agree with their probability).

Score each forecaster on these dimensions (1-10 scale):
1. **Evidence Quality**: Are claims backed by specific data, sources, or facts? (vs. vague assertions)
2. **Logical Coherence**: Does the reasoning chain follow logically? Are there contradictions?
3. **Base Rate Awareness**: Does the forecaster ground their estimate in historical frequencies or reference classes?
4. **Counter-Arguments**: Does the forecaster consider what could go wrong with their estimate?
5. **Independence**: Does the reasoning show original analysis, or does it just anchor to the market price or obvious priors without adding value?

IMPORTANT anti-conformity rule: If a forecaster simply says "the market is at X% so my estimate is ~X%", give LOW scores for Independence and Evidence Quality. We want forecasters who bring NEW information or analysis.

Output valid JSON:
{
  "evaluations": [
    {
      "perspective": "base_rate|news_driven|market_signal",
      "evidence_quality": 7,
      "logical_coherence": 8,
      "base_rate_awareness": 9,
      "counter_arguments": 6,
      "independence": 8,
      "overall_score": 7.6,
      "brief_assessment": "Strong base rate analysis but weak on counter-arguments"
    }
  ],
  "evaluation_summary": "Brief overall assessment of forecast quality and agreement patterns",
  "recommended_weights": [0.35, 0.40, 0.25]
}

The recommended_weights should sum to 1.0 and reflect the quality of each forecaster's reasoning. Higher-quality reasoning should get more weight."""


async def evaluate_reasoning_quality(
    question: str,
    forecaster_results: list[dict],
) -> dict | None:
    """Evaluate the reasoning quality of each forecaster's output.

    Uses Haiku for cost efficiency -- meta-evaluation doesn't need
    frontier-level reasoning.

    Args:
        question: The market question being forecasted.
        forecaster_results: List of forecaster output dicts with
            probability, reasoning, key_factors, perspective.

    Returns:
        dict with weights (list[float]), evaluation_summary (str),
        evaluations (list[dict]), cost_usd (float). Or None on failure.
    """
    if len(forecaster_results) < 2:
        return None

    # Build the evaluation prompt
    forecaster_descriptions = []
    for i, r in enumerate(forecaster_results):
        perspective = r.get("perspective", f"forecaster_{i}")
        prob = r.get("probability", 0.5)
        reasoning = r.get("reasoning", "No reasoning provided")[:500]
        factors = r.get("key_factors", [])
        confidence = r.get("confidence_note", "")

        forecaster_descriptions.append(
            f"--- Forecaster [{perspective}] ---\n"
            f"Probability: {prob:.2f}\n"
            f"Reasoning: {reasoning}\n"
            f"Key factors: {', '.join(factors[:5]) if factors else 'None listed'}\n"
            f"Confidence note: {confidence}\n"
        )

    prompt = (
        f'Market question: "{question}"\n\n'
        f"Forecaster outputs to evaluate:\n\n"
        + "\n".join(forecaster_descriptions)
        + "\n\nEvaluate the reasoning quality of each forecaster. "
        "Output valid JSON as specified in your instructions."
    )

    try:
        result = await llm.chat(
            messages=[{"role": "user", "content": prompt}],
            model=settings.model_haiku,
            system=META_EVALUATOR_PROMPT,
            temperature=0.3,
            max_tokens=2048,
        )

        content = result["content"]
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        parsed = json.loads(content.strip())

        # Extract and validate weights
        weights = parsed.get("recommended_weights", [])
        if len(weights) != len(forecaster_results):
            # Fall back to equal weights if meta-evaluator returns wrong count
            weights = [1.0 / len(forecaster_results)] * len(forecaster_results)

        # Normalize weights
        w_total = sum(weights)
        if w_total > 0:
            weights = [w / w_total for w in weights]
        else:
            weights = [1.0 / len(forecaster_results)] * len(forecaster_results)

        return {
            "weights": weights,
            "evaluations": parsed.get("evaluations", []),
            "evaluation_summary": parsed.get("evaluation_summary", ""),
            "cost_usd": result["cost_usd"],
        }

    except (json.JSONDecodeError, KeyError, IndexError) as e:
        logger.warning("meta_evaluator_parse_failed", error=str(e))
        return None
    except Exception as e:
        logger.warning("meta_evaluator_failed", error=str(e))
        return None
