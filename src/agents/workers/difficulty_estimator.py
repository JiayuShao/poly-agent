"""Answer-free difficulty estimation for prediction questions.

Before full forecasting, quickly assess how hard a question is to predict.
Research shows this reduces overconfidence on challenging markets by:
1. Identifying questions where LLMs are likely overconfident
2. Adjusting confidence levels based on question complexity
3. Flagging questions that require domain expertise

Uses Haiku for cost efficiency -- this is a quick meta-signal, not a full prediction.
"""

from __future__ import annotations

import json

import structlog

logger = structlog.get_logger()

DIFFICULTY_PROMPT = """You are an expert at assessing prediction question difficulty. Given a question, rate how hard it is to predict accurately WITHOUT actually making a prediction.

Score on these dimensions (1-10):

1. **Information Availability**: How much public information exists? (10=abundant, 1=scarce)
2. **Predictability**: How inherently predictable is this type of event? (10=very predictable, 1=essentially random)
3. **Complexity**: How many interacting factors affect the outcome? (1=simple, 10=very complex)
4. **Time Sensitivity**: How much does the prediction depend on exact timing? (1=not at all, 10=very time-sensitive)
5. **Domain Expertise Required**: How much specialized knowledge is needed? (1=general knowledge, 10=deep domain expertise)

Output valid JSON:
{
  "information_availability": 7,
  "predictability": 5,
  "complexity": 6,
  "time_sensitivity": 4,
  "domain_expertise": 3,
  "overall_difficulty": "easy|moderate|hard|very_hard",
  "confidence_recommendation": "normal|cautious|very_cautious",
  "brief_reasoning": "One sentence explaining the difficulty assessment"
}

IMPORTANT: Do NOT predict the outcome. Only assess difficulty."""


# Difficulty -> confidence multiplier
CONFIDENCE_MULTIPLIERS = {
    "easy": 1.0,       # No adjustment
    "moderate": 0.9,   # Slight pull toward 50%
    "hard": 0.75,      # Moderate pull toward 50%
    "very_hard": 0.6,  # Strong pull toward 50%
}


async def estimate_difficulty(
    question: str,
    category: str = "",
    market_data: dict | None = None,
) -> dict | None:
    """Estimate prediction difficulty without making a prediction.

    Returns dict with difficulty scores, overall rating, and
    confidence recommendation. Or None on failure.
    """
    try:
        from config.settings import settings
        from src.agents.llm_client import llm

        context_parts = [f'Question: "{question}"']
        if category:
            context_parts.append(f"Category: {category}")
        if market_data:
            context_parts.append(
                f"Current market price: {market_data.get('yes_price', 0):.0%}"
            )

        prompt = "\n".join(context_parts)

        result = await llm.chat(
            messages=[{"role": "user", "content": prompt}],
            model=settings.model_haiku,
            system=DIFFICULTY_PROMPT,
            temperature=0.2,
            max_tokens=512,
        )

        content = result["content"]
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        parsed = json.loads(content.strip())

        # Validate and normalize
        overall = parsed.get("overall_difficulty", "moderate")
        if overall not in CONFIDENCE_MULTIPLIERS:
            overall = "moderate"

        confidence_mult = CONFIDENCE_MULTIPLIERS[overall]

        logger.debug(
            "difficulty_estimated",
            question=question[:50],
            difficulty=overall,
            multiplier=confidence_mult,
        )

        def _clamp_score(val, default=5):
            """Clamp a dimension score to the valid 1-10 range."""
            try:
                return max(1, min(10, int(val)))
            except (TypeError, ValueError):
                return default

        return {
            "overall_difficulty": overall,
            "confidence_multiplier": confidence_mult,
            "confidence_recommendation": parsed.get("confidence_recommendation", "normal"),
            "brief_reasoning": parsed.get("brief_reasoning", ""),
            "scores": {
                "information_availability": _clamp_score(parsed.get("information_availability", 5)),
                "predictability": _clamp_score(parsed.get("predictability", 5)),
                "complexity": _clamp_score(parsed.get("complexity", 5)),
                "time_sensitivity": _clamp_score(parsed.get("time_sensitivity", 5)),
                "domain_expertise": _clamp_score(parsed.get("domain_expertise", 5)),
            },
            "cost_usd": result["cost_usd"],
        }

    except (json.JSONDecodeError, KeyError) as e:
        logger.debug("difficulty_parse_failed", error=str(e))
        return None
    except Exception as e:
        logger.debug("difficulty_estimation_failed", error=str(e))
        return None


def apply_difficulty_adjustment(
    consensus_prob: float,
    difficulty: dict,
) -> float:
    """Apply difficulty-based adjustment to pull overconfident predictions toward 50%.

    For hard questions, the multiplier shrinks the distance from 50%.
    """
    multiplier = difficulty.get("confidence_multiplier", 1.0)
    if multiplier >= 1.0:
        return consensus_prob

    # Pull toward 50% by (1 - multiplier)
    distance = consensus_prob - 0.5
    adjusted = 0.5 + distance * multiplier
    return max(0.01, min(0.99, adjusted))
