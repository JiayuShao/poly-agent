"""Post-resolution reflection — analyze what went right/wrong.

After a prediction is scored, uses Haiku to generate a structured lesson
that can be retrieved for similar future markets (episodic memory foundation).
"""

from __future__ import annotations

import json

import structlog

from src.agents.llm_client import llm
from src.storage.database import async_session
from src.storage.repositories import ReflectionRepo

logger = structlog.get_logger()


async def generate_reflection(
    prediction_id: int,
    question: str,
    predicted_prob: float,
    outcome: int,
    brier_score: float,
    reasoning: str,
    category: str = "",
) -> dict | None:
    """Generate and store a reflection for a resolved prediction.

    Uses Haiku for cost efficiency (~$0.001/call).
    Returns the reflection dict, or None on failure.
    """
    outcome_str = "YES" if outcome == 1 else "NO"
    error_magnitude = abs(predicted_prob - outcome)

    if error_magnitude < 0.15:
        error_type = "calibrated"
    elif (predicted_prob > 0.5 and outcome == 0) or (predicted_prob < 0.5 and outcome == 1):
        error_type = "wrong_direction"
    elif predicted_prob > outcome:
        error_type = "overconfident"
    else:
        error_type = "underconfident"

    prompt = (
        f"A prediction market has resolved. Analyze what happened:\n\n"
        f"Question: {question}\n"
        f"Our prediction: {predicted_prob:.0%} YES\n"
        f"Actual outcome: {outcome_str}\n"
        f"Brier score: {brier_score:.4f} (lower is better, 0 = perfect)\n"
        f"Error type: {error_type}\n\n"
        f"Our reasoning was:\n{reasoning[:500]}\n\n"
        f"In 1-2 concise sentences, identify:\n"
        f"1. The key lesson for similar future predictions\n"
        f"2. What signal we should have weighted differently\n\n"
        f"Output JSON:\n"
        f'{{"lesson": "Concise lesson...", "missed_signal": "What we should have noticed"}}'
    )

    try:
        result = await llm.chat(
            messages=[{"role": "user", "content": prompt}],
            model="claude-haiku-4-5-20251001",
            system="You are a forecasting coach. Give specific, actionable lessons. Be concise.",
            temperature=0.3,
            max_tokens=512,
        )
        content = result["content"]
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        parsed = json.loads(content.strip())

        lesson = parsed.get("lesson", "No lesson extracted")

        # Store reflection
        async with async_session() as session:
            repo = ReflectionRepo(session)
            await repo.create(
                prediction_id=prediction_id,
                market_question=question,
                predicted_prob=predicted_prob,
                outcome=outcome,
                brier_score=brier_score,
                lesson=lesson,
                error_type=error_type,
                category=category,
            )
            await session.commit()

        logger.info(
            "reflection_generated",
            prediction_id=prediction_id,
            error_type=error_type,
            brier=f"{brier_score:.4f}",
        )

        return {
            "lesson": lesson,
            "missed_signal": parsed.get("missed_signal", ""),
            "error_type": error_type,
            "cost_usd": result["cost_usd"],
        }
    except Exception:
        logger.warning("reflection_generation_failed", prediction_id=prediction_id)
        return None
