"""Sonnet-based forecaster worker using superforecasting methodology."""

from __future__ import annotations

import json

import structlog

from config.settings import settings
from src.agents.llm_client import llm
from src.agents.prompts.system_prompts import (
    FORECASTER_BASE_RATE,
    FORECASTER_MARKET_SIGNAL,
    FORECASTER_NEWS_DRIVEN,
)

logger = structlog.get_logger()


class Forecaster:
    """Runs an independent forecast from a specific perspective."""

    def __init__(self, perspective: str, temperature: float = 0.7):
        """
        Args:
            perspective: One of "base_rate", "news_driven", "market_signal"
            temperature: Sampling temperature (vary per forecaster for diversity)
        """
        self.perspective = perspective
        self.temperature = temperature
        self.system_prompt = {
            "base_rate": FORECASTER_BASE_RATE,
            "news_driven": FORECASTER_NEWS_DRIVEN,
            "market_signal": FORECASTER_MARKET_SIGNAL,
        }[perspective]

    async def forecast(
        self,
        question: str,
        *,
        market_data: dict | None = None,
        news_context: str = "",
        price_history: str = "",
        calibration_context: str = "",
        temporal_context: str = "",
        episodic_context: str = "",
        reflection_context: str = "",
    ) -> dict:
        """Generate a probability forecast.

        Returns:
            dict with probability, reasoning, key_factors, confidence_note
        """
        # Build the prompt with available context
        prompt_parts = [f"Market question: {question}\n"]

        if market_data:
            prompt_parts.append(
                f"Current market data:\n"
                f"- YES price: {market_data.get('yes_price', 'N/A')}\n"
                f"- 24h volume: ${market_data.get('volume_24h', 0):,.0f}\n"
                f"- Liquidity: ${market_data.get('liquidity', 0):,.0f}\n"
                f"- Spread: {market_data.get('spread', 'N/A')}\n"
            )

        if news_context:
            prompt_parts.append(f"Recent news context:\n{news_context}\n")

        if price_history:
            prompt_parts.append(f"Price history:\n{price_history}\n")

        if temporal_context:
            prompt_parts.append(f"Temporal context:\n{temporal_context}\n")

        if calibration_context:
            prompt_parts.append(f"Calibration history:\n{calibration_context}\n")

        if episodic_context:
            prompt_parts.append(f"Similar past predictions:\n{episodic_context}\n")

        if reflection_context:
            prompt_parts.append(f"Lessons from similar markets:\n{reflection_context}\n")

        prompt_parts.append(
            "Provide your independent probability estimate and reasoning. "
            "Output valid JSON as specified in your instructions."
        )

        prompt = "\n".join(prompt_parts)

        result = await llm.chat(
            messages=[{"role": "user", "content": prompt}],
            model=settings.model_sonnet,
            system=self.system_prompt,
            temperature=self.temperature,
            max_tokens=2048,
        )

        # Parse JSON response
        try:
            # Try to extract JSON from the response
            content = result["content"]
            # Handle cases where model wraps JSON in markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            parsed = json.loads(content.strip())
            parsed["perspective"] = self.perspective
            parsed["model"] = result["model"]
            parsed["cost_usd"] = result["cost_usd"]
            return parsed
        except (json.JSONDecodeError, IndexError):
            logger.warning(
                "forecaster_json_parse_failed",
                perspective=self.perspective,
                content=result["content"][:200],
            )
            # Return a default estimate
            return {
                "probability": 0.5,
                "reasoning": result["content"],
                "key_factors": [],
                "confidence_note": "Failed to parse structured response",
                "perspective": self.perspective,
                "model": result["model"],
                "cost_usd": result["cost_usd"],
            }
