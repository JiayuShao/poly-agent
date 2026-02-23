"""Sonnet-based forecaster worker using superforecasting methodology.

Supports two modes:
- Static: receives pre-fetched context (original behavior)
- Agentic: autonomously searches for evidence via tool-use (AIA Forecaster pattern)
"""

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

# Max tool calls per forecaster to control cost
MAX_SEARCH_ITERATIONS = 3

# Tool definitions for agentic search
SEARCH_TOOLS = [
    {
        "name": "search_news",
        "description": (
            "Search the news database for articles relevant to a query. "
            "Returns formatted text of the most relevant articles. "
            "Use specific, targeted queries for best results."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query for finding relevant news articles",
                },
                "category": {
                    "type": "string",
                    "description": "Optional category filter (e.g., 'crypto', 'politics', 'sports')",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_markets",
        "description": (
            "Search for related prediction markets. Returns market questions, "
            "current prices, and volumes for correlated markets. Use this to "
            "find markets that might provide signal about the target question."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query for finding related markets",
                },
            },
            "required": ["query"],
        },
    },
]

# Perspective-specific search guidance
SEARCH_GUIDANCE = {
    "base_rate": (
        "\n\nSEARCH GUIDANCE: You have access to tools. Search for:\n"
        "- Historical parallels and base rates for similar events\n"
        "- Reference class data (how often do events like this occur?)\n"
        "- Related markets that might inform the base rate\n"
        "You should search 1-3 times to ground your prior estimate."
    ),
    "news_driven": (
        "\n\nSEARCH GUIDANCE: You have access to tools. Search for:\n"
        "- Breaking news and recent developments related to this question\n"
        "- Expert opinions and analysis from credible sources\n"
        "- Specific data points or announcements that shift probabilities\n"
        "You should search 1-3 times to find the most relevant evidence."
    ),
    "market_signal": (
        "\n\nSEARCH GUIDANCE: You have access to tools. Search for:\n"
        "- Correlated prediction markets (events that affect this outcome)\n"
        "- Related markets with price movements that might signal information\n"
        "- Market-level patterns or anomalies\n"
        "You should search 1-3 times for correlated market signals."
    ),
}


async def _handle_search_news(params: dict) -> str:
    """Tool handler for news search."""
    try:
        from src.rag.retriever import retrieve_context

        query = params.get("query", "")
        category = params.get("category")
        context = await retrieve_context(
            query, n_results=5, top_k=3, rerank=False, category=category
        )
        return context if context else "No relevant news articles found."
    except Exception as e:
        logger.debug("search_news_tool_error", error=str(e))
        return "News search unavailable."


async def _handle_search_markets(params: dict) -> str:
    """Tool handler for market search."""
    try:
        from src.storage.database import async_session
        from src.storage.repositories import MarketRepo

        query = params.get("query", "")
        async with async_session() as session:
            repo = MarketRepo(session)
            markets = await repo.search(query, limit=5)

        if not markets:
            return "No related markets found."

        parts = []
        for m in markets:
            parts.append(
                f"- {m.question}\n"
                f"  YES: {m.yes_price:.2f} | Volume 24h: ${m.volume_24h:,.0f} | "
                f"Liquidity: ${m.liquidity:,.0f}"
            )
        return "Related markets:\n" + "\n".join(parts)
    except Exception as e:
        logger.debug("search_markets_tool_error", error=str(e))
        return "Market search unavailable."


TOOL_HANDLERS = {
    "search_news": _handle_search_news,
    "search_markets": _handle_search_markets,
}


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
        agentic_search: bool = False,
    ) -> dict:
        """Generate a probability forecast.

        Args:
            agentic_search: If True, forecaster autonomously searches for evidence
                via tool-use instead of relying solely on pre-fetched context.

        Returns:
            dict with probability, reasoning, key_factors, confidence_note
        """
        if agentic_search:
            return await self._forecast_agentic(
                question,
                market_data=market_data,
                news_context=news_context,
                price_history=price_history,
                calibration_context=calibration_context,
                temporal_context=temporal_context,
                episodic_context=episodic_context,
                reflection_context=reflection_context,
            )
        return await self._forecast_static(
            question,
            market_data=market_data,
            news_context=news_context,
            price_history=price_history,
            calibration_context=calibration_context,
            temporal_context=temporal_context,
            episodic_context=episodic_context,
            reflection_context=reflection_context,
        )

    async def _forecast_static(
        self,
        question: str,
        **kwargs,
    ) -> dict:
        """Original static forecasting: receives pre-fetched context."""
        prompt = self._build_prompt(question, **kwargs)

        result = await llm.chat(
            messages=[{"role": "user", "content": prompt}],
            model=settings.model_sonnet,
            system=self.system_prompt,
            temperature=self.temperature,
            max_tokens=2048,
        )

        return self._parse_response(result)

    async def _forecast_agentic(
        self,
        question: str,
        **kwargs,
    ) -> dict:
        """Agentic forecasting: autonomously searches for evidence via tools."""
        prompt = self._build_prompt(question, **kwargs)
        prompt += SEARCH_GUIDANCE.get(self.perspective, "")
        prompt += (
            "\n\nAfter searching, provide your final probability estimate. "
            "Output valid JSON as specified in your instructions."
        )

        # Determine which tools this perspective gets
        tools = self._get_perspective_tools()

        result = await llm.chat_with_tools(
            messages=[{"role": "user", "content": prompt}],
            tools=tools,
            tool_handlers=TOOL_HANDLERS,
            model=settings.model_sonnet,
            system=self.system_prompt,
            max_tokens=2048,
            max_iterations=MAX_SEARCH_ITERATIONS,
        )

        parsed = self._parse_response(result)

        # If agentic search failed to produce valid JSON, fall back to static
        if parsed.get("confidence_note") == "Failed to parse structured response":
            logger.warning(
                "agentic_fallback_to_static",
                perspective=self.perspective,
            )
            return await self._forecast_static(question, **kwargs)

        # Track total cost including tool-use iterations
        if "total_cost_usd" in result:
            parsed["cost_usd"] = result["total_cost_usd"]
        parsed["search_mode"] = "agentic"
        return parsed

    def _get_perspective_tools(self) -> list[dict]:
        """Return tool definitions appropriate for this perspective."""
        if self.perspective == "base_rate":
            # Base rate: only market search (for reference classes), no news
            return [SEARCH_TOOLS[1]]  # search_markets only
        elif self.perspective == "market_signal":
            # Market signal: only market search, no news
            return [SEARCH_TOOLS[1]]  # search_markets only
        else:
            # News-driven: both news and market search
            return SEARCH_TOOLS

    def _build_prompt(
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
    ) -> str:
        """Build the forecast prompt with available context."""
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

        return "\n".join(prompt_parts)

    def _parse_response(self, result: dict) -> dict:
        """Parse JSON response from the LLM."""
        try:
            content = result["content"]
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            parsed = json.loads(content.strip())
            # Validate and clamp probability to valid range
            prob = parsed.get("probability", 0.5)
            try:
                prob = float(prob)
            except (TypeError, ValueError):
                prob = 0.5
            parsed["probability"] = max(0.01, min(0.99, prob))
            parsed["perspective"] = self.perspective
            parsed["model"] = result["model"]
            parsed["cost_usd"] = result.get("total_cost_usd", result["cost_usd"])
            return parsed
        except (json.JSONDecodeError, IndexError):
            logger.warning(
                "forecaster_json_parse_failed",
                perspective=self.perspective,
                content=result["content"][:200],
            )
            return {
                "probability": 0.5,
                "reasoning": result["content"],
                "key_factors": [],
                "confidence_note": "Failed to parse structured response",
                "parse_failed": True,
                "perspective": self.perspective,
                "model": result["model"],
                "cost_usd": result.get("total_cost_usd", result["cost_usd"]),
            }
