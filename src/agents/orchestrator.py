"""Opus-led orchestrator: task decomposition, worker coordination, synthesis.

Implements a Plan-Refine-Reflect loop for comprehensive research.
"""

from __future__ import annotations

import asyncio
import html
import json

import structlog

from config.settings import settings
from src.agents.llm_client import llm
from src.agents.prompts.system_prompts import ORCHESTRATOR, REPORT_WRITER
from src.agents.tools import TOOL_HANDLERS, WORKER_TOOLS
from src.storage.database import async_session
from src.storage.repositories import MarketRepo

logger = structlog.get_logger()


class Orchestrator:
    """Opus-led orchestrator for multi-agent analysis."""

    async def research(self, topic: str) -> str:
        """Run a full research pipeline on a topic.

        Returns formatted HTML report for Telegram.
        """
        # Check budget
        within_budget, daily_cost = await llm.check_budget()
        if not within_budget:
            return (
                f"⚠️ <b>Daily cost limit reached</b> (${daily_cost:.2f})\n"
                "Research paused until tomorrow."
            )

        # Use Opus with tool-use loop for orchestration
        messages = [
            {
                "role": "user",
                "content": (
                    f"Research this topic thoroughly for a prediction market audience:\n\n"
                    f"<topic>{topic}</topic>\n\n"
                    f"Use the available tools to gather market data, news, and web searches. "
                    f"Then synthesize everything into a comprehensive analysis report.\n"
                    f"Format your final report in HTML suitable for Telegram "
                    f"(use <b>bold</b>, <i>italic</i>, bullet points with •)."
                ),
            }
        ]

        try:
            result = await llm.chat_with_tools(
                messages=messages,
                tools=WORKER_TOOLS,
                tool_handlers=TOOL_HANDLERS,
                model=settings.model_opus,
                system=ORCHESTRATOR,
                max_tokens=4096,
                max_iterations=8,
            )

            report = result["content"]
            cost = result.get("total_cost_usd", result.get("cost_usd", 0))

            # Append cost footer
            report += f"\n\n<i>Research cost: ${cost:.4f}</i>"

            logger.info("research_complete", topic=topic[:50], cost=f"${cost:.4f}")
            return report

        except Exception:
            logger.exception("research_failed", topic=topic[:50])
            return (
                f"⚠️ Research on <i>{html.escape(topic)}</i> failed.\n"
                "The orchestrator encountered an error. Please try again."
            )

    async def deep_dive(self, market_id: str) -> str:
        """Run an extended multi-agent analysis on a specific market.

        Returns formatted HTML with pros/cons, multiple perspectives.
        """
        # Fetch market info
        async with async_session() as session:
            repo = MarketRepo(session)
            market = await repo.get(market_id)

        if not market:
            return "Market not found."

        # Run workers in parallel
        news_task = self._run_news_research(market.question)
        price_task = self._run_price_analysis(market_id, market)
        forecast_task = self._run_multi_forecast(market)

        results = await asyncio.gather(
            news_task, price_task, forecast_task, return_exceptions=True
        )

        news_data = results[0] if not isinstance(results[0], Exception) else {}
        price_data = results[1] if not isinstance(results[1], Exception) else {}
        forecast_data = results[2] if not isinstance(results[2], Exception) else {}

        # Synthesize into final report using Sonnet (cheaper than Opus for writing)
        report = await self._synthesize_deep_dive(market, news_data, price_data, forecast_data)
        return report

    async def _run_news_research(self, question: str) -> dict:
        """Run news researcher worker."""
        from src.agents.workers.news_researcher import NewsResearcher

        researcher = NewsResearcher()
        return await researcher.research(question)

    async def _run_price_analysis(self, market_id: str, market) -> dict:
        """Run price analyst worker."""
        from src.agents.workers.price_analyst import PriceAnalyst

        analyst = PriceAnalyst()
        return await analyst.analyze(market_id, market)

    async def _run_multi_forecast(self, market) -> dict:
        """Run consensus forecasters."""
        from src.agents.consensus import run_consensus_prediction

        prediction = await run_consensus_prediction(market.condition_id)
        if prediction:
            return {
                "probability": prediction.predicted_prob,
                "confidence": prediction.confidence,
                "edge": prediction.edge,
                "reasoning": prediction.reasoning,
            }
        return {}

    async def _synthesize_deep_dive(
        self,
        market,
        news_data: dict,
        price_data: dict,
        forecast_data: dict,
    ) -> str:
        """Synthesize all worker results into a deep dive report."""
        prompt = (
            f"Create a comprehensive deep dive analysis for this prediction market:\n\n"
            f"Market: {market.question}\n"
            f"Current Price: {int(market.yes_price * 100)}% YES\n"
            f"Volume (24h): ${market.volume_24h:,.0f}\n\n"
        )

        if news_data:
            prompt += f"News Research:\n{json.dumps(news_data, indent=2, default=str)[:2000]}\n\n"
        if price_data:
            prompt += f"Price Analysis:\n{json.dumps(price_data, indent=2, default=str)[:1000]}\n\n"
        if forecast_data:
            prompt += f"Forecast:\n{json.dumps(forecast_data, indent=2, default=str)[:1000]}\n\n"

        prompt += (
            "Write a structured deep dive with:\n"
            "1. Executive summary (2-3 sentences)\n"
            "2. Bull case (arguments FOR yes)\n"
            "3. Bear case (arguments FOR no)\n"
            "4. Key risks and unknowns\n"
            "5. Our assessment with probability\n\n"
            "Format in HTML for Telegram."
        )

        report = await llm.sonnet(prompt, system=REPORT_WRITER, max_tokens=3000)
        return report
