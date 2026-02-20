"""Haiku-based market scanner for batch classification."""

from __future__ import annotations

import json

import structlog

from config.settings import settings
from src.agents.llm_client import llm
from src.agents.prompts.system_prompts import MARKET_SCANNER

logger = structlog.get_logger()


class MarketScanner:
    """Uses Haiku to classify markets as interesting or routine."""

    async def scan(self, markets: list[dict], batch_size: int = 20) -> list[dict]:
        """Classify markets in batches.

        Args:
            markets: list of dicts with question, yes_price, volume_24h, category
            batch_size: number of markets per API call

        Returns:
            list of dicts with market_id, question, label, reason
        """
        all_results = []

        for i in range(0, len(markets), batch_size):
            batch = markets[i : i + batch_size]
            batch_results = await self._scan_batch(batch)
            all_results.extend(batch_results)

        interesting = [r for r in all_results if r.get("label") == "INTERESTING"]
        logger.info(
            "markets_scanned",
            total=len(markets),
            interesting=len(interesting),
        )
        return all_results

    async def _scan_batch(self, batch: list[dict]) -> list[dict]:
        """Classify a single batch of markets."""
        # Format markets for the prompt
        market_list = []
        for m in batch:
            market_list.append(
                f"- ID: {m.get('market_id', 'N/A')}\n"
                f"  Question: {m.get('question', 'N/A')}\n"
                f"  Price: {int(m.get('yes_price', 0) * 100)}% YES\n"
                f"  Volume (24h): ${m.get('volume_24h', 0):,.0f}\n"
                f"  Category: {m.get('category', 'N/A')}"
            )

        prompt = (
            f"Classify these {len(batch)} prediction markets:\n\n"
            + "\n\n".join(market_list)
            + "\n\nOutput JSON with your classifications."
        )

        result = await llm.chat(
            messages=[{"role": "user", "content": prompt}],
            model=settings.model_haiku,
            system=MARKET_SCANNER,
            temperature=0.3,
            max_tokens=2000,
        )

        try:
            content = result["content"]
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            parsed = json.loads(content.strip())
            return parsed.get("classifications", [])
        except (json.JSONDecodeError, IndexError):
            logger.warning("scanner_json_failed", content=result["content"][:200])
            return []
