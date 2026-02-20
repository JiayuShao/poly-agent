"""Sonnet-based price analyst worker."""

from __future__ import annotations

import json

import structlog

from config.settings import settings
from src.agents.llm_client import llm
from src.agents.prompts.system_prompts import PRICE_ANALYST

logger = structlog.get_logger()


class PriceAnalyst:
    """Analyzes price data, order book depth, and volume patterns."""

    async def analyze(self, market_id: str, market=None) -> dict:
        """Run price analysis for a market.

        Returns dict with trend, volume_signal, book_imbalance, etc.
        """
        # Gather data
        market_data = {}
        if market:
            market_data = {
                "question": market.question,
                "yes_price": market.yes_price,
                "no_price": market.no_price,
                "volume_24h": market.volume_24h,
                "liquidity": market.liquidity,
            }

        # Try to get order book
        order_book_data = {}
        try:
            from src.polymarket.clob_client import ClobClient

            clob = ClobClient(settings.clob_api_url)
            # We need a token_id — get it from market tokens
            if market and market.tokens_json:
                tokens = json.loads(market.tokens_json)
                if tokens:
                    token_id = tokens[0].get("token_id", "")
                    if token_id:
                        book = await clob.get_order_book(token_id)
                        order_book_data = {
                            "best_bid": book.best_bid,
                            "best_ask": book.best_ask,
                            "spread": book.spread,
                            "midpoint": book.midpoint,
                            "bid_depth": len(book.bids),
                            "ask_depth": len(book.asks),
                        }
            await clob.close()
        except Exception:
            logger.debug("order_book_fetch_failed", market_id=market_id)

        # Try to get price history
        price_history_str = ""
        try:
            from src.polymarket.clob_client import ClobClient

            clob = ClobClient(settings.clob_api_url)
            if market and market.tokens_json:
                tokens = json.loads(market.tokens_json)
                if tokens:
                    token_id = tokens[0].get("token_id", "")
                    if token_id:
                        history = await clob.get_price_history(token_id, interval="1w")
                        price_history_str = json.dumps(history.history[:20])
            await clob.close()
        except Exception:
            logger.debug("price_history_fetch_failed", market_id=market_id)

        # Build prompt
        prompt = f"Analyze this prediction market's price data:\n\n"
        if market_data:
            prompt += f"Market data: {json.dumps(market_data)}\n"
        if order_book_data:
            prompt += f"Order book: {json.dumps(order_book_data)}\n"
        if price_history_str:
            prompt += f"Recent price history: {price_history_str}\n"
        prompt += "\nProvide your analysis as JSON per your instructions."

        result = await llm.chat(
            messages=[{"role": "user", "content": prompt}],
            model=settings.model_sonnet,
            system=PRICE_ANALYST,
            temperature=0.5,
            max_tokens=1500,
        )

        try:
            content = result["content"]
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            parsed = json.loads(content.strip())
            parsed["model"] = result["model"]
            parsed["cost_usd"] = result["cost_usd"]
            return parsed
        except (json.JSONDecodeError, IndexError):
            return {
                "trend": "unknown",
                "reasoning": result["content"][:300],
                "model": result["model"],
                "cost_usd": result["cost_usd"],
            }
