"""Anthropic SDK wrapper with model routing and cost tracking."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import anthropic
import structlog

from config.settings import settings
from src.storage.database import async_session
from src.storage.repositories import CostTrackingRepo

logger = structlog.get_logger()

# Cost per 1M tokens (USD) — approximate
MODEL_COSTS = {
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
    "claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},
    "claude-opus-4-20250514": {"input": 15.00, "output": 75.00},
}


class LLMClient:
    """Manages Anthropic API calls with model routing and cost tracking."""

    def __init__(self):
        self.client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        self._budget_lock = asyncio.Lock()
        self._cost_lock = asyncio.Lock()

    async def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str | None = None,
        system: str = "",
        tools: list[dict] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> dict:
        """Send a message and return the response with metadata.

        Returns:
            dict with keys: content, usage, model, cost_usd, tool_calls
        """
        model = model or settings.model_sonnet

        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        response = await self.client.messages.create(**kwargs)

        # Extract content
        text_content = ""
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                text_content += block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })

        # Calculate cost
        usage = response.usage
        cost = _calculate_cost(model, usage.input_tokens, usage.output_tokens)

        # Track cost with lock to prevent concurrent update loss
        try:
            async with self._cost_lock:
                async with async_session() as session:
                    repo = CostTrackingRepo(session)
                    await repo.record(model, usage.input_tokens, usage.output_tokens, cost)
                    await session.commit()
        except Exception:
            logger.warning("cost_tracking_failed", model=model)

        return {
            "content": text_content,
            "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens},
            "model": model,
            "cost_usd": cost,
            "tool_calls": tool_calls,
            "stop_reason": response.stop_reason,
        }

    async def chat_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict],
        tool_handlers: dict[str, Any],
        model: str | None = None,
        system: str = "",
        max_tokens: int = 4096,
        max_iterations: int = 10,
    ) -> dict:
        """Run a tool-use loop until the model stops calling tools.

        Args:
            tool_handlers: dict mapping tool name -> async callable(input) -> result
        """
        model = model or settings.model_sonnet
        total_cost = 0.0
        iteration = 0

        while iteration < max_iterations:
            result = await self.chat(
                messages=messages,
                model=model,
                system=system,
                tools=tools,
                max_tokens=max_tokens,
            )
            total_cost += result["cost_usd"]

            if not result["tool_calls"] or result["stop_reason"] == "end_turn":
                result["total_cost_usd"] = total_cost
                return result

            # Process tool calls
            # Add assistant message with content blocks
            assistant_content = []
            if result["content"]:
                assistant_content.append({"type": "text", "text": result["content"]})
            for tc in result["tool_calls"]:
                assistant_content.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["name"],
                    "input": tc["input"],
                })

            messages.append({"role": "assistant", "content": assistant_content})

            # Execute tools and add results
            tool_results = []
            for tc in result["tool_calls"]:
                handler = tool_handlers.get(tc["name"])
                if handler:
                    try:
                        tool_result = await handler(tc["input"])
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tc["id"],
                            "content": json.dumps(tool_result) if not isinstance(tool_result, str) else tool_result,
                        })
                    except Exception as e:
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tc["id"],
                            "content": f"Error: {e}",
                            "is_error": True,
                        })
                else:
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tc["id"],
                        "content": f"Unknown tool: {tc['name']}",
                        "is_error": True,
                    })

            messages.append({"role": "user", "content": tool_results})
            iteration += 1

        result["total_cost_usd"] = total_cost
        return result

    # --- Convenience methods for model routing ---

    async def haiku(self, prompt: str, system: str = "", **kwargs) -> str:
        """Quick call with Haiku (fast, cheap)."""
        result = await self.chat(
            messages=[{"role": "user", "content": prompt}],
            model=settings.model_haiku,
            system=system,
            **kwargs,
        )
        return result["content"]

    async def sonnet(self, prompt: str, system: str = "", **kwargs) -> str:
        """Call with Sonnet (balanced)."""
        result = await self.chat(
            messages=[{"role": "user", "content": prompt}],
            model=settings.model_sonnet,
            system=system,
            **kwargs,
        )
        return result["content"]

    async def opus(self, prompt: str, system: str = "", **kwargs) -> str:
        """Call with Opus (most capable)."""
        result = await self.chat(
            messages=[{"role": "user", "content": prompt}],
            model=settings.model_opus,
            system=system,
            **kwargs,
        )
        return result["content"]

    async def check_budget(self) -> tuple[bool, float]:
        """Check if daily budget is exceeded.

        Uses a lock to prevent concurrent coroutines from both passing the
        budget check before either records its cost.

        Returns (within_budget, daily_total).
        """
        try:
            async with self._budget_lock:
                async with async_session() as session:
                    repo = CostTrackingRepo(session)
                    total = await repo.get_daily_total()
                return total < settings.daily_cost_limit_usd, total
        except Exception:
            return True, 0.0


def _calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate cost in USD for a given model and token usage."""
    costs = MODEL_COSTS.get(model, {"input": 3.0, "output": 15.0})
    return (input_tokens * costs["input"] + output_tokens * costs["output"]) / 1_000_000


# Singleton
llm = LLMClient()
