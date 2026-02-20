"""Sonnet-based news researcher worker with RAG + web search."""

from __future__ import annotations

import json

import structlog

from config.settings import settings
from src.agents.llm_client import llm
from src.agents.prompts.system_prompts import NEWS_RESEARCHER

logger = structlog.get_logger()


class NewsResearcher:
    """Researches a topic using RAG context and web search, then synthesizes findings."""

    async def research(self, question: str, category: str = "") -> dict:
        """Research a topic and return structured findings.

        Returns dict with: summary, key_facts, expert_opinions, recent_developments, sources
        """
        # Gather context from RAG
        rag_context = ""
        try:
            from src.rag.retriever import retrieve_context

            rag_context = await retrieve_context(question, top_k=5, category=category or None)
        except Exception:
            logger.debug("rag_not_available_for_research")

        # Gather context from web search
        web_context = ""
        try:
            from src.rag.news_sources import search_tavily

            web_results = await search_tavily(question, max_results=5)
            if web_results:
                web_parts = []
                for article in web_results:
                    web_parts.append(f"[{article.source}] {article.title}\n{article.content[:300]}")
                web_context = "\n\n".join(web_parts)
        except Exception:
            logger.debug("web_search_not_available")

        # Build prompt
        prompt_parts = [f"Research question: {question}\n"]
        if rag_context:
            prompt_parts.append(f"News database context:\n{rag_context}\n")
        if web_context:
            prompt_parts.append(f"Web search results:\n{web_context}\n")
        prompt_parts.append(
            "Synthesize all available information into a structured research brief. "
            "Output valid JSON as specified in your instructions."
        )

        prompt = "\n".join(prompt_parts)

        result = await llm.chat(
            messages=[{"role": "user", "content": prompt}],
            model=settings.model_sonnet,
            system=NEWS_RESEARCHER,
            temperature=0.5,
            max_tokens=3000,
        )

        # Parse JSON response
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
            logger.warning("news_researcher_json_failed", content=result["content"][:200])
            return {
                "summary": result["content"][:500],
                "key_facts": [],
                "expert_opinions": [],
                "recent_developments": [],
                "sources": [],
                "model": result["model"],
                "cost_usd": result["cost_usd"],
            }
