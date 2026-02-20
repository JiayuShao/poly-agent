"""Tool definitions for Claude tool-use and their handler implementations."""

from __future__ import annotations

import json

import structlog

logger = structlog.get_logger()

# --- Tool Definitions (JSON Schema for Anthropic API) ---

TOOL_SEARCH_NEWS = {
    "name": "search_news",
    "description": "Search the news database (ChromaDB RAG pipeline) for articles relevant to a query.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query for finding relevant news articles.",
            },
            "category": {
                "type": "string",
                "description": "Optional category filter (crypto, politics, finance, etc.).",
            },
            "top_k": {
                "type": "integer",
                "description": "Number of results to return (default 5).",
                "default": 5,
            },
        },
        "required": ["query"],
    },
}

TOOL_WEB_SEARCH = {
    "name": "web_search",
    "description": "Perform a live web search using Tavily API for recent information.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The web search query.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results (default 5).",
                "default": 5,
            },
        },
        "required": ["query"],
    },
}

TOOL_GET_MARKET_DATA = {
    "name": "get_market_data",
    "description": "Fetch current market data (price, volume, liquidity) for a Polymarket market.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Market question or ID to look up.",
            },
        },
        "required": ["query"],
    },
}

TOOL_GET_PRICE_HISTORY = {
    "name": "get_price_history",
    "description": "Fetch historical price data for a market.",
    "input_schema": {
        "type": "object",
        "properties": {
            "market_id": {
                "type": "string",
                "description": "The market condition ID or token ID.",
            },
            "interval": {
                "type": "string",
                "description": "Time range: 1d, 1w, 1m, 3m, all (default 1w).",
                "default": "1w",
            },
        },
        "required": ["market_id"],
    },
}

TOOL_GET_RELATED_MARKETS = {
    "name": "get_related_markets",
    "description": "Find markets related to a given topic or market.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Topic or keywords to find related markets.",
            },
            "limit": {
                "type": "integer",
                "description": "Number of results (default 5).",
                "default": 5,
            },
        },
        "required": ["query"],
    },
}

# All tools available to workers
WORKER_TOOLS = [
    TOOL_SEARCH_NEWS,
    TOOL_WEB_SEARCH,
    TOOL_GET_MARKET_DATA,
    TOOL_GET_PRICE_HISTORY,
    TOOL_GET_RELATED_MARKETS,
]


# --- Tool Handlers ---


async def handle_search_news(input_data: dict) -> str:
    """Handle search_news tool call."""
    from src.rag.retriever import retrieve_context

    query = input_data["query"]
    category = input_data.get("category")
    top_k = input_data.get("top_k", 5)

    context = await retrieve_context(query, top_k=top_k, category=category)
    return context if context else "No relevant news articles found."


async def handle_web_search(input_data: dict) -> str:
    """Handle web_search tool call."""
    from src.rag.news_sources import search_tavily

    query = input_data["query"]
    max_results = input_data.get("max_results", 5)

    articles = await search_tavily(query, max_results=max_results)
    if not articles:
        return "No web search results found."

    results = []
    for a in articles:
        results.append(f"[{a.source}] {a.title}\n{a.content[:300]}")
    return "\n\n".join(results)


async def handle_get_market_data(input_data: dict) -> str:
    """Handle get_market_data tool call."""
    from src.storage.database import async_session
    from src.storage.repositories import MarketRepo

    query = input_data["query"]

    async with async_session() as session:
        repo = MarketRepo(session)
        markets = await repo.search(query, limit=3)

    if not markets:
        return f"No markets found matching: {query}"

    results = []
    for m in markets:
        results.append(json.dumps({
            "condition_id": m.condition_id,
            "question": m.question,
            "yes_price": m.yes_price,
            "no_price": m.no_price,
            "volume_24h": m.volume_24h,
            "liquidity": m.liquidity,
            "active": m.active,
            "resolved": m.resolved,
            "end_date": m.end_date.isoformat() if m.end_date else None,
        }))
    return "\n".join(results)


async def handle_get_price_history(input_data: dict) -> str:
    """Handle get_price_history tool call."""
    from config.settings import settings
    from src.polymarket.clob_client import ClobClient

    market_id = input_data["market_id"]
    interval = input_data.get("interval", "1w")

    clob = ClobClient(settings.clob_api_url)
    try:
        history = await clob.get_price_history(market_id, interval=interval)
        return json.dumps({"market_id": market_id, "data_points": len(history.history), "history": history.history[:50]})
    except Exception as e:
        return f"Error fetching price history: {e}"
    finally:
        await clob.close()


async def handle_get_related_markets(input_data: dict) -> str:
    """Handle get_related_markets tool call."""
    from src.storage.database import async_session
    from src.storage.repositories import MarketRepo

    query = input_data["query"]
    limit = input_data.get("limit", 5)

    async with async_session() as session:
        repo = MarketRepo(session)
        markets = await repo.search(query, limit=limit)

    if not markets:
        return "No related markets found."

    results = []
    for m in markets:
        results.append(f"• {m.question} ({int(m.yes_price * 100)}% YES, Vol: ${m.volume_24h:,.0f})")
    return "\n".join(results)


# Mapping of tool names to handlers
TOOL_HANDLERS = {
    "search_news": handle_search_news,
    "web_search": handle_web_search,
    "get_market_data": handle_get_market_data,
    "get_price_history": handle_get_price_history,
    "get_related_markets": handle_get_related_markets,
}
