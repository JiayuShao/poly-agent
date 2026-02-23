"""Client for the Polymarket Gamma API (market discovery & metadata).

Gamma API: https://gamma-api.polymarket.com
No authentication required for read operations.
"""

from __future__ import annotations

import structlog
import httpx

from src.polymarket.models import Event, Market, Token

logger = structlog.get_logger()


class GammaClient:
    """Async client for the Gamma REST API."""

    def __init__(self, base_url: str = "https://gamma-api.polymarket.com"):
        self.base_url = base_url.rstrip("/")
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=30.0,
                headers={"Accept": "application/json"},
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def _get(self, path: str, params: dict | None = None) -> dict | list:
        client = await self._get_client()
        resp = await client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()

    # --- Markets ---

    async def get_markets(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        active: bool = True,
        closed: bool = False,
        order: str = "volume24hr",
        ascending: bool = False,
        category: str | None = None,
    ) -> list[Market]:
        """Fetch markets with filtering and pagination."""
        params: dict = {
            "limit": limit,
            "offset": offset,
            "active": str(active).lower(),
            "closed": str(closed).lower(),
            "order": order,
            "ascending": str(ascending).lower(),
        }
        if category:
            params["tag_slug"] = category

        data = await self._get("/markets", params=params)
        markets = []
        for item in data if isinstance(data, list) else []:
            markets.append(_parse_market(item))
        return markets

    async def get_market(self, condition_id: str) -> Market | None:
        """Fetch a single market by condition ID."""
        try:
            data = await self._get(f"/markets/{condition_id}")
            if data:
                return _parse_market(data)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return None
            raise
        return None

    async def search_markets(
        self, query: str, limit: int = 20, *, active_only: bool = True
    ) -> list[Market]:
        """Search markets by text query."""
        params: dict = {"_q": query, "limit": limit}
        if active_only:
            params["active"] = "true"
            params["closed"] = "false"
        data = await self._get("/markets", params=params)
        return [_parse_market(item) for item in (data if isinstance(data, list) else [])]

    async def search_markets_by_tag(
        self, tag_slug: str, limit: int = 20
    ) -> list[Market]:
        """Search markets via event tag_slug (most reliable Gamma API search).

        The _q text search on /markets is unreliable. Use tag_slug on /events
        instead, which returns properly tagged results with nested markets.
        """
        data = await self._get(
            "/events",
            params={
                "tag_slug": tag_slug,
                "active": "true",
                "closed": "false",
                "order": "volume24hr",
                "ascending": "false",
                "limit": 100,
            },
        )
        # Extract markets from events, sorted by volume
        markets = []
        for event in data if isinstance(data, list) else []:
            for m in event.get("markets", []) or []:
                if m.get("active") and not m.get("closed"):
                    markets.append(_parse_market(m))
        markets.sort(key=lambda m: m.volume_24h, reverse=True)
        return markets[:limit]

    # --- Tags & Categories ---

    async def get_tags(self) -> list[dict]:
        """Fetch all tags from Gamma API."""
        data = await self._get("/tags")
        return data if isinstance(data, list) else []

    async def get_categories(self) -> list[dict]:
        """Fetch all categories from Gamma API."""
        data = await self._get("/categories")
        return data if isinstance(data, list) else []

    async def get_events_by_tag(
        self, tag_slug: str, *, limit: int = 10, active: bool = True
    ) -> list[Event]:
        """Fetch events filtered by tag_slug, returns Event objects with nested markets."""
        params: dict = {
            "tag_slug": tag_slug,
            "active": str(active).lower(),
            "closed": "false",
            "order": "volume24hr",
            "ascending": "false",
            "limit": limit,
        }
        data = await self._get("/events", params=params)
        events = []
        for item in data if isinstance(data, list) else []:
            events.append(_parse_event(item))
        return events

    # --- Events ---

    async def get_events(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        active: bool = True,
        order: str = "volume",
        ascending: bool = False,
    ) -> list[Event]:
        """Fetch events (groups of related markets)."""
        params = {
            "limit": limit,
            "offset": offset,
            "active": str(active).lower(),
            "order": order,
            "ascending": str(ascending).lower(),
        }
        data = await self._get("/events", params=params)
        events = []
        for item in data if isinstance(data, list) else []:
            events.append(_parse_event(item))
        return events

    async def get_all_active_markets(self, batch_size: int = 100) -> list[Market]:
        """Paginate through all active markets."""
        all_markets: list[Market] = []
        offset = 0
        while True:
            batch = await self.get_markets(limit=batch_size, offset=offset, active=True)
            if not batch:
                break
            all_markets.extend(batch)
            if len(batch) < batch_size:
                break
            offset += batch_size
        logger.info("fetched_all_markets", count=len(all_markets))
        return all_markets


def _parse_market(data: dict) -> Market:
    """Parse raw Gamma API market response into our Market model."""
    # Parse outcome prices — Gamma returns ["yes_price", "no_price"] as strings
    outcome_prices = data.get("outcomePrices") or []
    if isinstance(outcome_prices, str):
        import json as _json
        try:
            outcome_prices = _json.loads(outcome_prices)
        except (ValueError, TypeError):
            outcome_prices = []

    yes_price = float(outcome_prices[0]) if len(outcome_prices) > 0 else 0.0
    no_price = float(outcome_prices[1]) if len(outcome_prices) > 1 else 0.0

    # Fallback to bestBid/bestAsk if outcomePrices not available
    if yes_price == 0.0:
        best_bid = data.get("bestBid")
        if best_bid is not None:
            yes_price = float(best_bid)
            no_price = 1.0 - yes_price

    # Parse tokens (may be empty in list endpoints, populated in detail endpoints)
    tokens = []
    for t in data.get("tokens", []) or []:
        token_price = float(t.get("price", 0) or 0)
        outcome = t.get("outcome", "")
        # Use outcomePrices if token price is 0
        if token_price == 0.0 and outcome.lower() == "yes":
            token_price = yes_price
        elif token_price == 0.0 and outcome.lower() == "no":
            token_price = no_price
        tokens.append(
            Token(
                token_id=str(t.get("token_id", "")),
                outcome=outcome,
                price=token_price,
                winner=bool(t.get("winner", False)),
            )
        )

    # If no tokens parsed, create synthetic ones from outcomePrices
    if not tokens and (yes_price or no_price):
        tokens = [
            Token(token_id="", outcome="Yes", price=yes_price),
            Token(token_id="", outcome="No", price=no_price),
        ]

    return Market(
        condition_id=data.get("condition_id", data.get("id", "")),
        question=data.get("question", ""),
        description=data.get("description", ""),
        category=data.get("category", data.get("group_slug", "")),
        end_date=data.get("end_date_iso"),
        active=data.get("active", True),
        closed=data.get("closed", False),
        resolved=data.get("resolved", False),
        tokens=tokens,
        volume=float(data.get("volume", 0) or 0),
        volume_24h=float(data.get("volume24hr", 0) or 0),
        liquidity=float(data.get("liquidity", 0) or 0),
        slug=data.get("slug", data.get("market_slug", "")),
        image=data.get("image", ""),
        icon=data.get("icon", ""),
        tags=[t.get("slug", t) if isinstance(t, dict) else str(t) for t in data.get("tags", [])],
    )


def _parse_event(data: dict) -> Event:
    """Parse raw Gamma API event response."""
    markets = [_parse_market(m) for m in data.get("markets", []) or []]
    return Event(
        id=str(data.get("id", "")),
        slug=data.get("slug", ""),
        title=data.get("title", ""),
        description=data.get("description", ""),
        category=data.get("category", ""),
        markets=markets,
        volume=float(data.get("volume", 0) or 0),
        liquidity=float(data.get("liquidity", 0) or 0),
        start_date=data.get("startDate"),
        end_date=data.get("endDate"),
    )
