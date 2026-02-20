"""Client for the Polymarket CLOB API (prices, order books, history).

CLOB API: https://clob.polymarket.com
No authentication required for read operations.
"""

from __future__ import annotations

import asyncio
from datetime import datetime

import httpx
import structlog

from src.polymarket.models import OrderBook, OrderBookEntry, PriceHistory, PriceSnapshot

logger = structlog.get_logger()

# Retry configuration
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 1.0  # seconds


class ClobClient:
    """Async client for the CLOB REST API."""

    def __init__(self, base_url: str = "https://clob.polymarket.com"):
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
        """GET with retry and exponential backoff on transient failures."""
        client = await self._get_client()
        last_exc = None
        for attempt in range(MAX_RETRIES):
            try:
                resp = await client.get(path, params=params)
                resp.raise_for_status()
                return resp.json()
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.WriteTimeout) as e:
                last_exc = e
                delay = RETRY_BACKOFF_BASE * (2 ** attempt)
                logger.warning(
                    "clob_request_retry",
                    path=path,
                    attempt=attempt + 1,
                    delay=delay,
                    error=str(e),
                )
                await asyncio.sleep(delay)
            except httpx.HTTPStatusError:
                raise  # Don't retry 4xx/5xx — let caller handle
        raise last_exc  # type: ignore[misc]

    # --- Prices ---

    async def get_midpoint(self, token_id: str) -> float:
        """Get the current midpoint price for a token."""
        data = await self._get("/midpoint", params={"token_id": token_id})
        return float(data.get("mid", 0))

    async def get_price(self, token_id: str, side: str = "buy") -> float:
        """Get the current best price for a token."""
        data = await self._get("/price", params={"token_id": token_id, "side": side})
        return float(data.get("price", 0))

    async def get_spread(self, token_id: str) -> dict:
        """Get the bid-ask spread for a token."""
        data = await self._get("/spread", params={"token_id": token_id})
        return data

    # --- Order Books ---

    async def get_order_book(self, token_id: str) -> OrderBook:
        """Fetch full order book for a token."""
        data = await self._get("/book", params={"token_id": token_id})

        bids = [
            OrderBookEntry(price=float(b.get("price", 0)), size=float(b.get("size", 0)))
            for b in data.get("bids", [])
        ]
        asks = [
            OrderBookEntry(price=float(a.get("price", 0)), size=float(a.get("size", 0)))
            for a in data.get("asks", [])
        ]

        return OrderBook(
            market_id=token_id,
            asset_id=token_id,
            bids=sorted(bids, key=lambda x: x.price, reverse=True),
            asks=sorted(asks, key=lambda x: x.price),
        )

    # --- Price History ---

    async def get_price_history(
        self,
        token_id: str,
        *,
        interval: str = "1d",
        fidelity: int = 60,
    ) -> PriceHistory:
        """Fetch historical prices for a token.

        Args:
            token_id: The token to fetch history for.
            interval: Time range (1d, 1w, 1m, 3m, all).
            fidelity: Granularity in minutes.
        """
        data = await self._get(
            "/prices-history",
            params={"market": token_id, "interval": interval, "fidelity": fidelity},
        )
        history = data.get("history", []) if isinstance(data, dict) else data
        return PriceHistory(market_id=token_id, history=history)

    # --- Market-Level Snapshot ---

    async def get_market_snapshot(
        self, token_id: str, market_id: str = ""
    ) -> PriceSnapshot:
        """Build a complete price snapshot for a token."""
        book = await self.get_order_book(token_id)

        return PriceSnapshot(
            market_id=market_id or token_id,
            yes_price=book.midpoint,
            no_price=1.0 - book.midpoint if book.midpoint else 0.0,
            spread=book.spread,
            midpoint=book.midpoint,
        )

    # --- Bulk Operations ---

    async def get_markets_clob(self, next_cursor: str = "") -> tuple[list[dict], str]:
        """Fetch markets from CLOB API with pagination."""
        params = {}
        if next_cursor:
            params["next_cursor"] = next_cursor
        data = await self._get("/markets", params=params)
        markets = data.get("data", []) if isinstance(data, dict) else []
        cursor = data.get("next_cursor", "") if isinstance(data, dict) else ""
        return markets, cursor

    async def get_last_trade_price(self, token_id: str) -> float:
        """Get the last traded price for a token."""
        data = await self._get("/last-trade-price", params={"token_id": token_id})
        return float(data.get("price", 0))

    async def get_tick_size(self, token_id: str) -> float:
        """Get the minimum tick size for a token."""
        data = await self._get("/tick-size", params={"token_id": token_id})
        return float(data.get("minimum_tick_size", 0.01))
