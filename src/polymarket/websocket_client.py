"""WebSocket client for real-time Polymarket price/trade streaming.

Connects to ws-subscriptions-clob.polymarket.com for live data.
Includes auto-reconnect with exponential backoff.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import Callable

import structlog
import websockets
from websockets.exceptions import ConnectionClosed

from config.settings import settings
from src.polymarket.models import TradeEvent

logger = structlog.get_logger()


class WebSocketClient:
    """Manages a persistent WebSocket connection for real-time market data."""

    def __init__(
        self,
        url: str | None = None,
        on_trade: Callable[[TradeEvent], None] | None = None,
        on_price_change: Callable[[str, float, float], None] | None = None,
    ):
        self.url = url or settings.ws_url
        self.on_trade = on_trade
        self.on_price_change = on_price_change
        self._ws = None
        self._subscribed_assets: set[str] = set()
        self._running = False
        self._reconnect_delay = 1.0
        self._max_reconnect_delay = 60.0
        self._last_prices: dict[str, float] = {}
        self._reconnecting = False

    async def connect(self) -> None:
        """Connect and start listening. Reconnects automatically on failure.

        Uses a flag to prevent concurrent reconnection attempts.
        """
        if self._reconnecting:
            logger.debug("websocket_connect_already_in_progress")
            return
        self._reconnecting = True
        self._running = True
        try:
            while self._running:
                try:
                    async with websockets.connect(
                        self.url,
                        ping_interval=30,
                        ping_timeout=10,
                        close_timeout=5,
                    ) as ws:
                        self._ws = ws
                        self._reconnect_delay = 1.0
                        logger.info("websocket_connected", url=self.url)

                        # Re-subscribe to assets
                        for asset_id in self._subscribed_assets:
                            await self._send_subscribe(asset_id)

                        # Listen for messages
                        async for raw_msg in ws:
                            await self._handle_message(raw_msg)

                except ConnectionClosed as e:
                    logger.warning("websocket_closed", code=e.code, reason=e.reason)
                except Exception:
                    logger.exception("websocket_error")

                if not self._running:
                    break

                # Exponential backoff
                logger.info("websocket_reconnecting", delay=self._reconnect_delay)
                await asyncio.sleep(self._reconnect_delay)
                self._reconnect_delay = min(
                    self._reconnect_delay * 2, self._max_reconnect_delay
                )
        finally:
            self._reconnecting = False

    async def disconnect(self) -> None:
        """Gracefully disconnect."""
        self._running = False
        if self._ws:
            await self._ws.close()
            self._ws = None
        logger.info("websocket_disconnected")

    async def subscribe(self, asset_id: str) -> None:
        """Subscribe to updates for a specific asset (token ID)."""
        self._subscribed_assets.add(asset_id)
        if self._ws:
            await self._send_subscribe(asset_id)

    async def unsubscribe(self, asset_id: str) -> None:
        """Unsubscribe from an asset."""
        self._subscribed_assets.discard(asset_id)
        if self._ws:
            try:
                msg = json.dumps({
                    "type": "unsubscribe",
                    "channel": "market",
                    "assets_ids": [asset_id],
                })
                await self._ws.send(msg)
            except Exception:
                pass

    async def _send_subscribe(self, asset_id: str) -> None:
        """Send subscription message for an asset."""
        try:
            msg = json.dumps({
                "type": "subscribe",
                "channel": "market",
                "assets_ids": [asset_id],
            })
            await self._ws.send(msg)
            logger.debug("ws_subscribed", asset_id=asset_id)
        except Exception:
            logger.warning("ws_subscribe_failed", asset_id=asset_id)

    async def _handle_message(self, raw_msg: str) -> None:
        """Process an incoming WebSocket message."""
        try:
            data = json.loads(raw_msg)
        except json.JSONDecodeError:
            return

        msg_type = data.get("type", "")

        if msg_type == "price_change":
            await self._handle_price_change(data)
        elif msg_type == "trade":
            await self._handle_trade(data)

    async def _handle_price_change(self, data: dict) -> None:
        """Handle a price change event."""
        asset_id = data.get("asset_id", "")
        new_price = float(data.get("price", 0))

        old_price = self._last_prices.get(asset_id, new_price)
        self._last_prices[asset_id] = new_price

        if self.on_price_change and old_price != new_price:
            try:
                await self.on_price_change(asset_id, old_price, new_price)
            except Exception:
                logger.warning("price_change_handler_error", asset_id=asset_id)

    async def _handle_trade(self, data: dict) -> None:
        """Handle a trade event."""
        if not self.on_trade:
            return

        try:
            event = TradeEvent(
                market_id=data.get("market", ""),
                asset_id=data.get("asset_id", ""),
                side=data.get("side", ""),
                price=float(data.get("price", 0)),
                size=float(data.get("size", 0)),
                timestamp=datetime.utcnow(),
            )
            await self.on_trade(event)
        except Exception:
            logger.warning("trade_handler_error")

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and self._ws.open
