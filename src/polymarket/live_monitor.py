"""Live market monitor — WebSocket integration for real-time price alerts.

Subscribes to top markets via WebSocket and detects significant price movements.
Triggers alerts and optional rapid re-predictions on large moves.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone

import structlog

from config.settings import settings
from src.polymarket.websocket_client import WebSocketClient

logger = structlog.get_logger()


class LiveMonitor:
    """Monitors top markets via WebSocket for significant price movements."""

    def __init__(
        self,
        telegram_bot=None,
        price_change_threshold: float = 0.05,
        rapid_reprediction: bool = False,
        window_seconds: int = 300,
        max_subscriptions: int = 50,
    ):
        """
        Args:
            telegram_bot: Telegram bot instance for sending alerts
            price_change_threshold: Min price change to trigger alert (0.05 = 5%)
            rapid_reprediction: Whether to trigger re-prediction on large moves
            window_seconds: Time window for detecting significant moves
            max_subscriptions: Max number of markets to subscribe to
        """
        self.telegram_bot = telegram_bot
        self.threshold = price_change_threshold
        self.rapid_reprediction = rapid_reprediction
        self.window_seconds = window_seconds
        self.max_subscriptions = max_subscriptions

        self._ws_client: WebSocketClient | None = None
        self._price_history: dict[str, list[tuple[float, float]]] = {}  # asset_id → [(timestamp, price)]
        self._asset_to_market: dict[str, str] = {}  # asset_id → market condition_id
        self._market_questions: dict[str, str] = {}  # condition_id → question
        self._running = False
        self._alert_cooldown: dict[str, float] = {}  # market_id → last alert timestamp

    async def start(self) -> None:
        """Start the live monitor: subscribe to top markets and listen."""
        self._running = True

        self._ws_client = WebSocketClient(
            on_price_change=self._on_price_change,
            on_trade=None,
        )

        # Subscribe to top markets
        await self._refresh_subscriptions()

        # Start WebSocket connection in background
        logger.info("live_monitor_starting", threshold=self.threshold)
        await self._ws_client.connect()

    async def stop(self) -> None:
        """Stop the live monitor."""
        self._running = False
        if self._ws_client:
            await self._ws_client.disconnect()
        logger.info("live_monitor_stopped")

    async def _refresh_subscriptions(self) -> None:
        """Subscribe to top markets by volume."""
        try:
            from src.storage.database import async_session
            from src.storage.repositories import MarketRepo

            async with async_session() as session:
                repo = MarketRepo(session)
                markets = await repo.get_trending(limit=self.max_subscriptions)

            for market in markets:
                tokens = json.loads(market.tokens_json) if market.tokens_json else []
                for token in tokens:
                    if isinstance(token, dict):
                        asset_id = token.get("token_id", "")
                        if asset_id and self._ws_client:
                            await self._ws_client.subscribe(asset_id)
                            self._asset_to_market[asset_id] = market.condition_id
                            self._market_questions[market.condition_id] = market.question

            logger.info(
                "ws_subscriptions_refreshed",
                markets=len(markets),
                assets=len(self._asset_to_market),
            )
        except Exception:
            logger.exception("ws_subscription_refresh_failed")

    async def _on_price_change(
        self, asset_id: str, old_price: float, new_price: float
    ) -> None:
        """Handle a price change event from WebSocket."""
        now = time.time()

        # Track price history
        if asset_id not in self._price_history:
            self._price_history[asset_id] = []

        self._price_history[asset_id].append((now, new_price))

        # Prune old entries
        cutoff = now - self.window_seconds
        self._price_history[asset_id] = [
            (t, p) for t, p in self._price_history[asset_id] if t > cutoff
        ]

        # Check for significant move within window
        history = self._price_history[asset_id]
        if len(history) < 2:
            return

        window_start_price = history[0][1]
        price_change = abs(new_price - window_start_price)

        if price_change < self.threshold:
            return

        market_id = self._asset_to_market.get(asset_id)
        if not market_id:
            return

        # Cooldown: don't alert for same market within 10 minutes
        last_alert = self._alert_cooldown.get(market_id, 0)
        if now - last_alert < 600:
            return
        self._alert_cooldown[market_id] = now

        direction = "UP" if new_price > window_start_price else "DOWN"
        change_pct = price_change * 100
        question = self._market_questions.get(market_id, "Unknown market")

        logger.info(
            "significant_price_move",
            market_id=market_id,
            direction=direction,
            change=f"{change_pct:.1f}%",
            window=f"{self.window_seconds}s",
            new_price=f"{new_price:.3f}",
        )

        # Send alert to subscribers
        await self._send_move_alert(market_id, question, direction, change_pct, new_price)

        # Optionally trigger rapid re-prediction
        if self.rapid_reprediction and change_pct >= self.threshold * 200:
            asyncio.create_task(self._trigger_reprediction(market_id))

    async def _send_move_alert(
        self,
        market_id: str,
        question: str,
        direction: str,
        change_pct: float,
        new_price: float,
    ) -> None:
        """Send price movement alert to subscribed users."""
        if not self.telegram_bot:
            return

        try:
            from src.storage.database import async_session
            from src.storage.repositories import AlertRepo

            emoji = "\u26a1"
            text = (
                f"{emoji} <b>Significant Price Move</b>\n\n"
                f"{question}\n\n"
                f"Direction: {direction} {change_pct:.1f}%\n"
                f"New price: {new_price:.1%}\n"
                f"Detected in: {self.window_seconds}s window"
            )

            # Find users with alerts for this market
            async with async_session() as session:
                repo = AlertRepo(session)
                alerts = await repo.get_active()

                for alert in alerts:
                    if alert.market_id == market_id:
                        try:
                            await self.telegram_bot.send_message(
                                chat_id=alert.chat_id,
                                text=text,
                                parse_mode="HTML",
                            )
                        except Exception:
                            pass
        except Exception:
            logger.warning("move_alert_send_failed", market_id=market_id)

    async def _trigger_reprediction(self, market_id: str) -> None:
        """Trigger a rapid re-prediction for a market with significant move."""
        try:
            from src.agents.consensus import run_consensus_prediction

            logger.info("rapid_reprediction_triggered", market_id=market_id)
            await run_consensus_prediction(market_id)
        except Exception:
            logger.warning("rapid_reprediction_failed", market_id=market_id)


async def start_live_monitor(telegram_bot=None) -> LiveMonitor:
    """Create and start a LiveMonitor instance.

    Call this from main.py to run WebSocket monitoring alongside the bot.
    """
    monitor = LiveMonitor(
        telegram_bot=telegram_bot,
        price_change_threshold=getattr(settings, "ws_price_change_threshold", 0.05),
        rapid_reprediction=getattr(settings, "ws_rapid_reprediction", False),
    )
    asyncio.create_task(monitor.start())
    return monitor
