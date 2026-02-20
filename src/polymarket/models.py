"""Pydantic models for Polymarket API data."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class MarketStatus(str, Enum):
    ACTIVE = "active"
    CLOSED = "closed"
    RESOLVED = "resolved"


class MarketOutcome(str, Enum):
    YES = "Yes"
    NO = "No"


class Token(BaseModel):
    token_id: str
    outcome: str
    price: float = 0.0
    winner: bool = False


class Market(BaseModel):
    """Represents a single Polymarket binary market."""

    condition_id: str
    question: str
    description: str = ""
    category: str = ""
    end_date: datetime | None = None
    active: bool = True
    closed: bool = False
    resolved: bool = False
    tokens: list[Token] = Field(default_factory=list)
    volume: float = 0.0
    volume_24h: float = 0.0
    liquidity: float = 0.0
    slug: str = ""
    image: str = ""
    icon: str = ""
    tags: list[str] = Field(default_factory=list)

    @property
    def yes_price(self) -> float:
        for t in self.tokens:
            if t.outcome.lower() == "yes":
                return t.price
        return 0.0

    @property
    def no_price(self) -> float:
        for t in self.tokens:
            if t.outcome.lower() == "no":
                return t.price
        return 0.0

    @property
    def polymarket_url(self) -> str:
        if self.slug:
            return f"https://polymarket.com/event/{self.slug}"
        return f"https://polymarket.com"


class Event(BaseModel):
    """A Polymarket event grouping multiple markets."""

    id: str
    slug: str
    title: str
    description: str = ""
    category: str = ""
    markets: list[Market] = Field(default_factory=list)
    volume: float = 0.0
    liquidity: float = 0.0
    start_date: datetime | None = None
    end_date: datetime | None = None


class OrderBookEntry(BaseModel):
    price: float
    size: float


class OrderBook(BaseModel):
    market_id: str
    asset_id: str
    bids: list[OrderBookEntry] = Field(default_factory=list)
    asks: list[OrderBookEntry] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    @property
    def best_bid(self) -> float:
        return self.bids[0].price if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0].price if self.asks else 0.0

    @property
    def spread(self) -> float:
        if self.best_bid and self.best_ask:
            return self.best_ask - self.best_bid
        return 0.0

    @property
    def midpoint(self) -> float:
        if self.best_bid and self.best_ask:
            return (self.best_bid + self.best_ask) / 2
        return 0.0


class PriceSnapshot(BaseModel):
    """A point-in-time price record."""

    market_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    yes_price: float = 0.0
    no_price: float = 0.0
    volume_24h: float = 0.0
    liquidity: float = 0.0
    spread: float = 0.0
    midpoint: float = 0.0


class PriceHistory(BaseModel):
    """Historical price data for a market."""

    market_id: str
    history: list[dict] = Field(default_factory=list)  # [{t: timestamp, p: price}, ...]


class TradeEvent(BaseModel):
    """Real-time trade event from WebSocket."""

    market_id: str
    asset_id: str
    side: str  # BUY / SELL
    price: float
    size: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)
