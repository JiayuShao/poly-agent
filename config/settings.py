"""Application settings loaded from environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Anthropic
    anthropic_api_key: str = ""
    daily_cost_limit_usd: float = 10.0
    max_opus_calls_per_day: int = 50

    # Telegram
    telegram_bot_token: str = ""
    telegram_channel_id: str = "@polymarket_ai_channel"

    # Database
    database_url: str = f"sqlite+aiosqlite:///{ROOT_DIR / 'data' / 'poly_agent.db'}"

    # ChromaDB
    chroma_persist_dir: str = str(ROOT_DIR / "data" / "chromadb")

    # External APIs
    tavily_api_key: str = ""
    news_api_key: str = ""

    # Polymarket API endpoints (no auth needed for reads)
    gamma_api_url: str = "https://gamma-api.polymarket.com"
    clob_api_url: str = "https://clob.polymarket.com"
    ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"

    # WebSocket live monitoring
    ws_enabled: bool = False
    ws_price_change_threshold: float = 0.05  # 5% move triggers alert
    ws_rapid_reprediction: bool = False  # Re-predict on large moves
    ws_max_subscriptions: int = 50

    # Scheduling intervals (seconds)
    market_sync_interval: int = 300  # 5 min
    price_snapshot_interval: int = 60  # 1 min
    alert_check_interval: int = 30
    news_ingest_interval: int = 1800  # 30 min
    prediction_interval: int = 21600  # 6 hours
    resolve_interval: int = 3600  # 1 hour
    health_check_interval: int = 300  # 5 min

    # Daily digest settings
    digest_prediction_count: int = 10
    digest_edge_threshold: float = 0.10
    digest_time_hour: int = 8
    digest_time_minute: int = 0
    digest_prediction_lead_minutes: int = 60
    prediction_job_enabled: bool = False

    # Logging
    log_level: str = "INFO"

    # Model names
    model_haiku: str = Field(default="claude-haiku-4-5-20251001")
    model_sonnet: str = Field(default="claude-sonnet-4-20250514")
    model_opus: str = Field(default="claude-opus-4-20250514")


settings = Settings()
