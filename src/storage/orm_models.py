"""SQLAlchemy ORM models for the poly_agent database."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class MarketRow(Base):
    __tablename__ = "markets"

    condition_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="")
    category: Mapped[str] = mapped_column(String(100), default="", index=True)
    slug: Mapped[str] = mapped_column(String(500), default="")
    end_date: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    closed: Mapped[bool] = mapped_column(Boolean, default=False)
    resolved: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    volume: Mapped[float] = mapped_column(Float, default=0)
    volume_24h: Mapped[float] = mapped_column(Float, default=0)
    liquidity: Mapped[float] = mapped_column(Float, default=0)
    yes_price: Mapped[float] = mapped_column(Float, default=0)
    no_price: Mapped[float] = mapped_column(Float, default=0)
    image: Mapped[str] = mapped_column(String(500), default="")
    tags: Mapped[str] = mapped_column(Text, default="")  # JSON-encoded list
    tokens_json: Mapped[str] = mapped_column(Text, default="[]")  # JSON-encoded tokens
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    # Relationships
    price_snapshots: Mapped[list[PriceSnapshotRow]] = relationship(back_populates="market")
    predictions: Mapped[list[PredictionRow]] = relationship(back_populates="market")


class PriceSnapshotRow(Base):
    __tablename__ = "price_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    market_id: Mapped[str] = mapped_column(
        String(255), ForeignKey("markets.condition_id"), index=True
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), index=True)
    yes_price: Mapped[float] = mapped_column(Float, default=0)
    no_price: Mapped[float] = mapped_column(Float, default=0)
    volume_24h: Mapped[float] = mapped_column(Float, default=0)
    liquidity: Mapped[float] = mapped_column(Float, default=0)
    spread: Mapped[float] = mapped_column(Float, default=0)
    midpoint: Mapped[float] = mapped_column(Float, default=0)

    market: Mapped[MarketRow] = relationship(back_populates="price_snapshots")

    __table_args__ = (Index("ix_snapshots_market_time", "market_id", "timestamp"),)


class PredictionRow(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    market_id: Mapped[str] = mapped_column(
        String(255), ForeignKey("markets.condition_id"), index=True
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    predicted_prob: Mapped[float] = mapped_column(Float, nullable=False)
    market_price_at_prediction: Mapped[float] = mapped_column(Float, default=0)
    edge: Mapped[float] = mapped_column(Float, default=0)
    confidence: Mapped[str] = mapped_column(String(20), default="MEDIUM")  # HIGH/MEDIUM/LOW
    reasoning: Mapped[str] = mapped_column(Text, default="")
    key_factors: Mapped[str] = mapped_column(Text, default="[]")  # JSON list
    sources: Mapped[str] = mapped_column(Text, default="[]")  # JSON list
    forecaster_estimates: Mapped[str] = mapped_column(Text, default="[]")  # JSON list of 3
    model_used: Mapped[str] = mapped_column(String(100), default="")
    cost_usd: Mapped[float] = mapped_column(Float, default=0)
    resolved: Mapped[bool] = mapped_column(Boolean, default=False)
    parent_prediction_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("predictions.id"), nullable=True, default=None
    )

    market: Mapped[MarketRow] = relationship(back_populates="predictions")
    score: Mapped[PredictionScoreRow | None] = relationship(back_populates="prediction")


class PredictionScoreRow(Base):
    __tablename__ = "prediction_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("predictions.id"), unique=True, index=True
    )
    brier_score: Mapped[float] = mapped_column(Float, nullable=False)
    outcome: Mapped[int] = mapped_column(Integer, nullable=False)  # 1=YES, 0=NO
    resolved_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    prediction: Mapped[PredictionRow] = relationship(back_populates="score")


class SubscriberRow(Base):
    __tablename__ = "subscribers"

    chat_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(255), default="")
    joined_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    categories: Mapped[str] = mapped_column(Text, default="[]")  # JSON list of preferred cats
    alert_threshold: Mapped[float] = mapped_column(Float, default=10.0)
    timezone: Mapped[str] = mapped_column(String(50), default="UTC")
    digest_enabled: Mapped[bool] = mapped_column(Boolean, default=True)

    alerts: Mapped[list[AlertRow]] = relationship(back_populates="subscriber")
    watched_markets: Mapped[list[WatchedMarketRow]] = relationship(back_populates="subscriber")


class AlertRow(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(Integer, ForeignKey("subscribers.chat_id"), index=True)
    market_id: Mapped[str] = mapped_column(
        String(255), ForeignKey("markets.condition_id", ondelete="CASCADE"), index=True
    )
    threshold_pct: Mapped[float] = mapped_column(Float, default=10.0)
    direction: Mapped[str] = mapped_column(String(10), default="both")  # up/down/both
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    last_triggered: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_price: Mapped[float] = mapped_column(Float, default=0)
    cooldown_seconds: Mapped[int] = mapped_column(Integer, default=3600)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    subscriber: Mapped[SubscriberRow] = relationship(back_populates="alerts")


class WatchedMarketRow(Base):
    __tablename__ = "watched_markets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(Integer, ForeignKey("subscribers.chat_id"), index=True)
    market_id: Mapped[str] = mapped_column(
        String(255), ForeignKey("markets.condition_id", ondelete="CASCADE"), index=True
    )
    added_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    subscriber: Mapped[SubscriberRow] = relationship(back_populates="watched_markets")

    __table_args__ = (Index("ix_watched_user_market", "chat_id", "market_id", unique=True),)


class NewsArticleRow(Base):
    __tablename__ = "news_articles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    url: Mapped[str] = mapped_column(String(1000), unique=True, index=True)
    title: Mapped[str] = mapped_column(Text, default="")
    source: Mapped[str] = mapped_column(String(255), default="")
    published_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    category: Mapped[str] = mapped_column(String(100), default="")
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    chromadb_collection: Mapped[str] = mapped_column(String(100), default="news")


class PredictionReflectionRow(Base):
    __tablename__ = "prediction_reflections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("predictions.id"), index=True
    )
    market_question: Mapped[str] = mapped_column(Text, default="")
    predicted_prob: Mapped[float] = mapped_column(Float, default=0)
    outcome: Mapped[int] = mapped_column(Integer, default=0)
    brier_score: Mapped[float] = mapped_column(Float, default=0)
    lesson: Mapped[str] = mapped_column(Text, default="")
    error_type: Mapped[str] = mapped_column(String(50), default="")  # overconfident/underconfident/calibrated
    category: Mapped[str] = mapped_column(String(100), default="", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ForecasterScoreRow(Base):
    __tablename__ = "forecaster_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("predictions.id"), index=True
    )
    perspective: Mapped[str] = mapped_column(String(50), index=True)  # base_rate/news_driven/market_signal
    estimated_prob: Mapped[float] = mapped_column(Float, nullable=False)
    outcome: Mapped[int] = mapped_column(Integer, nullable=False)
    brier_score: Mapped[float] = mapped_column(Float, nullable=False)
    category: Mapped[str] = mapped_column(String(100), default="", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class EpisodeRow(Base):
    __tablename__ = "episodes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("predictions.id"), index=True
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    predicted_prob: Mapped[float] = mapped_column(Float, nullable=False)
    outcome: Mapped[int] = mapped_column(Integer, nullable=False)
    brier_score: Mapped[float] = mapped_column(Float, nullable=False)
    lesson: Mapped[str] = mapped_column(Text, default="")
    category: Mapped[str] = mapped_column(String(100), default="", index=True)
    embedding: Mapped[str] = mapped_column(Text, default="")  # JSON-encoded float list
    keywords: Mapped[str] = mapped_column(Text, default="[]")  # JSON list of extracted keywords
    tags: Mapped[str] = mapped_column(Text, default="[]")  # JSON list of semantic tags
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    # Relationships for knowledge graph links
    # Use "all, delete" (not "delete-orphan") to avoid cascade explosion
    # when bidirectional links exist between episodes
    links_from: Mapped[list[MemoryLinkRow]] = relationship(
        "MemoryLinkRow",
        foreign_keys="MemoryLinkRow.source_episode_id",
        back_populates="source_episode",
        cascade="all, delete",
        passive_deletes=True,
    )
    links_to: Mapped[list[MemoryLinkRow]] = relationship(
        "MemoryLinkRow",
        foreign_keys="MemoryLinkRow.target_episode_id",
        back_populates="target_episode",
        cascade="all, delete",
        passive_deletes=True,
    )


class MemoryLinkRow(Base):
    """Bidirectional links between episodes for knowledge graph traversal.

    Inspired by A-MEM (NeurIPS 2025) Zettelkasten approach -- each episode
    is linked to related episodes for multi-hop reasoning.
    """

    __tablename__ = "memory_links"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_episode_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("episodes.id"), index=True
    )
    target_episode_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("episodes.id"), index=True
    )
    link_type: Mapped[str] = mapped_column(
        String(50), default="similar"
    )  # similar, causal, temporal, category
    strength: Mapped[float] = mapped_column(Float, default=0.0)  # similarity/relevance score
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    source_episode: Mapped[EpisodeRow] = relationship(
        "EpisodeRow", foreign_keys=[source_episode_id], back_populates="links_from"
    )
    target_episode: Mapped[EpisodeRow] = relationship(
        "EpisodeRow", foreign_keys=[target_episode_id], back_populates="links_to"
    )

    __table_args__ = (
        Index("ix_memory_links_src_tgt", "source_episode_id", "target_episode_id", unique=True),
    )


class MarketCorrelationRow(Base):
    """Tracks price correlation between related markets.

    Enables cross-market reasoning: if market A moves, what does
    that imply for correlated market B?
    """

    __tablename__ = "market_correlations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    market_a_id: Mapped[str] = mapped_column(String(255), index=True)
    market_b_id: Mapped[str] = mapped_column(String(255), index=True)
    correlation: Mapped[float] = mapped_column(Float, default=0.0)  # Pearson correlation [-1, 1]
    sample_size: Mapped[int] = mapped_column(Integer, default=0)
    last_updated: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    __table_args__ = (
        Index("ix_corr_markets", "market_a_id", "market_b_id", unique=True),
    )


class BenchmarkRunRow(Base):
    """Tracks benchmarking runs for performance measurement over time."""

    __tablename__ = "benchmark_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_date: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), index=True)
    total_predictions: Mapped[int] = mapped_column(Integer, default=0)
    scored_predictions: Mapped[int] = mapped_column(Integer, default=0)
    avg_brier_score: Mapped[float] = mapped_column(Float, default=0)
    median_brier_score: Mapped[float] = mapped_column(Float, default=0)
    calibration_error: Mapped[float] = mapped_column(Float, default=0)  # ECE
    avg_log_loss: Mapped[float] = mapped_column(Float, default=0)
    market_baseline_brier: Mapped[float] = mapped_column(Float, default=0)  # market price as predictor
    edge_over_market: Mapped[float] = mapped_column(Float, default=0)
    category_breakdown: Mapped[str] = mapped_column(Text, default="{}")  # JSON
    report: Mapped[str] = mapped_column(Text, default="")


class CostTrackingRow(Base):
    __tablename__ = "cost_tracking"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date: Mapped[str] = mapped_column(String(10), index=True)  # YYYY-MM-DD
    model: Mapped[str] = mapped_column(String(100))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_cost_usd: Mapped[float] = mapped_column(Float, default=0)
    call_count: Mapped[int] = mapped_column(Integer, default=0)
