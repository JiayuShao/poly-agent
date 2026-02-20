"""Tests for the intelligence enhancement features (Phases A + B)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.storage.orm_models import (
    Base,
    EpisodeRow,
    ForecasterScoreRow,
    MarketRow,
    PredictionReflectionRow,
    PredictionRow,
    PredictionScoreRow,
)


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
async def db_session():
    """Create an in-memory SQLite database for testing."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield session

    await engine.dispose()


@pytest.fixture
def sample_market(db_session):
    """Create a sample market row."""
    return MarketRow(
        condition_id="test-market-001",
        question="Will Bitcoin exceed $100k by end of Q1 2026?",
        description="Test market",
        category="crypto",
        end_date=datetime.now(timezone.utc) + timedelta(days=30),
        active=True,
        closed=False,
        resolved=False,
        volume=1_000_000,
        volume_24h=50_000,
        liquidity=200_000,
        yes_price=0.65,
        no_price=0.35,
        tags='["crypto", "bitcoin"]',
        tokens_json='[{"token_id": "t1", "outcome": "Yes", "price": 0.65, "winner": false}]',
    )


# ── A4: Calibration Chart ────────────────────────────────────────────────


class TestCalibrationBuckets:
    def test_basic_bucketing(self):
        from src.scoring.calibration import compute_calibration_buckets

        predictions = [
            (0.1, 0), (0.15, 0), (0.2, 1),
            (0.5, 1), (0.55, 0), (0.5, 1),
            (0.9, 1), (0.85, 1), (0.95, 1),
        ]
        buckets = compute_calibration_buckets(predictions, num_buckets=5)

        assert len(buckets) == 5
        # All buckets should have bin_center, predicted_avg, observed_freq, count
        for b in buckets:
            assert "bin_center" in b
            assert "predicted_avg" in b
            assert "observed_freq" in b
            assert "count" in b

    def test_empty_predictions(self):
        from src.scoring.calibration import compute_calibration_buckets

        buckets = compute_calibration_buckets([], num_buckets=5)
        assert len(buckets) == 5
        assert all(b["count"] == 0 for b in buckets)

    def test_perfect_calibration(self):
        from src.scoring.calibration import compute_calibration_buckets

        # Perfectly calibrated: 90% predictions resolve YES 90% of the time
        predictions = [(0.9, 1)] * 9 + [(0.9, 0)] * 1
        buckets = compute_calibration_buckets(predictions, num_buckets=10)

        # The 80-90% bucket should have observed_freq close to 0.9
        bucket_90 = [b for b in buckets if 0.8 <= b["bin_center"] <= 0.95]
        assert len(bucket_90) >= 1
        filled = [b for b in bucket_90 if b["count"] > 0]
        assert len(filled) >= 1
        assert abs(filled[0]["observed_freq"] - 0.9) < 0.05

    def test_chart_generation(self):
        from src.scoring.calibration import compute_calibration_buckets, generate_calibration_chart

        predictions = [(0.3, 0), (0.5, 1), (0.7, 1), (0.9, 1)]
        buckets = compute_calibration_buckets(predictions, num_buckets=5)
        chart = generate_calibration_chart(buckets)

        assert isinstance(chart, BytesIO)
        assert chart.name == "calibration.png"
        # Should have PNG content
        content = chart.read()
        assert len(content) > 1000  # A PNG chart should be at least 1KB
        assert content[:4] == b"\x89PNG"


# ── A1: Calibration Feedback Loop ────────────────────────────────────────


class TestCalibrationFeedback:
    def test_get_calibration_adjustments_empty(self):
        from src.scoring.calibration import get_calibration_adjustments

        # With empty cache, should return empty string
        result = get_calibration_adjustments()
        assert result == ""

    def test_get_calibration_adjustments_with_data(self):
        from src.scoring.calibration import _calibration_cache, get_calibration_adjustments

        # Manually populate cache
        _calibration_cache["buckets"] = [
            {"bin_center": 0.1, "predicted_avg": 0.12, "observed_freq": 0.25, "count": 8},
            {"bin_center": 0.3, "predicted_avg": 0.28, "observed_freq": 0.30, "count": 5},
            {"bin_center": 0.5, "predicted_avg": 0.52, "observed_freq": 0.45, "count": 10},
            {"bin_center": 0.7, "predicted_avg": 0.68, "observed_freq": 0.72, "count": 7},
            {"bin_center": 0.9, "predicted_avg": 0.88, "observed_freq": 0.80, "count": 6},
        ]
        _calibration_cache["timestamp"] = 0  # Force refresh in next call if needed

        result = get_calibration_adjustments()
        assert "Historical calibration" in result
        assert "N=36" in result
        assert "underconfident" in result  # 10% predicted → 25% observed

        # Cleanup
        _calibration_cache["buckets"] = []
        _calibration_cache["timestamp"] = 0

    def test_apply_calibration_adjustment_no_data(self):
        from src.scoring.calibration import apply_calibration_adjustment

        result = apply_calibration_adjustment(0.5)
        assert result is None

    def test_apply_calibration_adjustment_with_data(self):
        from src.scoring.calibration import _calibration_cache, apply_calibration_adjustment

        # Simulate overconfident system: predicts high, outcomes lower
        _calibration_cache["buckets"] = [
            {"bin_center": 0.1, "predicted_avg": 0.1, "observed_freq": 0.15, "count": 10},
            {"bin_center": 0.3, "predicted_avg": 0.3, "observed_freq": 0.25, "count": 10},
            {"bin_center": 0.5, "predicted_avg": 0.5, "observed_freq": 0.40, "count": 10},
            {"bin_center": 0.7, "predicted_avg": 0.7, "observed_freq": 0.55, "count": 10},
            {"bin_center": 0.9, "predicted_avg": 0.9, "observed_freq": 0.80, "count": 10},
        ]
        _calibration_cache["timestamp"] = 0

        result = apply_calibration_adjustment(0.7)
        assert result is not None
        # Should be pulled lower (toward observed 0.55), blended 70/30
        # 0.7 * 0.7 + 0.3 * 0.55 = 0.49 + 0.165 = 0.655
        assert 0.60 < result < 0.70

        # Cleanup
        _calibration_cache["buckets"] = []
        _calibration_cache["timestamp"] = 0


# ── A3: Forecaster Diversity ─────────────────────────────────────────────


class TestForecasterDiversity:
    def test_forecaster_temperature(self):
        from src.agents.workers.forecaster import Forecaster

        f1 = Forecaster("base_rate", temperature=0.5)
        f2 = Forecaster("news_driven", temperature=0.7)
        f3 = Forecaster("market_signal", temperature=0.4)

        assert f1.temperature == 0.5
        assert f2.temperature == 0.7
        assert f3.temperature == 0.4

    def test_forecaster_default_temperature(self):
        from src.agents.workers.forecaster import Forecaster

        f = Forecaster("base_rate")
        assert f.temperature == 0.7

    def test_base_rate_prompt_no_news(self):
        from src.agents.prompts.system_prompts import FORECASTER_BASE_RATE

        assert "do NOT receive news" in FORECASTER_BASE_RATE
        assert "uncontaminated" in FORECASTER_BASE_RATE


# ── A2: Reflection System ────────────────────────────────────────────────


class TestReflectionSystem:
    async def test_reflection_repo_create(self, db_session):
        from src.storage.repositories import ReflectionRepo

        repo = ReflectionRepo(db_session)

        # Need a prediction first
        pred = PredictionRow(
            market_id="test-001",
            predicted_prob=0.7,
            market_price_at_prediction=0.6,
            edge=0.1,
            confidence="HIGH",
        )
        db_session.add(pred)
        await db_session.flush()

        reflection = await repo.create(
            prediction_id=pred.id,
            market_question="Will X happen?",
            predicted_prob=0.7,
            outcome=0,
            brier_score=0.49,
            lesson="Overconfident on insufficient evidence",
            error_type="overconfident",
            category="politics",
        )

        assert reflection.id is not None
        assert reflection.lesson == "Overconfident on insufficient evidence"
        assert reflection.error_type == "overconfident"

    async def test_reflection_repo_get_similar(self, db_session):
        from src.storage.repositories import ReflectionRepo

        repo = ReflectionRepo(db_session)

        pred = PredictionRow(
            market_id="test-002",
            predicted_prob=0.8,
        )
        db_session.add(pred)
        await db_session.flush()

        await repo.create(
            prediction_id=pred.id,
            market_question="Will Bitcoin reach $100k by March?",
            predicted_prob=0.8,
            outcome=0,
            brier_score=0.64,
            lesson="Crypto predictions are inherently volatile",
            error_type="overconfident",
        )
        await db_session.commit()

        results = await repo.get_similar("Will Bitcoin hit $150k by June?")
        assert len(results) >= 1
        assert "volatile" in results[0].lesson


# ── B2: Temporal Reasoning ───────────────────────────────────────────────


class TestTemporalReasoning:
    def test_no_end_date(self):
        from src.agents.temporal import compute_temporal_context

        market = MagicMock()
        market.end_date = None
        assert compute_temporal_context(market) == ""

    def test_imminent(self):
        from src.agents.temporal import compute_temporal_context

        market = MagicMock()
        market.end_date = datetime.now(timezone.utc) + timedelta(hours=3)
        result = compute_temporal_context(market)
        assert "IMMINENT" in result
        assert "priced in" in result

    def test_very_short(self):
        from src.agents.temporal import compute_temporal_context

        market = MagicMock()
        market.end_date = datetime.now(timezone.utc) + timedelta(hours=18)
        result = compute_temporal_context(market)
        assert "VERY_SHORT" in result

    def test_short(self):
        from src.agents.temporal import compute_temporal_context

        market = MagicMock()
        market.end_date = datetime.now(timezone.utc) + timedelta(days=5)
        result = compute_temporal_context(market)
        assert "SHORT" in result
        assert "days remaining" in result

    def test_medium(self):
        from src.agents.temporal import compute_temporal_context

        market = MagicMock()
        market.end_date = datetime.now(timezone.utc) + timedelta(days=20)
        result = compute_temporal_context(market)
        assert "MEDIUM" in result

    def test_long(self):
        from src.agents.temporal import compute_temporal_context

        market = MagicMock()
        market.end_date = datetime.now(timezone.utc) + timedelta(days=60)
        result = compute_temporal_context(market)
        assert "LONG" in result

    def test_very_long(self):
        from src.agents.temporal import compute_temporal_context

        market = MagicMock()
        market.end_date = datetime.now(timezone.utc) + timedelta(days=200)
        result = compute_temporal_context(market)
        assert "VERY_LONG" in result
        assert "base rates" in result

    def test_past_end_date(self):
        from src.agents.temporal import compute_temporal_context

        market = MagicMock()
        market.end_date = datetime.now(timezone.utc) - timedelta(hours=2)
        result = compute_temporal_context(market)
        assert "PASSED" in result

    def test_naive_datetime_handling(self):
        from src.agents.temporal import compute_temporal_context

        market = MagicMock()
        # Naive datetime (no tzinfo) — should still work
        market.end_date = datetime.utcnow() + timedelta(days=10)
        result = compute_temporal_context(market)
        assert "SHORT" in result or "MEDIUM" in result


# ── B4: Forecaster Score Repo ────────────────────────────────────────────


class TestForecasterScoreRepo:
    async def test_create_and_query(self, db_session):
        from src.storage.repositories import ForecasterScoreRepo

        repo = ForecasterScoreRepo(db_session)

        pred = PredictionRow(market_id="test-003", predicted_prob=0.6)
        db_session.add(pred)
        await db_session.flush()

        await repo.create(
            prediction_id=pred.id,
            perspective="base_rate",
            estimated_prob=0.55,
            outcome=1,
            brier_score=0.2025,
            category="crypto",
        )
        await db_session.commit()

        result = await db_session.execute(
            select(ForecasterScoreRow).where(ForecasterScoreRow.perspective == "base_rate")
        )
        scores = result.scalars().all()
        assert len(scores) == 1
        assert scores[0].estimated_prob == 0.55

    async def test_optimal_weights_insufficient_data(self, db_session):
        from src.storage.repositories import ForecasterScoreRepo

        repo = ForecasterScoreRepo(db_session)
        weights = await repo.get_optimal_weights()

        # With no data, should return equal weights
        assert abs(weights["base_rate"] - 1 / 3) < 0.01
        assert abs(weights["news_driven"] - 1 / 3) < 0.01
        assert abs(weights["market_signal"] - 1 / 3) < 0.01

    async def test_optimal_weights_with_data(self, db_session):
        from src.storage.repositories import ForecasterScoreRepo

        repo = ForecasterScoreRepo(db_session)

        # Create enough scores (10+) for two perspectives
        for i in range(12):
            pred = PredictionRow(market_id=f"test-w-{i}", predicted_prob=0.5)
            db_session.add(pred)
            await db_session.flush()

            # base_rate: good (low brier)
            await repo.create(
                prediction_id=pred.id,
                perspective="base_rate",
                estimated_prob=0.5,
                outcome=1 if i % 2 == 0 else 0,
                brier_score=0.10,
            )
            # news_driven: poor (high brier)
            await repo.create(
                prediction_id=pred.id,
                perspective="news_driven",
                estimated_prob=0.5,
                outcome=1 if i % 2 == 0 else 0,
                brier_score=0.40,
            )

        await db_session.commit()

        weights = await repo.get_optimal_weights()
        # base_rate should have higher weight (lower brier)
        assert weights["base_rate"] > weights["news_driven"]


# ── B1: Episodic Memory ─────────────────────────────────────────────────


class TestEpisodicMemory:
    def test_cosine_similarity(self):
        from src.memory.episodic import _cosine_similarity

        # Same vector → similarity 1.0
        v = [1.0, 0.0, 0.0]
        assert abs(_cosine_similarity(v, v) - 1.0) < 0.001

        # Orthogonal → 0.0
        v1 = [1.0, 0.0]
        v2 = [0.0, 1.0]
        assert abs(_cosine_similarity(v1, v2)) < 0.001

        # Empty → 0.0
        assert _cosine_similarity([], []) == 0.0
        assert _cosine_similarity([1.0], []) == 0.0

    async def test_episode_storage(self, db_session):
        """Test that episodes are stored in DB."""
        episode = EpisodeRow(
            prediction_id=1,
            question="Will it rain tomorrow?",
            predicted_prob=0.7,
            outcome=1,
            brier_score=0.09,
            lesson="Weather forecasts are reliable within 24h",
            category="weather",
            embedding=json.dumps([0.1, 0.2, 0.3]),
        )
        db_session.add(episode)
        await db_session.commit()

        result = await db_session.execute(select(EpisodeRow))
        episodes = result.scalars().all()
        assert len(episodes) == 1
        assert episodes[0].lesson == "Weather forecasts are reliable within 24h"
        assert json.loads(episodes[0].embedding) == [0.1, 0.2, 0.3]


# ── ORM Model Tests ─────────────────────────────────────────────────────


class TestOrmModels:
    async def test_prediction_reflection_row(self, db_session):
        pred = PredictionRow(market_id="m1", predicted_prob=0.5)
        db_session.add(pred)
        await db_session.flush()

        ref = PredictionReflectionRow(
            prediction_id=pred.id,
            market_question="Test?",
            predicted_prob=0.5,
            outcome=1,
            brier_score=0.25,
            lesson="Test lesson",
            error_type="underconfident",
            category="test",
        )
        db_session.add(ref)
        await db_session.commit()

        result = await db_session.execute(select(PredictionReflectionRow))
        rows = result.scalars().all()
        assert len(rows) == 1
        assert rows[0].error_type == "underconfident"

    async def test_prediction_parent_id(self, db_session):
        """Test the parent_prediction_id FK for incremental updates."""
        parent = PredictionRow(market_id="m1", predicted_prob=0.5)
        db_session.add(parent)
        await db_session.flush()

        child = PredictionRow(
            market_id="m1",
            predicted_prob=0.55,
            parent_prediction_id=parent.id,
        )
        db_session.add(child)
        await db_session.commit()

        result = await db_session.execute(
            select(PredictionRow).where(PredictionRow.parent_prediction_id == parent.id)
        )
        children = result.scalars().all()
        assert len(children) == 1
        assert children[0].predicted_prob == 0.55


# ── Settings Tests ───────────────────────────────────────────────────────


class TestSettings:
    def test_ws_settings_defaults(self):
        from config.settings import Settings

        s = Settings(
            anthropic_api_key="test",
            telegram_bot_token="test",
        )
        assert s.ws_enabled is False
        assert s.ws_price_change_threshold == 0.05
        assert s.ws_rapid_reprediction is False
        assert s.ws_max_subscriptions == 50


# ── Integration Tests (with mocked LLM) ─────────────────────────────────


class TestPredictionRepoScored:
    async def test_get_scored_predictions(self, db_session):
        from src.storage.repositories import PredictionRepo

        repo = PredictionRepo(db_session)

        # Create predictions with scores
        for prob, outcome in [(0.8, 1), (0.3, 0), (0.6, 1), (0.9, 0)]:
            pred = await repo.create(
                market_id=f"m-{prob}",
                predicted_prob=prob,
            )
            score = PredictionScoreRow(
                prediction_id=pred.id,
                brier_score=(prob - outcome) ** 2,
                outcome=outcome,
            )
            db_session.add(score)

        await db_session.commit()

        pairs = await repo.get_scored_predictions()
        assert len(pairs) == 4
        assert all(isinstance(p, tuple) and len(p) == 2 for p in pairs)
        # Check types
        assert all(isinstance(p[0], float) and isinstance(p[1], int) for p in pairs)
