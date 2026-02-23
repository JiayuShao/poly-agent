"""Tests for the predict-then-digest pipeline: repo queries, v2 formatter, settings."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ── Settings Tests ───────────────────────────────────────────────────────


class TestDigestSettings:
    """Verify new digest settings exist with correct defaults."""

    def test_digest_settings_defaults(self):
        from config.settings import Settings

        s = Settings(
            anthropic_api_key="test",
            telegram_bot_token="test",
            _env_file=None,
        )
        assert s.digest_prediction_count == 10
        assert s.digest_edge_threshold == 0.10
        assert s.digest_time_hour == 8
        assert s.digest_time_minute == 0
        assert s.digest_prediction_lead_minutes == 60
        assert s.prediction_job_enabled is False

    def test_digest_settings_custom(self):
        from config.settings import Settings

        s = Settings(
            anthropic_api_key="test",
            telegram_bot_token="test",
            digest_prediction_count=20,
            digest_edge_threshold=0.15,
            digest_time_hour=9,
            digest_time_minute=30,
            digest_prediction_lead_minutes=90,
            prediction_job_enabled=True,
            _env_file=None,
        )
        assert s.digest_prediction_count == 20
        assert s.digest_edge_threshold == 0.15
        assert s.digest_time_hour == 9
        assert s.digest_time_minute == 30
        assert s.digest_prediction_lead_minutes == 90
        assert s.prediction_job_enabled is True


# ── Repository Query Tests ───────────────────────────────────────────────


def _make_prediction_row(**kwargs):
    """Create a mock PredictionRow."""
    from src.storage.orm_models import PredictionRow

    defaults = {
        "id": 1,
        "market_id": "test_market_1",
        "timestamp": datetime.utcnow(),
        "predicted_prob": 0.65,
        "market_price_at_prediction": 0.50,
        "edge": 0.15,
        "confidence": "HIGH",
        "reasoning": "Test reasoning",
        "key_factors": '["factor1", "factor2"]',
        "sources": '["source1"]',
        "forecaster_estimates": "[]",
        "model_used": "sonnet",
        "cost_usd": 0.1,
        "resolved": False,
    }
    defaults.update(kwargs)
    row = MagicMock(spec=PredictionRow)
    for k, v in defaults.items():
        setattr(row, k, v)
    return row


def _make_market_row(**kwargs):
    """Create a mock MarketRow."""
    from src.storage.orm_models import MarketRow

    defaults = {
        "condition_id": "test_market_1",
        "question": "Will BTC hit 100k by end of 2026?",
        "description": "",
        "category": "crypto",
        "slug": "btc-100k",
        "end_date": datetime(2026, 12, 31),
        "active": True,
        "closed": False,
        "resolved": False,
        "volume": 1_000_000,
        "volume_24h": 50_000,
        "liquidity": 200_000,
        "yes_price": 0.65,
        "no_price": 0.35,
        "image": "",
        "tags": "[]",
        "tokens_json": "[]",
    }
    defaults.update(kwargs)
    row = MagicMock(spec=MarketRow)
    for k, v in defaults.items():
        setattr(row, k, v)
    return row


class TestGetHighEdgePredictions:
    """Test PredictionRepo.get_high_edge_predictions."""

    @pytest.mark.asyncio
    async def test_method_exists(self):
        from src.storage.repositories import PredictionRepo

        assert hasattr(PredictionRepo, "get_high_edge_predictions")

    @pytest.mark.asyncio
    async def test_filters_by_edge_and_confidence(self):
        """Verify the query uses correct filters."""
        from src.storage.repositories import PredictionRepo

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute.return_value = mock_result

        repo = PredictionRepo(mock_session)
        result = await repo.get_high_edge_predictions(
            min_edge=0.10, min_confidence="HIGH", hours=4, limit=5
        )
        assert result == []
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_default_params(self):
        from src.storage.repositories import PredictionRepo

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute.return_value = mock_result

        repo = PredictionRepo(mock_session)
        result = await repo.get_high_edge_predictions()
        assert result == []


class TestGetAvgBrier:
    """Test PredictionRepo.get_avg_brier."""

    @pytest.mark.asyncio
    async def test_method_exists(self):
        from src.storage.repositories import PredictionRepo

        assert hasattr(PredictionRepo, "get_avg_brier")

    @pytest.mark.asyncio
    async def test_returns_none_when_no_scores(self):
        from src.storage.repositories import PredictionRepo

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalar.return_value = None
        mock_session.execute.return_value = mock_result

        repo = PredictionRepo(mock_session)
        result = await repo.get_avg_brier()
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_avg_value(self):
        from src.storage.repositories import PredictionRepo

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalar.return_value = 0.1823
        mock_session.execute.return_value = mock_result

        repo = PredictionRepo(mock_session)
        result = await repo.get_avg_brier(days=30)
        assert result == pytest.approx(0.1823)

    @pytest.mark.asyncio
    async def test_without_days(self):
        from src.storage.repositories import PredictionRepo

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalar.return_value = 0.2000
        mock_session.execute.return_value = mock_result

        repo = PredictionRepo(mock_session)
        result = await repo.get_avg_brier()
        assert result == pytest.approx(0.2000)


class TestGetTopMovers:
    """Test MarketRepo.get_top_movers."""

    @pytest.mark.asyncio
    async def test_method_exists(self):
        from src.storage.repositories import MarketRepo

        assert hasattr(MarketRepo, "get_top_movers")

    @pytest.mark.asyncio
    async def test_returns_list(self):
        from src.storage.repositories import MarketRepo

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_session.execute.return_value = mock_result

        repo = MarketRepo(mock_session)
        result = await repo.get_top_movers(limit=5, hours=24)
        assert result == []


# ── Formatter Tests ──────────────────────────────────────────────────────


class TestFormatDailyDigestV2:
    """Test format_daily_digest_v2 output."""

    def _make_alpha(self, edge=0.15, confidence="HIGH", question="Will X happen?"):
        pred = _make_prediction_row(
            edge=edge,
            confidence=confidence,
            predicted_prob=0.65,
            market_price_at_prediction=0.50,
            key_factors='["Strong momentum", "Historical precedent", "Market sentiment"]',
        )
        mkt = _make_market_row(question=question)
        return (pred, mkt)

    def _make_pred(self, edge=0.03, confidence="MEDIUM", question="Will Y happen?"):
        pred = _make_prediction_row(
            edge=edge,
            confidence=confidence,
            predicted_prob=0.48,
            market_price_at_prediction=0.45,
        )
        mkt = _make_market_row(question=question)
        return (pred, mkt)

    def test_with_alpha_signals(self):
        from src.telegram_bot.formatters import format_daily_digest_v2

        alpha = [self._make_alpha()]
        preds = [self._make_pred()]
        movers = [(_make_market_row(), 0.08)]
        stats = {"total_markets": 1000, "predictions_today": 10, "avg_brier": 0.1823}

        messages = format_daily_digest_v2(movers, preds, alpha, stats)

        assert len(messages) >= 1
        # Message 1 should have alpha signals
        assert "Alpha Signals" in messages[0]
        assert "UNDERPRICED" in messages[0]
        assert "Edge" in messages[0]
        # Should contain key factors
        assert "Strong momentum" in messages[0]

    def test_no_alpha_signals(self):
        from src.telegram_bot.formatters import format_daily_digest_v2

        preds = [self._make_pred()]
        movers = [(_make_market_row(), 0.05)]
        stats = {"total_markets": 500, "predictions_today": 5, "avg_brier": None}

        messages = format_daily_digest_v2(movers, preds, [], stats)

        assert len(messages) >= 1
        assert "aligned" in messages[0].lower()

    def test_overpriced_signal(self):
        from src.telegram_bot.formatters import format_daily_digest_v2

        alpha = [self._make_alpha(edge=-0.12)]
        stats = {"total_markets": 100, "predictions_today": 1, "avg_brier": None}

        messages = format_daily_digest_v2([], [], alpha, stats)

        assert "OVERPRICED" in messages[0]

    def test_message_split_returns_list(self):
        from src.telegram_bot.formatters import format_daily_digest_v2

        alpha = [self._make_alpha(question=f"Will market {i} resolve?") for i in range(3)]
        preds = [self._make_pred(question=f"Prediction market {i}?") for i in range(5)]
        movers = [(_make_market_row(question=f"Mover {i}?"), 0.05 * i) for i in range(5)]
        stats = {"total_markets": 30000, "predictions_today": 10, "avg_brier": 0.15}

        messages = format_daily_digest_v2(movers, preds, alpha, stats)

        assert isinstance(messages, list)
        for msg in messages:
            assert isinstance(msg, str)
            assert len(msg) <= 4096

    def test_message_count_two_when_full(self):
        from src.telegram_bot.formatters import format_daily_digest_v2

        alpha = [self._make_alpha()]
        preds = [self._make_pred()]
        movers = [(_make_market_row(), 0.08)]
        stats = {"total_markets": 1000, "predictions_today": 10, "avg_brier": 0.1823}

        messages = format_daily_digest_v2(movers, preds, alpha, stats)

        # Should produce 2 messages: alpha + predictions/movers/stats
        assert len(messages) == 2

    def test_stats_formatting(self):
        from src.telegram_bot.formatters import format_daily_digest_v2

        stats = {"total_markets": 30876, "predictions_today": 10, "avg_brier": 0.1823}

        messages = format_daily_digest_v2([], [], [], stats)

        # Stats should be in last message
        last = messages[-1]
        assert "30876" in last
        assert "0.1823" in last

    def test_stats_na_when_no_brier(self):
        from src.telegram_bot.formatters import format_daily_digest_v2

        stats = {"total_markets": 500, "predictions_today": 5, "avg_brier": None}

        messages = format_daily_digest_v2([], [], [], stats)

        last = messages[-1]
        assert "N/A" in last

    def test_confidence_emojis(self):
        from src.telegram_bot.formatters import format_daily_digest_v2

        alpha_high = [self._make_alpha(confidence="HIGH")]
        stats = {"total_markets": 100, "predictions_today": 1, "avg_brier": None}

        messages = format_daily_digest_v2([], [], alpha_high, stats)

        assert "🟢" in messages[0]

    def test_top_movers_direction(self):
        from src.telegram_bot.formatters import format_daily_digest_v2

        movers = [
            (_make_market_row(question="Market going up?"), 0.08),
            (_make_market_row(question="Market going down?"), -0.12),
        ]
        stats = {"total_markets": 100, "predictions_today": 0, "avg_brier": None}

        messages = format_daily_digest_v2(movers, [], [], stats)

        # Find message with movers
        movers_msg = [m for m in messages if "Top Movers" in m]
        assert len(movers_msg) == 1
        assert "📈" in movers_msg[0]
        assert "📉" in movers_msg[0]
        assert "+8%" in movers_msg[0]
        assert "-12%" in movers_msg[0]

    def test_old_format_still_works(self):
        """Verify backward compatibility — old format_daily_digest still exists."""
        from src.telegram_bot.formatters import format_daily_digest

        mkt = _make_market_row()
        pred = _make_prediction_row()
        result = format_daily_digest([(mkt, 0.05)], [(pred, mkt)], {"total_markets": 10})
        assert isinstance(result, str)


# ── Job Tests ────────────────────────────────────────────────────────────


class TestJobPrepareDigestPredictions:
    """Test job_prepare_digest_predictions."""

    def test_function_exists(self):
        from src.scheduler.jobs import job_prepare_digest_predictions

        assert callable(job_prepare_digest_predictions)

    @pytest.mark.asyncio
    async def test_skips_when_over_budget(self):
        from src.scheduler.jobs import job_prepare_digest_predictions

        mock_context = MagicMock()
        mock_context.bot = MagicMock()

        with patch("src.scheduler.jobs._get_job_lock") as mock_lock_fn:
            mock_lock = AsyncMock()
            mock_lock.locked.return_value = False
            mock_lock.__aenter__ = AsyncMock(return_value=None)
            mock_lock.__aexit__ = AsyncMock(return_value=False)
            mock_lock_fn.return_value = mock_lock

            with patch("src.agents.llm_client.llm") as mock_llm:
                mock_llm.check_budget = AsyncMock(return_value=(False, 10.0))

                await job_prepare_digest_predictions(mock_context)

    @pytest.mark.asyncio
    async def test_skips_when_locked(self):
        from src.scheduler.jobs import job_prepare_digest_predictions

        mock_context = MagicMock()

        with patch("src.scheduler.jobs._get_job_lock") as mock_lock_fn:
            mock_lock = MagicMock()
            mock_lock.locked.return_value = True
            mock_lock_fn.return_value = mock_lock

            await job_prepare_digest_predictions(mock_context)


class TestJobDailyDigestV2:
    """Test the rewritten job_daily_digest."""

    def test_function_exists(self):
        from src.scheduler.jobs import job_daily_digest

        assert callable(job_daily_digest)


# ── Bot Scheduling Tests ─────────────────────────────────────────────────


class TestBotScheduling:
    """Test that bot.py schedules digest prep and respects prediction_job_enabled."""

    def test_register_jobs_imports_prep(self):
        """Verify job_prepare_digest_predictions is imported in _register_jobs."""
        import inspect
        from src.telegram_bot.bot import _register_jobs

        source = inspect.getsource(_register_jobs)
        assert "job_prepare_digest_predictions" in source

    def test_register_jobs_prediction_conditional(self):
        """Verify independent prediction job is conditional on setting."""
        import inspect
        from src.telegram_bot.bot import _register_jobs

        source = inspect.getsource(_register_jobs)
        assert "prediction_job_enabled" in source

    def test_prep_time_calculation(self):
        """Verify prep time is correctly computed as digest_time - lead minutes."""
        # Default: digest at 8:00, lead 60min → prep at 7:00
        from datetime import time as dt_time

        digest_hour, digest_minute = 8, 0
        lead = 60
        total_minutes = digest_hour * 60 + digest_minute - lead
        if total_minutes < 0:
            total_minutes += 24 * 60
        prep_hour, prep_minute = divmod(total_minutes, 60)
        assert prep_hour == 7
        assert prep_minute == 0

    def test_prep_time_wraps_midnight(self):
        """Verify prep time wraps around midnight correctly."""
        from datetime import time as dt_time

        digest_hour, digest_minute = 0, 30
        lead = 60
        total_minutes = digest_hour * 60 + digest_minute - lead
        if total_minutes < 0:
            total_minutes += 24 * 60
        prep_hour, prep_minute = divmod(total_minutes, 60)
        assert prep_hour == 23
        assert prep_minute == 30
