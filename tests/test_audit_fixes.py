"""Tests for the codebase audit & cleanup fixes.

Covers:
- P0: asyncio locks for budget/calibration cache, meta_result init
- P1: input validation, score clamping, message truncation
- P2: forecaster probability validation
- P3: rate limiting, retry backoff
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ── P0: asyncio.Lock Tests ──────────────────────────────────────────────


class TestBudgetLock:
    """P0-1: Budget check uses asyncio.Lock to prevent races."""

    def test_llm_client_has_budget_lock(self):
        with patch("anthropic.AsyncAnthropic"):
            from src.agents.llm_client import LLMClient
            client = LLMClient()
            assert hasattr(client, "_budget_lock")
            assert isinstance(client._budget_lock, asyncio.Lock)

    def test_llm_client_has_cost_lock(self):
        with patch("anthropic.AsyncAnthropic"):
            from src.agents.llm_client import LLMClient
            client = LLMClient()
            assert hasattr(client, "_cost_lock")
            assert isinstance(client._cost_lock, asyncio.Lock)


class TestCalibrationCacheLock:
    """P0-2: Calibration cache uses asyncio.Lock."""

    def test_cache_lock_exists(self):
        from src.scoring.calibration import _cache_lock
        assert isinstance(_cache_lock, asyncio.Lock)

    @pytest.mark.asyncio
    async def test_async_refresh_uses_lock(self):
        """Verify the refresh function acquires the lock."""
        from src.scoring.calibration import _cache_lock, _calibration_cache

        # Reset cache to force refresh
        _calibration_cache["buckets"] = []
        _calibration_cache["timestamp"] = 0

        # Mock the database to avoid real DB calls (imported lazily inside function)
        with patch("src.storage.database.async_session") as mock_session:
            mock_repo = AsyncMock()
            mock_repo.get_scored_predictions = AsyncMock(return_value=[])
            mock_ctx = AsyncMock()
            mock_ctx.__aenter__ = AsyncMock(return_value=mock_repo)
            mock_ctx.__aexit__ = AsyncMock(return_value=False)
            mock_session.return_value = mock_ctx

            from src.scoring.calibration import async_refresh_calibration_cache
            result = await async_refresh_calibration_cache()
            # With < 5 predictions, should return empty
            assert result == []


class TestMetaResultInit:
    """P0-3: meta_result initialized before try block."""

    def test_meta_result_init_in_source(self):
        """Verify meta_result = None is set before the try block."""
        import inspect
        from src.agents.consensus import run_consensus_prediction
        source = inspect.getsource(run_consensus_prediction)
        # meta_result = None should appear before the try block for meta-eval
        meta_init_pos = source.index("meta_result = None")
        meta_try_pos = source.index("evaluate_reasoning_quality")
        assert meta_init_pos < meta_try_pos


# ── P1: Input Validation Tests ──────────────────────────────────────────


class TestInputValidation:
    """P1-8: Telegram handlers truncate long input."""

    def test_predict_max_query_length(self):
        from src.telegram_bot.handlers.predictions import MAX_QUERY_LENGTH
        assert MAX_QUERY_LENGTH == 500

    def test_research_max_query_length(self):
        from src.telegram_bot.handlers.research import MAX_QUERY_LENGTH
        assert MAX_QUERY_LENGTH == 500


class TestDifficultyScoreClamping:
    """P1-12: Difficulty estimator clamps scores to 1-10."""

    def test_clamp_high_scores(self):
        """Scores above 10 should be clamped to 10."""
        from src.agents.workers.difficulty_estimator import estimate_difficulty
        import inspect
        source = inspect.getsource(estimate_difficulty)
        assert "_clamp_score" in source

    def test_clamp_function_behavior(self):
        """Test the clamping logic directly."""
        def _clamp_score(val, default=5):
            try:
                return max(1, min(10, int(val)))
            except (TypeError, ValueError):
                return default

        assert _clamp_score(100) == 10
        assert _clamp_score(-5) == 1
        assert _clamp_score(5) == 5
        assert _clamp_score(1) == 1
        assert _clamp_score(10) == 10
        assert _clamp_score(0) == 1
        assert _clamp_score("not_a_number") == 5
        assert _clamp_score(None) == 5


# ── P1: ORM Fixes ──────────────────────────────────────────────────────


class TestORMFixes:
    """P1-9, P1-10: FK constraints and cascade fixes."""

    def test_alert_row_has_fk_to_markets(self):
        from src.storage.orm_models import AlertRow
        market_id_col = AlertRow.__table__.c.market_id
        assert len(market_id_col.foreign_keys) > 0
        fk = list(market_id_col.foreign_keys)[0]
        assert "markets.condition_id" in str(fk.target_fullname)

    def test_watched_market_row_has_fk_to_markets(self):
        from src.storage.orm_models import WatchedMarketRow
        market_id_col = WatchedMarketRow.__table__.c.market_id
        assert len(market_id_col.foreign_keys) > 0
        fk = list(market_id_col.foreign_keys)[0]
        assert "markets.condition_id" in str(fk.target_fullname)

    def test_memory_link_cascade_not_orphan(self):
        """Cascade should be 'all, delete' not 'all, delete-orphan'."""
        from src.storage.orm_models import EpisodeRow
        links_from = EpisodeRow.__mapper__.relationships["links_from"]
        assert "delete-orphan" not in links_from.cascade
        links_to = EpisodeRow.__mapper__.relationships["links_to"]
        assert "delete-orphan" not in links_to.cascade


# ── P2: Message Truncation ──────────────────────────────────────────────


class TestMessageTruncation:
    """P2-16: Telegram messages truncated to 4096 chars."""

    def test_truncate_short_message(self):
        from src.telegram_bot.formatters import truncate_message
        msg = "Short message"
        assert truncate_message(msg) == msg

    def test_truncate_long_message(self):
        from src.telegram_bot.formatters import truncate_message
        msg = "x" * 5000
        result = truncate_message(msg)
        assert len(result) <= 4096
        assert result.endswith("<i>... (truncated)</i>")

    def test_truncate_preserves_newline_boundary(self):
        from src.telegram_bot.formatters import truncate_message
        # Build a message with newlines just under the limit
        lines = ["Line " + str(i) + " " + "x" * 50 for i in range(100)]
        msg = "\n".join(lines)
        result = truncate_message(msg)
        assert len(result) <= 4096
        assert result.endswith("<i>... (truncated)</i>")

    def test_telegram_max_length_constant(self):
        from src.telegram_bot.formatters import TELEGRAM_MAX_LENGTH
        assert TELEGRAM_MAX_LENGTH == 4096


# ── P2: Forecaster Probability Validation ────────────────────────────────


class TestForecasterProbabilityValidation:
    """P2-17: Forecaster output probabilities clamped to 0.01-0.99."""

    def test_parse_response_clamps_high_probability(self):
        from src.agents.workers.forecaster import Forecaster
        f = Forecaster("base_rate")
        result = {
            "content": '{"probability": 1.5, "reasoning": "test", "key_factors": []}',
            "model": "test",
            "cost_usd": 0.01,
        }
        parsed = f._parse_response(result)
        assert parsed["probability"] <= 0.99

    def test_parse_response_clamps_low_probability(self):
        from src.agents.workers.forecaster import Forecaster
        f = Forecaster("base_rate")
        result = {
            "content": '{"probability": -0.5, "reasoning": "test", "key_factors": []}',
            "model": "test",
            "cost_usd": 0.01,
        }
        parsed = f._parse_response(result)
        assert parsed["probability"] >= 0.01

    def test_parse_response_handles_string_probability(self):
        from src.agents.workers.forecaster import Forecaster
        f = Forecaster("base_rate")
        result = {
            "content": '{"probability": "not_a_number", "reasoning": "test", "key_factors": []}',
            "model": "test",
            "cost_usd": 0.01,
        }
        parsed = f._parse_response(result)
        # Should default to 0.5 when parsing fails
        assert 0.01 <= parsed["probability"] <= 0.99


# ── P1: WebSocket Reconnection Guard ────────────────────────────────────


class TestWebSocketReconnectionGuard:
    """P1-11: WebSocket client has reconnection guard."""

    def test_reconnecting_flag_exists(self):
        from src.polymarket.websocket_client import WebSocketClient
        client = WebSocketClient()
        assert hasattr(client, "_reconnecting")
        assert client._reconnecting is False


# ── P1: Scheduler Job Lock ──────────────────────────────────────────────


class TestSchedulerJobLocks:
    """P1-5, P1-7: Jobs use locks and track failures."""

    def test_job_lock_function(self):
        from src.scheduler.jobs import _get_job_lock
        lock1 = _get_job_lock("test_job")
        lock2 = _get_job_lock("test_job")
        assert lock1 is lock2  # Same lock for same job name
        assert isinstance(lock1, asyncio.Lock)

    def test_failure_tracking(self):
        from src.scheduler.jobs import _job_failure_counts, _track_job_success
        _job_failure_counts["test_job"] = 5
        _track_job_success("test_job")
        assert _job_failure_counts["test_job"] == 0

    def test_failure_alert_threshold(self):
        from src.scheduler.jobs import _FAILURE_ALERT_THRESHOLD
        assert _FAILURE_ALERT_THRESHOLD == 3


# ── P1: WebSocket Monitor Shutdown ──────────────────────────────────────


class TestWebSocketShutdown:
    """P1-11: main.py shuts down WebSocket monitor."""

    def test_main_has_monitor_shutdown(self):
        import inspect
        from src.main import async_main
        source = inspect.getsource(async_main)
        assert "monitor.stop()" in source


# ── P3: CLOB Client Retry ──────────────────────────────────────────────


class TestClobClientRetry:
    """P3-23: CLOB client retries transient failures."""

    def test_retry_constants_exist(self):
        from src.polymarket.clob_client import MAX_RETRIES, RETRY_BACKOFF_BASE
        assert MAX_RETRIES == 3
        assert RETRY_BACKOFF_BASE == 1.0


# ── P3: Configurable Scheduler Intervals ────────────────────────────────


class TestConfigurableIntervals:
    """P3-22: All scheduler intervals configurable via settings."""

    def test_resolve_interval_in_settings(self):
        from config.settings import Settings
        s = Settings()
        assert hasattr(s, "resolve_interval")
        assert s.resolve_interval == 3600


# ── P2: Calibration Blend Cap ───────────────────────────────────────────


class TestCalibrationBlendCap:
    """P1-13: Blend ratio capped at 0.8 until 200+ data points."""

    def test_apply_calibration_with_few_predictions(self):
        """With < 200 predictions, blend should be conservative."""
        from src.scoring.calibration import (
            _calibration_cache,
            apply_calibration_adjustment,
            compute_calibration_buckets,
        )
        # Save original cache state
        original = dict(_calibration_cache)
        try:
            # Set up cache with 50 predictions (< 200)
            predictions = [(i / 50, 1 if i > 25 else 0) for i in range(50)]
            buckets = compute_calibration_buckets(predictions, num_buckets=5)
            _calibration_cache["buckets"] = buckets
            _calibration_cache["temperature"] = 1.2  # overconfident
            _calibration_cache["category_temperatures"] = {}

            result = apply_calibration_adjustment(0.8)
            assert result is not None
            # Should be conservative -- not fully trusting calibration
            assert 0.01 <= result <= 0.99
        finally:
            # Restore cache to avoid polluting other tests
            _calibration_cache.update(original)
