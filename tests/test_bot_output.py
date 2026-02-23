"""Comprehensive tests for Telegram bot output formatting and command handlers.

Covers:
- _format_pct(): HTML-safe percentage strings, edge cases
- _format_usd(): dollar formatting with K/M suffixes
- truncate_message(): 4096 character limit, truncation markers
- format_market_list(): expiry tags, HTML escaping, empty lists
- format_prediction(): full prediction card rendering
- format_market_info(): market data card rendering
- format_alert_notification(): alert message rendering
- format_daily_digest(): digest rendering
- format_accuracy_report(): accuracy stats rendering
- format_health(): health check rendering
- MarketRepo.search(): query matching and volume ordering
- MarketRepo.get_trending(): filtering resolved, extreme prices, expired
- Handler input validation: MAX_QUERY_LENGTH truncation
- Handler output: trending_command, market_command, predict_command
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.storage.orm_models import Base, MarketRow, PredictionRow
from src.telegram_bot.formatters import (
    TELEGRAM_MAX_LENGTH,
    _format_pct,
    _format_usd,
    format_accuracy_report,
    format_alert_notification,
    format_daily_digest,
    format_health,
    format_help,
    format_market_info,
    format_market_list,
    format_prediction,
    format_welcome,
    truncate_message,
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


def _make_market(**overrides) -> MarketRow:
    """Factory for MarketRow test objects with sensible defaults."""
    defaults = dict(
        condition_id="test-cond-001",
        question="Will Bitcoin exceed $100k by end of 2026?",
        description="Test market description",
        category="crypto",
        slug="will-bitcoin-exceed-100k",
        end_date=datetime(2026, 12, 31),
        active=True,
        closed=False,
        resolved=False,
        volume=1_000_000,
        volume_24h=50_000,
        liquidity=200_000,
        yes_price=0.65,
        no_price=0.35,
        image="",
        tags='["crypto", "bitcoin"]',
        tokens_json="[]",
    )
    defaults.update(overrides)
    return MarketRow(**defaults)


def _make_prediction(**overrides) -> PredictionRow:
    """Factory for PredictionRow test objects with sensible defaults."""
    defaults = dict(
        id=1,
        market_id="test-cond-001",
        timestamp=datetime(2026, 2, 20, 14, 30),
        predicted_prob=0.72,
        market_price_at_prediction=0.65,
        edge=0.07,
        confidence="HIGH",
        reasoning="Strong momentum",
        key_factors=json.dumps(["Factor A", "Factor B", "Factor C"]),
        sources=json.dumps(["Source 1", "Source 2"]),
        forecaster_estimates="[]",
        model_used="claude-sonnet",
        cost_usd=0.05,
        resolved=False,
    )
    defaults.update(overrides)
    return PredictionRow(**defaults)


def _assert_html_safe(text: str) -> None:
    """Assert that text contains no raw < or > characters in dynamic content.

    Allows known HTML tags used by the formatters (b, i, code, a) and
    HTML entities like &lt; &gt; &amp;.
    """
    # Strip out known-safe HTML tags
    allowed_tags = re.compile(r"</?(?:b|i|code|a|u|s|pre|em|strong)(?:\s[^>]*)?>")
    stripped = allowed_tags.sub("", text)
    # After removing allowed tags, no raw < or > should remain
    # (except HTML entities like &lt; &gt;)
    raw_angle = re.compile(r"<(?!/?(?:b|i|code|a|u|s|pre|em|strong)[\s>/])")
    matches = raw_angle.findall(stripped)
    assert not matches, f"Found raw '<' in output (not an allowed HTML tag): {matches}"


# ══════════════════════════════════════════════════════════════════════════
# _format_pct() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestFormatPct:
    """Tests for _format_pct(): probability to percentage string conversion.

    Critical: output must be HTML-safe for Telegram's HTML parse_mode.
    Values below 0.1% must use &lt; entity, never raw <.
    """

    def test_zero(self):
        result = _format_pct(0.0)
        assert result == "&lt;0.1%"

    def test_very_small_value(self):
        """0.001 (0.1%) is exactly 0.1% -- sits on the boundary.
        pct = 0.1 which is >= 0.1, so returns '0.1%'.
        The &lt; entity is used only when pct < 0.1 (e.g., 0.0005).
        """
        result = _format_pct(0.001)
        assert result == "0.1%"

    def test_small_value_below_threshold(self):
        """0.0005 (0.05%) should produce &lt;0.1%."""
        result = _format_pct(0.0005)
        assert result == "&lt;0.1%"

    def test_value_at_0_1_pct_boundary(self):
        """0.001 * 100 = 0.1 which is >= 0.1 threshold, returns '0.1%'."""
        result = _format_pct(0.001)
        assert result == "0.1%"

    def test_value_just_below_0_1_pct(self):
        """0.00099 (0.099%) should produce &lt;0.1%."""
        result = _format_pct(0.00099)
        assert result == "&lt;0.1%"

    def test_half_percent(self):
        """0.005 (0.5%) should produce '0.5%'."""
        result = _format_pct(0.005)
        assert result == "0.5%"

    def test_one_percent(self):
        """0.01 (1%) should produce '1%'."""
        result = _format_pct(0.01)
        assert result == "1%"

    def test_ten_percent(self):
        """0.1 (10%) should produce '10%'."""
        result = _format_pct(0.1)
        assert result == "10%"

    def test_fifty_percent(self):
        """0.5 (50%) should produce '50%'."""
        result = _format_pct(0.5)
        assert result == "50%"

    def test_ninety_nine_percent(self):
        """0.99 (99%) should produce '99%'."""
        result = _format_pct(0.99)
        assert result == "99%"

    def test_hundred_percent(self):
        """1.0 (100%) should produce '100%'."""
        result = _format_pct(1.0)
        assert result == "100%"

    def test_html_safety_all_values(self):
        """No _format_pct output should contain raw '<' characters."""
        test_values = [0.0, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 0.99, 1.0]
        for val in test_values:
            result = _format_pct(val)
            # Must not contain raw < (only &lt; is acceptable)
            assert "<" not in result or "&lt;" in result, (
                f"_format_pct({val}) = {result!r} contains raw '<'"
            )

    @pytest.mark.parametrize(
        "price, expected_contains",
        [
            (0.0, "&lt;"),
            (0.0001, "&lt;"),
            (0.001, "0.1%"),
            (0.005, "0.5%"),
            (0.01, "1%"),
            (0.1, "10%"),
            (0.5, "50%"),
            (0.99, "99%"),
            (1.0, "100%"),
        ],
        ids=[
            "zero", "tiny", "0.1pct", "0.5pct", "1pct",
            "10pct", "50pct", "99pct", "100pct",
        ],
    )
    def test_parametrized_values(self, price, expected_contains):
        result = _format_pct(price)
        assert expected_contains in result


# ══════════════════════════════════════════════════════════════════════════
# _format_usd() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestFormatUsd:
    """Tests for _format_usd(): dollar amount formatting with K/M suffixes."""

    def test_zero(self):
        assert _format_usd(0) == "$0"

    def test_small_amount(self):
        assert _format_usd(500) == "$500"

    def test_exactly_one_thousand(self):
        result = _format_usd(1000)
        assert result == "$1.0K"

    def test_thousands(self):
        result = _format_usd(50_000)
        assert result == "$50.0K"

    def test_exactly_one_million(self):
        result = _format_usd(1_000_000)
        assert result == "$1.0M"

    def test_millions(self):
        result = _format_usd(5_000_000)
        assert result == "$5.0M"

    def test_fractional_thousands(self):
        result = _format_usd(1_500)
        assert result == "$1.5K"

    def test_fractional_millions(self):
        result = _format_usd(2_500_000)
        assert result == "$2.5M"

    def test_just_under_thousand(self):
        result = _format_usd(999)
        assert result == "$999"

    def test_just_under_million(self):
        result = _format_usd(999_999)
        assert result == "$1000.0K"

    @pytest.mark.parametrize(
        "amount, expected",
        [
            (0, "$0"),
            (1, "$1"),
            (500, "$500"),
            (999, "$999"),
            (1_000, "$1.0K"),
            (1_500, "$1.5K"),
            (50_000, "$50.0K"),
            (999_999, "$1000.0K"),
            (1_000_000, "$1.0M"),
            (5_000_000, "$5.0M"),
            (10_500_000, "$10.5M"),
        ],
        ids=[
            "zero", "one", "500", "999", "1K", "1.5K",
            "50K", "just-under-1M", "1M", "5M", "10.5M",
        ],
    )
    def test_parametrized(self, amount, expected):
        assert _format_usd(amount) == expected


# ══════════════════════════════════════════════════════════════════════════
# truncate_message() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestTruncateMessage:
    """Tests for truncate_message(): enforcing Telegram's 4096 char limit."""

    def test_short_message_unchanged(self):
        msg = "Hello, world!"
        assert truncate_message(msg) == msg

    def test_exactly_at_limit(self):
        msg = "x" * TELEGRAM_MAX_LENGTH
        assert truncate_message(msg) == msg

    def test_one_over_limit(self):
        msg = "x" * (TELEGRAM_MAX_LENGTH + 1)
        result = truncate_message(msg)
        assert len(result) <= TELEGRAM_MAX_LENGTH

    def test_long_message_has_truncation_marker(self):
        msg = "x" * 5000
        result = truncate_message(msg)
        assert result.endswith("<i>... (truncated)</i>")

    def test_long_message_respects_limit(self):
        msg = "x" * 10_000
        result = truncate_message(msg)
        assert len(result) <= TELEGRAM_MAX_LENGTH

    def test_preserves_newline_boundary(self):
        """Truncation should cut at a newline when possible."""
        lines = ["Line " + str(i) + " " + "x" * 60 for i in range(100)]
        msg = "\n".join(lines)
        result = truncate_message(msg)
        assert len(result) <= TELEGRAM_MAX_LENGTH
        assert result.endswith("<i>... (truncated)</i>")
        # The truncation point should be on a newline boundary
        body = result.replace("\n\n<i>... (truncated)</i>", "")
        assert body.endswith("\n") or body[-1] != " "

    def test_custom_max_length(self):
        msg = "Hello " * 100
        result = truncate_message(msg, max_length=50)
        assert len(result) <= 50

    def test_empty_message(self):
        assert truncate_message("") == ""

    def test_telegram_max_length_constant(self):
        assert TELEGRAM_MAX_LENGTH == 4096


# ══════════════════════════════════════════════════════════════════════════
# format_market_list() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestFormatMarketList:
    """Tests for format_market_list(): rendering a list of markets."""

    def test_empty_list(self):
        result = format_market_list([], title="Test Markets")
        assert "No markets found" in result
        assert "<b>Test Markets</b>" in result

    def test_single_market(self):
        market = _make_market(yes_price=0.65, volume_24h=50_000)
        result = format_market_list([market], title="Results")
        assert "1." in result
        assert "65%" in result
        assert "$50.0K" in result

    def test_multiple_markets_numbered(self):
        markets = [
            _make_market(condition_id=f"m{i}", question=f"Market {i}?", yes_price=0.5)
            for i in range(5)
        ]
        result = format_market_list(markets, title="List")
        for i in range(1, 6):
            assert f"{i}." in result

    def test_expiry_tag_within_24h(self):
        """Markets closing within 24 hours should get the expiry tag."""
        now = datetime.utcnow()
        closing_soon = _make_market(end_date=now + timedelta(hours=12))
        result = format_market_list([closing_soon])
        assert "Closing soon" in result

    def test_no_expiry_tag_beyond_24h(self):
        """Markets closing beyond 24 hours should NOT get the expiry tag."""
        now = datetime.utcnow()
        not_soon = _make_market(end_date=now + timedelta(days=5))
        result = format_market_list([not_soon])
        assert "Closing soon" not in result

    def test_no_expiry_tag_no_end_date(self):
        """Markets with no end_date should NOT get the expiry tag."""
        perpetual = _make_market(end_date=None)
        result = format_market_list([perpetual])
        assert "Closing soon" not in result

    def test_html_escapes_market_question(self):
        """Special characters in questions must be HTML-escaped."""
        market = _make_market(question="Will A > B & C < D by 2026?", end_date=None)
        result = format_market_list([market])
        assert "&amp;" in result
        # The question text should have > and < escaped
        assert "&gt;" in result
        assert "&lt;" in result

    def test_long_question_truncated_to_80_chars(self):
        """Questions longer than 80 chars should be truncated with '...'."""
        long_q = "A" * 100 + "?"
        market = _make_market(question=long_q)
        result = format_market_list([market])
        assert "..." in result

    def test_title_html_escaped(self):
        result = format_market_list([], title="Results for '<script>'")
        assert "&lt;script&gt;" in result

    def test_output_within_telegram_limit(self):
        """Even with many markets, output must be within 4096 chars."""
        markets = [
            _make_market(
                condition_id=f"m{i}",
                question=f"This is a long market question number {i} with extra text " * 3,
            )
            for i in range(50)
        ]
        result = format_market_list(markets, title="Huge List")
        assert len(result) <= TELEGRAM_MAX_LENGTH


class TestFormatMarketListHtmlSafety:
    """Focused tests ensuring format_market_list produces valid Telegram HTML."""

    def test_no_raw_angle_brackets_in_dynamic_content(self):
        market = _make_market(
            question="Price < $50k & volume > 1M",
            yes_price=0.001,  # triggers &lt;0.1%
        )
        result = format_market_list([market])
        _assert_html_safe(result)

    def test_ampersand_escaped(self):
        market = _make_market(question="A & B")
        result = format_market_list([market])
        assert "&amp;" in result


# ══════════════════════════════════════════════════════════════════════════
# format_prediction() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestFormatPrediction:
    """Tests for format_prediction(): rendering AI prediction cards."""

    def test_basic_prediction(self):
        market = _make_market()
        prediction = _make_prediction()
        result = format_prediction(prediction, market)
        assert "PREDICTION" in result
        assert "72%" in result  # predicted_prob=0.72
        assert "HIGH" in result  # confidence
        assert "65%" in result  # market_price
        assert "Factor A" in result

    def test_key_factors_rendered(self):
        market = _make_market()
        prediction = _make_prediction(
            key_factors=json.dumps(["Alpha", "Beta", "Gamma"])
        )
        result = format_prediction(prediction, market)
        assert "Key Factors" in result
        assert "Alpha" in result
        assert "Beta" in result
        assert "Gamma" in result

    def test_no_key_factors(self):
        market = _make_market()
        prediction = _make_prediction(key_factors="[]")
        result = format_prediction(prediction, market)
        assert "Key Factors" not in result

    def test_sources_rendered(self):
        market = _make_market()
        prediction = _make_prediction(
            sources=json.dumps(["Reuters", "Bloomberg"])
        )
        result = format_prediction(prediction, market)
        assert "Sources:" in result
        assert "Reuters" in result

    def test_no_sources(self):
        market = _make_market()
        prediction = _make_prediction(sources="[]")
        result = format_prediction(prediction, market)
        assert "Sources:" not in result

    def test_end_date_shown(self):
        market = _make_market(end_date=datetime(2026, 6, 15))
        prediction = _make_prediction()
        result = format_prediction(prediction, market)
        assert "Jun 15" in result

    def test_no_end_date(self):
        market = _make_market(end_date=None)
        prediction = _make_prediction()
        result = format_prediction(prediction, market)
        assert "Closes:" not in result

    def test_positive_edge(self):
        market = _make_market()
        prediction = _make_prediction(edge=0.07)
        result = format_prediction(prediction, market)
        assert "+7%" in result

    def test_negative_edge(self):
        market = _make_market()
        prediction = _make_prediction(edge=-0.05)
        result = format_prediction(prediction, market)
        assert "-5%" in result

    def test_zero_edge(self):
        market = _make_market()
        prediction = _make_prediction(edge=0.0)
        result = format_prediction(prediction, market)
        assert "+0%" in result

    def test_confidence_emojis(self):
        market = _make_market()
        for conf, emoji in [("HIGH", "\U0001f7e2"), ("MEDIUM", "\U0001f7e1"), ("LOW", "\U0001f534")]:
            prediction = _make_prediction(confidence=conf)
            result = format_prediction(prediction, market)
            assert emoji in result

    def test_html_escapes_question(self):
        market = _make_market(question="Will A < B & C > D?")
        prediction = _make_prediction()
        result = format_prediction(prediction, market)
        assert "&lt;" in result
        assert "&amp;" in result
        assert "&gt;" in result

    def test_html_escapes_factors(self):
        market = _make_market()
        prediction = _make_prediction(
            key_factors=json.dumps(["<script>alert(1)</script>"])
        )
        result = format_prediction(prediction, market)
        assert "<script>" not in result
        assert "&lt;script&gt;" in result

    def test_output_within_telegram_limit(self):
        market = _make_market()
        # Large factors and sources
        prediction = _make_prediction(
            key_factors=json.dumps(["Factor " + "x" * 200 for _ in range(5)]),
            sources=json.dumps(["Source " + "y" * 200 for _ in range(5)]),
        )
        result = format_prediction(prediction, market)
        assert len(result) <= TELEGRAM_MAX_LENGTH

    def test_factors_limited_to_5(self):
        market = _make_market()
        prediction = _make_prediction(
            key_factors=json.dumps([f"Factor {i}" for i in range(10)])
        )
        result = format_prediction(prediction, market)
        assert "Factor 0" in result
        assert "Factor 4" in result
        assert "Factor 5" not in result

    def test_sources_limited_to_5(self):
        market = _make_market()
        prediction = _make_prediction(
            sources=json.dumps([f"Source {i}" for i in range(10)])
        )
        result = format_prediction(prediction, market)
        assert "Source 0" in result
        assert "Source 4" in result
        assert "Source 5" not in result


# ══════════════════════════════════════════════════════════════════════════
# format_market_info() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestFormatMarketInfo:
    """Tests for format_market_info(): rendering market data cards."""

    def test_basic_market_info(self):
        market = _make_market(yes_price=0.65, volume_24h=50_000, liquidity=200_000)
        result = format_market_info(market)
        assert "65%" in result  # yes price
        assert "35%" in result  # no price (1 - 0.65)
        assert "$50.0K" in result  # volume
        assert "$200.0K" in result  # liquidity

    def test_active_status(self):
        market = _make_market(active=True)
        result = format_market_info(market)
        assert "Active" in result

    def test_resolved_status(self):
        market = _make_market(active=False, resolved=True)
        result = format_market_info(market)
        assert "Resolved" in result

    def test_closed_status(self):
        market = _make_market(active=False, resolved=False)
        result = format_market_info(market)
        assert "Closed" in result

    def test_end_date_shown(self):
        market = _make_market(end_date=datetime(2026, 12, 31))
        result = format_market_info(market)
        assert "Dec 31, 2026" in result

    def test_no_end_date(self):
        market = _make_market(end_date=None)
        result = format_market_info(market)
        assert "Closes:" not in result

    def test_html_escapes_question(self):
        market = _make_market(question="Is 5 > 3 & 2 < 4?")
        result = format_market_info(market)
        assert "&gt;" in result
        assert "&amp;" in result
        assert "&lt;" in result

    def test_html_safety(self):
        market = _make_market(question="<b>Injected</b> & <script>")
        result = format_market_info(market)
        # The raw <script> should be escaped
        assert "&lt;script&gt;" in result


# ══════════════════════════════════════════════════════════════════════════
# format_alert_notification() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestFormatAlertNotification:
    """Tests for format_alert_notification(): rendering price alerts."""

    def test_price_spike(self):
        market = _make_market(volume_24h=100_000)
        result = format_alert_notification(market, old_price=0.50, new_price=0.65, threshold=10)
        assert "Spike" in result
        assert "50%" in result
        assert "65%" in result
        assert "+15%" in result

    def test_price_drop(self):
        market = _make_market(volume_24h=100_000)
        result = format_alert_notification(market, old_price=0.65, new_price=0.50, threshold=10)
        assert "Drop" in result
        assert "-15%" in result

    def test_threshold_displayed(self):
        market = _make_market()
        result = format_alert_notification(market, old_price=0.5, new_price=0.6, threshold=5)
        assert "5% threshold" in result

    def test_html_escapes_question(self):
        market = _make_market(question="A & B < C")
        result = format_alert_notification(market, old_price=0.5, new_price=0.6, threshold=10)
        assert "&amp;" in result


# ══════════════════════════════════════════════════════════════════════════
# format_daily_digest() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestFormatDailyDigest:
    """Tests for format_daily_digest(): rendering daily digest messages."""

    def test_empty_digest(self):
        result = format_daily_digest(top_movers=[], predictions=[], stats={})
        assert "Daily Polymarket Digest" in result

    def test_with_top_movers(self):
        market = _make_market(question="BTC question?", yes_price=0.7)
        movers = [(market, 0.15)]
        result = format_daily_digest(top_movers=movers, predictions=[], stats={})
        assert "Top Movers" in result
        assert "+15%" in result

    def test_with_negative_mover(self):
        market = _make_market(question="Dropping market?", yes_price=0.3)
        movers = [(market, -0.10)]
        result = format_daily_digest(top_movers=movers, predictions=[], stats={})
        assert "-10%" in result

    def test_with_predictions(self):
        market = _make_market()
        prediction = _make_prediction(predicted_prob=0.8, confidence="HIGH")
        result = format_daily_digest(
            top_movers=[], predictions=[(prediction, market)], stats={}
        )
        assert "AI Predictions" in result
        assert "80%" in result
        assert "HIGH" in result

    def test_with_stats(self):
        stats = {"total_markets": 150, "predictions_today": 10, "avg_brier": "0.18"}
        result = format_daily_digest(top_movers=[], predictions=[], stats=stats)
        assert "150" in result
        assert "10" in result
        assert "0.18" in result

    def test_movers_limited_to_5(self):
        markets = [
            (_make_market(condition_id=f"m{i}", question=f"Market {i}?"), 0.01 * i)
            for i in range(10)
        ]
        result = format_daily_digest(top_movers=markets, predictions=[], stats={})
        # Only first 5 should appear
        assert "Market 0?" in result or "Market 0" in result
        assert "Market 4?" in result or "Market 4" in result
        # Market 5 should not appear
        assert "Market 5" not in result

    def test_html_escapes_question(self):
        market = _make_market(question="A & B > C?")
        movers = [(market, 0.05)]
        result = format_daily_digest(top_movers=movers, predictions=[], stats={})
        assert "&amp;" in result

    def test_output_within_telegram_limit(self):
        markets = [
            (_make_market(condition_id=f"m{i}", question="Q" * 60), 0.1)
            for i in range(5)
        ]
        preds = [
            (_make_prediction(), _make_market(condition_id=f"p{i}"))
            for i in range(5)
        ]
        stats = {"total_markets": 100, "predictions_today": 5, "avg_brier": "0.20"}
        result = format_daily_digest(top_movers=markets, predictions=preds, stats=stats)
        assert len(result) <= TELEGRAM_MAX_LENGTH


# ══════════════════════════════════════════════════════════════════════════
# format_accuracy_report() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestFormatAccuracyReport:
    """Tests for format_accuracy_report(): rendering accuracy stats."""

    def test_all_scores_present(self):
        result = format_accuracy_report(
            brier_7d=0.15, brier_30d=0.18, brier_all=0.20,
            total_predictions=100, total_scored=50,
        )
        assert "0.1500" in result
        assert "0.1800" in result
        assert "0.2000" in result
        assert "100" in result
        assert "50" in result

    def test_none_scores(self):
        result = format_accuracy_report(
            brier_7d=None, brier_30d=None, brier_all=None,
            total_predictions=0, total_scored=0,
        )
        assert result.count("N/A") == 3

    def test_partial_none_scores(self):
        result = format_accuracy_report(
            brier_7d=0.15, brier_30d=None, brier_all=0.20,
            total_predictions=50, total_scored=30,
        )
        assert "0.1500" in result
        assert "N/A" in result
        assert "0.2000" in result

    def test_contains_explanation(self):
        result = format_accuracy_report(
            brier_7d=0.15, brier_30d=0.18, brier_all=0.20,
            total_predictions=100, total_scored=50,
        )
        assert "lower = better" in result
        assert "0.25" in result  # random guessing reference


# ══════════════════════════════════════════════════════════════════════════
# format_health() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestFormatHealth:
    """Tests for format_health(): rendering health check messages."""

    def test_all_healthy(self):
        result = format_health(
            uptime="2h 30m",
            markets_count=150,
            last_sync="5 min ago",
            api_status={"gamma": True, "clob": True, "database": True},
            daily_cost=1.25,
        )
        assert "Bot Health" in result
        assert "2h 30m" in result
        assert "150" in result
        assert "5 min ago" in result
        assert result.count("\u2705") == 3  # all checkmarks
        assert "$1.25" in result

    def test_partial_unhealthy(self):
        result = format_health(
            uptime="1h",
            markets_count=0,
            last_sync="never",
            api_status={"gamma": False, "clob": True, "database": True},
            daily_cost=0.0,
        )
        assert "\u274c" in result  # at least one X
        assert "\u2705" in result  # but some checkmarks

    def test_all_down(self):
        result = format_health(
            uptime="0m",
            markets_count=0,
            last_sync="never",
            api_status={"gamma": False, "clob": False, "database": False},
            daily_cost=0.0,
        )
        assert result.count("\u274c") == 3


# ══════════════════════════════════════════════════════════════════════════
# format_welcome() and format_help() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestStaticFormatters:
    """Tests for static message formatters that take no arguments."""

    def test_welcome_contains_commands(self):
        result = format_welcome()
        assert "/predict" in result
        assert "/trending" in result
        assert "/market" in result

    def test_help_contains_all_commands(self):
        result = format_help()
        assert "/market" in result
        assert "/predict" in result
        assert "/trending" in result
        assert "/accuracy" in result
        assert "/health" in result

    def test_help_uses_html_entities_for_args(self):
        """Help message uses &lt; and &gt; for command arguments."""
        result = format_help()
        assert "&lt;query&gt;" in result
        assert "&lt;market&gt;" in result

    def test_help_escapes_ampersand(self):
        result = format_help()
        assert "&amp;" in result  # "Brier scores & calibration"


# ══════════════════════════════════════════════════════════════════════════
# MarketRepo.search() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestMarketRepoSearch:
    """Tests for MarketRepo.search(): query matching and result ordering."""

    async def test_search_finds_matching_question(self, db_session):
        from src.storage.repositories import MarketRepo

        market = _make_market(question="Will Bitcoin hit $100k?", active=True, volume_24h=5000)
        db_session.add(market)
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.search("Bitcoin")
        assert len(results) == 1
        assert results[0].condition_id == "test-cond-001"

    async def test_search_case_insensitive(self, db_session):
        from src.storage.repositories import MarketRepo

        market = _make_market(question="Will Bitcoin hit $100k?", active=True)
        db_session.add(market)
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.search("bitcoin")
        assert len(results) == 1

    async def test_search_excludes_inactive(self, db_session):
        from src.storage.repositories import MarketRepo

        active = _make_market(condition_id="active", question="Will BTC rise?", active=True)
        inactive = _make_market(condition_id="inactive", question="Will BTC fall?", active=False)
        db_session.add_all([active, inactive])
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.search("BTC")
        assert len(results) == 1
        assert results[0].condition_id == "active"

    async def test_search_ordered_by_volume_desc(self, db_session):
        from src.storage.repositories import MarketRepo

        m1 = _make_market(condition_id="m1", question="Will ETH rise?", volume_24h=1000, active=True)
        m2 = _make_market(condition_id="m2", question="Will ETH fall?", volume_24h=5000, active=True)
        m3 = _make_market(condition_id="m3", question="Will ETH stabilize?", volume_24h=3000, active=True)
        db_session.add_all([m1, m2, m3])
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.search("ETH")
        assert len(results) == 3
        assert results[0].condition_id == "m2"  # highest volume
        assert results[1].condition_id == "m3"
        assert results[2].condition_id == "m1"  # lowest volume

    async def test_search_respects_limit(self, db_session):
        from src.storage.repositories import MarketRepo

        for i in range(10):
            m = _make_market(condition_id=f"m{i}", question=f"Market {i} crypto?", active=True)
            db_session.add(m)
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.search("crypto", limit=3)
        assert len(results) == 3

    async def test_search_no_results(self, db_session):
        from src.storage.repositories import MarketRepo

        market = _make_market(question="Will Bitcoin hit $100k?", active=True)
        db_session.add(market)
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.search("nonexistent_xyz_query")
        assert len(results) == 0

    async def test_search_partial_match(self, db_session):
        from src.storage.repositories import MarketRepo

        market = _make_market(question="Will Bitcoin exceed $100,000 by December?", active=True)
        db_session.add(market)
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.search("100,000")
        assert len(results) == 1


# ══════════════════════════════════════════════════════════════════════════
# MarketRepo.get_trending() Tests
# ══════════════════════════════════════════════════════════════════════════


class TestMarketRepoGetTrending:
    """Tests for MarketRepo.get_trending(): filtering and ordering logic.

    Filters:
    - active == True
    - resolved == False
    - yes_price > 0.03
    - yes_price < 0.97
    - end_date is None OR end_date > now
    """

    async def test_returns_active_unresolved_markets(self, db_session):
        from src.storage.repositories import MarketRepo

        market = _make_market(
            active=True, resolved=False, yes_price=0.5,
            volume_24h=10_000,
        )
        db_session.add(market)
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.get_trending()
        assert len(results) == 1

    async def test_excludes_resolved_markets(self, db_session):
        from src.storage.repositories import MarketRepo

        resolved = _make_market(condition_id="resolved", resolved=True, active=True, yes_price=0.5)
        active = _make_market(condition_id="active", resolved=False, active=True, yes_price=0.5)
        db_session.add_all([resolved, active])
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.get_trending()
        assert len(results) == 1
        assert results[0].condition_id == "active"

    async def test_excludes_inactive_markets(self, db_session):
        from src.storage.repositories import MarketRepo

        inactive = _make_market(condition_id="inactive", active=False, resolved=False, yes_price=0.5)
        db_session.add(inactive)
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.get_trending()
        assert len(results) == 0

    async def test_excludes_extreme_low_price(self, db_session):
        """Markets with yes_price <= 0.03 should be excluded."""
        from src.storage.repositories import MarketRepo

        extreme_low = _make_market(condition_id="low", yes_price=0.03, active=True, resolved=False)
        normal = _make_market(condition_id="normal", yes_price=0.5, active=True, resolved=False)
        db_session.add_all([extreme_low, normal])
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.get_trending()
        assert len(results) == 1
        assert results[0].condition_id == "normal"

    async def test_excludes_extreme_high_price(self, db_session):
        """Markets with yes_price >= 0.97 should be excluded."""
        from src.storage.repositories import MarketRepo

        extreme_high = _make_market(condition_id="high", yes_price=0.97, active=True, resolved=False)
        normal = _make_market(condition_id="normal", yes_price=0.5, active=True, resolved=False)
        db_session.add_all([extreme_high, normal])
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.get_trending()
        assert len(results) == 1
        assert results[0].condition_id == "normal"

    async def test_boundary_prices_just_inside(self, db_session):
        """yes_price=0.04 (>0.03) and yes_price=0.96 (<0.97) should be included."""
        from src.storage.repositories import MarketRepo

        low_ok = _make_market(condition_id="low_ok", yes_price=0.04, active=True, resolved=False)
        high_ok = _make_market(condition_id="high_ok", yes_price=0.96, active=True, resolved=False)
        db_session.add_all([low_ok, high_ok])
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.get_trending()
        ids = {r.condition_id for r in results}
        assert "low_ok" in ids
        assert "high_ok" in ids

    async def test_excludes_expired_markets(self, db_session):
        """Markets whose end_date has passed should be excluded."""
        from src.storage.repositories import MarketRepo

        expired = _make_market(
            condition_id="expired",
            end_date=datetime.utcnow() - timedelta(hours=1),
            active=True, resolved=False, yes_price=0.5,
        )
        future = _make_market(
            condition_id="future",
            end_date=datetime.utcnow() + timedelta(days=30),
            active=True, resolved=False, yes_price=0.5,
        )
        db_session.add_all([expired, future])
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.get_trending()
        assert len(results) == 1
        assert results[0].condition_id == "future"

    async def test_includes_null_end_date(self, db_session):
        """Markets with no end_date (perpetual) should be included."""
        from src.storage.repositories import MarketRepo

        perpetual = _make_market(
            condition_id="perpetual", end_date=None,
            active=True, resolved=False, yes_price=0.5,
        )
        db_session.add(perpetual)
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.get_trending()
        assert len(results) == 1
        assert results[0].condition_id == "perpetual"

    async def test_ordered_by_volume_desc(self, db_session):
        from src.storage.repositories import MarketRepo

        m1 = _make_market(condition_id="m1", volume_24h=1000, active=True, resolved=False, yes_price=0.5)
        m2 = _make_market(condition_id="m2", volume_24h=5000, active=True, resolved=False, yes_price=0.5)
        m3 = _make_market(condition_id="m3", volume_24h=3000, active=True, resolved=False, yes_price=0.5)
        db_session.add_all([m1, m2, m3])
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.get_trending()
        assert results[0].condition_id == "m2"
        assert results[1].condition_id == "m3"
        assert results[2].condition_id == "m1"

    async def test_respects_limit(self, db_session):
        from src.storage.repositories import MarketRepo

        for i in range(20):
            m = _make_market(
                condition_id=f"m{i}", volume_24h=i * 1000,
                active=True, resolved=False, yes_price=0.5,
            )
            db_session.add(m)
        await db_session.commit()

        repo = MarketRepo(db_session)
        results = await repo.get_trending(limit=5)
        assert len(results) == 5


# ══════════════════════════════════════════════════════════════════════════
# Handler Input Validation Tests
# ══════════════════════════════════════════════════════════════════════════


class TestHandlerInputValidation:
    """Tests for input validation in Telegram command handlers."""

    def test_predict_max_query_length_constant(self):
        from src.telegram_bot.handlers.predictions import MAX_QUERY_LENGTH
        assert MAX_QUERY_LENGTH == 500

    def test_query_truncation_at_max_length(self):
        """Simulate the truncation logic used in handlers."""
        from src.telegram_bot.handlers.predictions import MAX_QUERY_LENGTH

        long_query = "a" * 1000
        truncated = long_query[:MAX_QUERY_LENGTH]
        assert len(truncated) == 500

    def test_query_shorter_than_max_unchanged(self):
        from src.telegram_bot.handlers.predictions import MAX_QUERY_LENGTH

        short_query = "bitcoin price"
        truncated = short_query[:MAX_QUERY_LENGTH]
        assert truncated == short_query


# ══════════════════════════════════════════════════════════════════════════
# Handler Output Tests (mocked Telegram objects)
# ══════════════════════════════════════════════════════════════════════════


def _mock_update_with_message(args=None):
    """Create a mock Telegram Update with a message."""
    update = MagicMock(spec=["message", "effective_chat", "callback_query"])
    update.message = AsyncMock()
    update.message.reply_text = AsyncMock()
    update.message.reply_chat_action = AsyncMock()
    update.effective_chat = MagicMock()
    update.effective_chat.id = 12345
    update.callback_query = None

    context = MagicMock()
    context.args = args
    context.user_data = {}

    return update, context


class TestTrendingCommandOutput:
    """Tests for trending_command handler output."""

    @pytest.mark.asyncio
    async def test_trending_no_markets(self):
        from src.telegram_bot.handlers.browse import trending_command

        update, context = _mock_update_with_message()

        with patch("src.telegram_bot.handlers.browse.async_session") as mock_session:
            mock_repo = AsyncMock()
            mock_repo.get_trending = AsyncMock(return_value=[])
            mock_ctx = AsyncMock()
            mock_ctx.__aenter__ = AsyncMock(return_value=MagicMock())
            mock_ctx.__aexit__ = AsyncMock(return_value=False)
            mock_session.return_value = mock_ctx

            with patch("src.telegram_bot.handlers.browse.MarketRepo") as MockRepo:
                MockRepo.return_value = mock_repo
                await trending_command(update, context)

        update.message.reply_text.assert_called_once()
        call_args = update.message.reply_text.call_args
        assert "No trending markets" in call_args[0][0]

    @pytest.mark.asyncio
    async def test_trending_with_markets(self):
        from src.telegram_bot.handlers.browse import trending_command

        markets = [
            _make_market(condition_id=f"m{i}", question=f"Trending market {i}?", slug=f"slug-{i}")
            for i in range(5)
        ]

        update, context = _mock_update_with_message()

        mock_repo = AsyncMock()
        mock_repo.get_trending = AsyncMock(return_value=markets)

        mock_session_instance = AsyncMock()
        mock_session_ctx = AsyncMock()
        mock_session_ctx.__aenter__ = AsyncMock(return_value=mock_session_instance)
        mock_session_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("src.telegram_bot.handlers.browse.async_session", return_value=mock_session_ctx),
            patch("src.telegram_bot.handlers.browse.MarketRepo", return_value=mock_repo),
        ):
            await trending_command(update, context)

        update.message.reply_text.assert_called_once()
        call_args = update.message.reply_text.call_args
        text = call_args[0][0]
        assert "Trending Markets" in text
        # Should use HTML parse mode
        assert call_args[1]["parse_mode"] == "HTML"


class TestMarketCommandOutput:
    """Tests for market_command handler output."""

    @pytest.mark.asyncio
    async def test_market_no_args_shows_usage(self):
        from src.telegram_bot.handlers.predictions import market_command

        update, context = _mock_update_with_message(args=None)
        context.args = None

        await market_command(update, context)

        update.message.reply_text.assert_called_once()
        call_text = update.message.reply_text.call_args[0][0]
        assert "Usage:" in call_text
        assert "&lt;query&gt;" in call_text

    @pytest.mark.asyncio
    async def test_market_empty_args_shows_usage(self):
        from src.telegram_bot.handlers.predictions import market_command

        update, context = _mock_update_with_message(args=[])
        context.args = []

        await market_command(update, context)

        update.message.reply_text.assert_called_once()
        call_text = update.message.reply_text.call_args[0][0]
        assert "Usage:" in call_text

    @pytest.mark.asyncio
    async def test_market_no_results(self):
        from src.telegram_bot.handlers.predictions import market_command

        update, context = _mock_update_with_message(args=["nonexistent"])

        mock_repo = AsyncMock()
        mock_repo.search = AsyncMock(return_value=[])

        mock_session_instance = AsyncMock()
        mock_session_ctx = AsyncMock()
        mock_session_ctx.__aenter__ = AsyncMock(return_value=mock_session_instance)
        mock_session_ctx.__aexit__ = AsyncMock(return_value=False)

        mock_gamma_instance = AsyncMock()
        mock_gamma_instance.search_markets = AsyncMock(return_value=[])
        mock_gamma_instance.close = AsyncMock()

        with (
            patch("src.telegram_bot.handlers.predictions.async_session", return_value=mock_session_ctx),
            patch("src.telegram_bot.handlers.predictions.MarketRepo", return_value=mock_repo),
            patch("src.polymarket.gamma_client.GammaClient", return_value=mock_gamma_instance),
            patch("config.settings.settings"),
        ):
            await market_command(update, context)

        call_text = update.message.reply_text.call_args[0][0]
        assert "No markets found" in call_text

    @pytest.mark.asyncio
    async def test_market_single_result_shows_info(self):
        from src.telegram_bot.handlers.predictions import market_command

        market = _make_market(question="Will BTC hit 100k?")
        update, context = _mock_update_with_message(args=["BTC"])

        mock_repo = AsyncMock()
        mock_repo.search = AsyncMock(return_value=[market])

        mock_session_instance = AsyncMock()
        mock_session_ctx = AsyncMock()
        mock_session_ctx.__aenter__ = AsyncMock(return_value=mock_session_instance)
        mock_session_ctx.__aexit__ = AsyncMock(return_value=False)

        mock_gamma_instance = AsyncMock()
        mock_gamma_instance.search_markets = AsyncMock(return_value=[])
        mock_gamma_instance.close = AsyncMock()

        with (
            patch("src.telegram_bot.handlers.predictions.async_session", return_value=mock_session_ctx),
            patch("src.telegram_bot.handlers.predictions.MarketRepo", return_value=mock_repo),
            patch("src.polymarket.gamma_client.GammaClient", return_value=mock_gamma_instance),
            patch("config.settings.settings"),
        ):
            await market_command(update, context)

        call_text = update.message.reply_text.call_args[0][0]
        # Single result shows market info card (not a list)
        assert "65%" in call_text  # yes_price

    @pytest.mark.asyncio
    async def test_market_multiple_results_shows_list(self):
        from src.telegram_bot.handlers.predictions import market_command

        markets = [
            _make_market(condition_id=f"m{i}", question=f"BTC market {i}?")
            for i in range(3)
        ]
        update, context = _mock_update_with_message(args=["BTC"])

        mock_repo = AsyncMock()
        mock_repo.search = AsyncMock(return_value=markets)

        mock_session_instance = AsyncMock()
        mock_session_ctx = AsyncMock()
        mock_session_ctx.__aenter__ = AsyncMock(return_value=mock_session_instance)
        mock_session_ctx.__aexit__ = AsyncMock(return_value=False)

        mock_gamma_instance = AsyncMock()
        mock_gamma_instance.search_markets = AsyncMock(return_value=[])
        mock_gamma_instance.close = AsyncMock()

        with (
            patch("src.telegram_bot.handlers.predictions.async_session", return_value=mock_session_ctx),
            patch("src.telegram_bot.handlers.predictions.MarketRepo", return_value=mock_repo),
            patch("src.polymarket.gamma_client.GammaClient", return_value=mock_gamma_instance),
            patch("config.settings.settings"),
        ):
            await market_command(update, context)

        call_text = update.message.reply_text.call_args[0][0]
        # Multiple results show a list format
        assert "1." in call_text
        assert "2." in call_text


class TestPredictCommandOutput:
    """Tests for predict_command handler output."""

    @pytest.mark.asyncio
    async def test_predict_no_args_shows_usage(self):
        from src.telegram_bot.handlers.predictions import predict_command

        update, context = _mock_update_with_message(args=None)
        context.args = None

        await predict_command(update, context)

        update.message.reply_text.assert_called_once()
        call_text = update.message.reply_text.call_args[0][0]
        assert "Usage:" in call_text
        assert "&lt;market query&gt;" in call_text

    @pytest.mark.asyncio
    async def test_predict_empty_args_shows_usage(self):
        from src.telegram_bot.handlers.predictions import predict_command

        update, context = _mock_update_with_message(args=[])
        context.args = []

        await predict_command(update, context)

        update.message.reply_text.assert_called_once()
        call_text = update.message.reply_text.call_args[0][0]
        assert "Usage:" in call_text

    @pytest.mark.asyncio
    async def test_predict_rate_limiting(self):
        from src.telegram_bot.handlers.predictions import (
            _PREDICT_COOLDOWN_SECONDS,
            _predict_cooldowns,
            predict_command,
        )

        update, context = _mock_update_with_message(args=["bitcoin"])
        chat_id = update.effective_chat.id

        # Simulate a recent call
        _predict_cooldowns[chat_id] = time.time()

        await predict_command(update, context)

        call_text = update.message.reply_text.call_args[0][0]
        assert "wait" in call_text.lower()

        # Cleanup
        del _predict_cooldowns[chat_id]

    @pytest.mark.asyncio
    async def test_predict_no_market_found(self):
        from src.telegram_bot.handlers.predictions import _predict_cooldowns, predict_command

        update, context = _mock_update_with_message(args=["nonexistent_xyz"])
        chat_id = update.effective_chat.id

        # Clear cooldown
        _predict_cooldowns.pop(chat_id, None)

        with patch("src.telegram_bot.handlers.predictions.async_session") as mock_session:
            mock_repo = AsyncMock()
            mock_repo.search = AsyncMock(return_value=[])
            mock_ctx = AsyncMock()
            mock_ctx.__aenter__ = AsyncMock(return_value=MagicMock())
            mock_ctx.__aexit__ = AsyncMock(return_value=False)
            mock_session.return_value = mock_ctx

            with patch("src.telegram_bot.handlers.predictions.MarketRepo") as MockRepo:
                MockRepo.return_value = mock_repo
                await predict_command(update, context)

        call_text = update.message.reply_text.call_args[0][0]
        assert "No markets found" in call_text

    @pytest.mark.asyncio
    async def test_predict_truncates_long_query(self):
        """Verify that queries longer than MAX_QUERY_LENGTH are truncated."""
        from src.telegram_bot.handlers.predictions import (
            MAX_QUERY_LENGTH,
            _predict_cooldowns,
            predict_command,
        )

        long_args = ["a" * 600]
        update, context = _mock_update_with_message(args=long_args)
        chat_id = update.effective_chat.id
        _predict_cooldowns.pop(chat_id, None)

        captured_query = None

        with patch("src.telegram_bot.handlers.predictions.async_session") as mock_session:
            mock_repo = AsyncMock()

            async def capture_search(query, **kwargs):
                nonlocal captured_query
                captured_query = query
                return []

            mock_repo.search = capture_search
            mock_ctx = AsyncMock()
            mock_ctx.__aenter__ = AsyncMock(return_value=MagicMock())
            mock_ctx.__aexit__ = AsyncMock(return_value=False)
            mock_session.return_value = mock_ctx

            with patch("src.telegram_bot.handlers.predictions.MarketRepo") as MockRepo:
                MockRepo.return_value = mock_repo
                await predict_command(update, context)

        assert captured_query is not None
        assert len(captured_query) <= MAX_QUERY_LENGTH


# ══════════════════════════════════════════════════════════════════════════
# HTML Safety Integration Tests
# ══════════════════════════════════════════════════════════════════════════


class TestHtmlSafetyIntegration:
    """Integration tests verifying all format functions produce valid HTML.

    These tests use adversarial inputs containing < > & characters to
    verify they are properly escaped in all format functions.
    """

    def test_format_prediction_html_safe(self):
        market = _make_market(question="Will price < $100 & volume > 1M?")
        prediction = _make_prediction(
            key_factors=json.dumps(["<script>", "A & B", "C > D"]),
            sources=json.dumps(["Source <1>", "A & B"]),
        )
        result = format_prediction(prediction, market)
        _assert_html_safe(result)

    def test_format_market_info_html_safe(self):
        market = _make_market(question="A <b>bold</b> & <script>alert</script>")
        result = format_market_info(market)
        _assert_html_safe(result)

    def test_format_market_list_html_safe(self):
        markets = [
            _make_market(question="Q with < and > and &", end_date=None),
            _make_market(condition_id="m2", question="<script>alert(1)</script>", end_date=None),
        ]
        result = format_market_list(markets)
        _assert_html_safe(result)

    def test_format_alert_notification_html_safe(self):
        market = _make_market(question="Price < $50 & vol > 1M?")
        result = format_alert_notification(market, 0.5, 0.6, 10)
        _assert_html_safe(result)

    def test_format_daily_digest_html_safe(self):
        market = _make_market(question="A & B < C > D?")
        prediction = _make_prediction()
        result = format_daily_digest(
            top_movers=[(market, 0.1)],
            predictions=[(prediction, market)],
            stats={"total_markets": 10},
        )
        _assert_html_safe(result)

    def test_format_pct_with_tiny_value_html_safe(self):
        """The critical bug: _format_pct(0.001) must not produce raw '<'."""
        result = _format_pct(0.0005)
        # Must use HTML entity, not raw <
        assert "&lt;" in result
        assert result.count("<") == 0  # no raw < at all


# ══════════════════════════════════════════════════════════════════════════
# Helper function
# ══════════════════════════════════════════════════════════════════════════


def _extract_question_text(html_output: str) -> str:
    """Extract the question text from a formatted market list item.

    This is a helper for verifying HTML escaping in questions.
    Strips known HTML tags to isolate dynamic content.
    """
    # Remove known safe tags
    cleaned = re.sub(r"</?(?:b|i|code|a)(?:\s[^>]*)?>", "", html_output)
    return cleaned
