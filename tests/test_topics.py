"""Tests for market discovery via Polymarket topics & events.

Covers:
- TagCache parsing, TTL, fuzzy matching
- Topic/event keyboards (callback data length)
- Event formatters
- Handler registration
"""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ── TagCache Tests ───────────────────────────────────────────────────────


class TestTagInfo:
    """TagInfo.from_api parsing."""

    def test_from_api_standard(self):
        from src.polymarket.tag_cache import TagInfo

        tag = TagInfo.from_api({"slug": "ai", "label": "AI"})
        assert tag.slug == "ai"
        assert tag.label == "AI"

    def test_from_api_alternate_keys(self):
        from src.polymarket.tag_cache import TagInfo

        tag = TagInfo.from_api({"tag_slug": "nba", "name": "NBA"})
        assert tag.slug == "nba"
        assert tag.label == "NBA"

    def test_from_api_slug_fallback_label(self):
        from src.polymarket.tag_cache import TagInfo

        tag = TagInfo.from_api({"slug": "crypto"})
        assert tag.slug == "crypto"
        assert tag.label == "crypto"


class TestCategoryInfo:
    """CategoryInfo.from_api parsing."""

    def test_from_api_with_parent(self):
        from src.polymarket.tag_cache import CategoryInfo

        cat = CategoryInfo.from_api({
            "slug": "nba",
            "label": "NBA",
            "parent": "sports",
            "tags": [{"slug": "nba-games"}, {"slug": "nba-mvp"}],
        })
        assert cat.slug == "nba"
        assert cat.label == "NBA"
        assert cat.parent_slug == "sports"
        assert cat.tags == ["nba-games", "nba-mvp"]

    def test_from_api_root_category(self):
        from src.polymarket.tag_cache import CategoryInfo

        cat = CategoryInfo.from_api({"slug": "politics", "name": "Politics"})
        assert cat.slug == "politics"
        assert cat.parent_slug == ""
        assert cat.tags == []


class TestTagCache:
    """TagCache functionality."""

    def test_is_stale_when_empty(self):
        from src.polymarket.tag_cache import TagCache

        cache = TagCache()
        assert cache.is_stale is True

    def test_is_stale_after_ttl(self):
        from src.polymarket.tag_cache import CACHE_TTL_SECONDS, TagCache

        cache = TagCache()
        cache._last_refresh = time.time() - CACHE_TTL_SECONDS - 1
        assert cache.is_stale is True

    def test_not_stale_within_ttl(self):
        from src.polymarket.tag_cache import TagCache

        cache = TagCache()
        cache._last_refresh = time.time()
        assert cache.is_stale is False

    def test_get_top_categories(self):
        from src.polymarket.tag_cache import CategoryInfo, TagCache

        cache = TagCache()
        cache._categories = [
            CategoryInfo(slug="sports", label="Sports", parent_slug=""),
            CategoryInfo(slug="nba", label="NBA", parent_slug="sports"),
            CategoryInfo(slug="politics", label="Politics", parent_slug=""),
        ]
        tops = cache.get_top_categories()
        assert len(tops) == 2
        assert tops[0].slug == "sports"
        assert tops[1].slug == "politics"

    def test_get_children(self):
        from src.polymarket.tag_cache import CategoryInfo, TagCache

        cache = TagCache()
        cache._categories = [
            CategoryInfo(slug="sports", label="Sports", parent_slug=""),
            CategoryInfo(slug="nba", label="NBA", parent_slug="sports"),
            CategoryInfo(slug="nfl", label="NFL", parent_slug="sports"),
            CategoryInfo(slug="politics", label="Politics", parent_slug=""),
        ]
        children = cache.get_children("sports")
        assert len(children) == 2
        slugs = {c.slug for c in children}
        assert slugs == {"nba", "nfl"}

    def test_get_tags_for_category(self):
        from src.polymarket.tag_cache import CategoryInfo, TagCache, TagInfo

        cache = TagCache()
        cache._tags = [
            TagInfo(slug="nba-games", label="NBA Games"),
            TagInfo(slug="nba-mvp", label="NBA MVP"),
            TagInfo(slug="bitcoin", label="Bitcoin"),
        ]
        cache._categories = [
            CategoryInfo(slug="sports", label="Sports", tags=["nba-games", "nba-mvp"]),
        ]
        tags = cache.get_tags_for_category("sports")
        assert len(tags) == 2
        assert {t.slug for t in tags} == {"nba-games", "nba-mvp"}

    def test_get_tags_for_missing_category(self):
        from src.polymarket.tag_cache import TagCache

        cache = TagCache()
        assert cache.get_tags_for_category("nonexistent") == []


class TestFuzzyMatch:
    """TagCache.fuzzy_match_tag."""

    def _make_cache(self):
        from src.polymarket.tag_cache import TagCache, TagInfo

        cache = TagCache()
        cache._tags = [
            TagInfo(slug="ai", label="AI"),
            TagInfo(slug="bitcoin", label="Bitcoin"),
            TagInfo(slug="ethereum", label="Ethereum"),
            TagInfo(slug="politics", label="Politics"),
            TagInfo(slug="nba", label="NBA"),
            TagInfo(slug="us-elections", label="US Elections"),
            TagInfo(slug="fed", label="Fed"),
            TagInfo(slug="openai", label="OpenAI"),
        ]
        return cache

    def test_exact_slug_match(self):
        cache = self._make_cache()
        assert cache.fuzzy_match_tag("ai") == "ai"
        assert cache.fuzzy_match_tag("bitcoin") == "bitcoin"

    def test_exact_label_match(self):
        cache = self._make_cache()
        assert cache.fuzzy_match_tag("Bitcoin") == "bitcoin"
        assert cache.fuzzy_match_tag("NBA") == "nba"

    def test_substring_match(self):
        cache = self._make_cache()
        assert cache.fuzzy_match_tag("election") == "us-elections"

    def test_fuzzy_close_match(self):
        cache = self._make_cache()
        # "bitcoi" is close to "bitcoin"
        result = cache.fuzzy_match_tag("bitcoi")
        assert result == "bitcoin"

    def test_no_match(self):
        cache = self._make_cache()
        assert cache.fuzzy_match_tag("xyznonexistent") is None

    def test_empty_tags(self):
        from src.polymarket.tag_cache import TagCache

        cache = TagCache()
        assert cache.fuzzy_match_tag("anything") is None

    @pytest.mark.asyncio
    async def test_ensure_loaded_calls_refresh_when_stale(self):
        from src.polymarket.tag_cache import TagCache

        cache = TagCache()
        cache.refresh = AsyncMock()
        await cache.ensure_loaded()
        cache.refresh.assert_called_once()

    @pytest.mark.asyncio
    async def test_ensure_loaded_skips_when_fresh(self):
        from src.polymarket.tag_cache import TagCache, TagInfo

        cache = TagCache()
        cache._last_refresh = time.time()
        cache._tags = [TagInfo(slug="test", label="Test")]
        cache.refresh = AsyncMock()
        await cache.ensure_loaded()
        cache.refresh.assert_not_called()


# ── Keyboard Tests ───────────────────────────────────────────────────────


class TestTopicKeyboards:
    """Keyboard builder tests."""

    def test_topics_keyboard_callback_data_length(self):
        from src.polymarket.tag_cache import CategoryInfo
        from src.telegram_bot.keyboards import topics_keyboard

        cats = [
            CategoryInfo(slug="politics", label="Politics"),
            CategoryInfo(slug="crypto", label="Crypto"),
            CategoryInfo(slug="sports", label="Sports"),
        ]
        kb = topics_keyboard(cats)
        for row in kb.inline_keyboard:
            for btn in row:
                assert len(btn.callback_data) <= 64, (
                    f"Callback data too long: {btn.callback_data}"
                )

    def test_subtopics_keyboard_has_back_button(self):
        from src.polymarket.tag_cache import TagInfo
        from src.telegram_bot.keyboards import subtopics_keyboard

        tags = [TagInfo(slug="nba", label="NBA")]
        kb = subtopics_keyboard(tags)
        last_row = kb.inline_keyboard[-1]
        assert any("t_back" in btn.callback_data for btn in last_row)

    def test_event_list_keyboard_callback_data(self):
        from src.telegram_bot.keyboards import event_list_keyboard

        events = [("12345", "Test Event")]
        kb = event_list_keyboard(events)
        first_btn = kb.inline_keyboard[0][0]
        assert first_btn.callback_data == "t_evt:12345"
        assert len(first_btn.callback_data) <= 64

    def test_category_keyboard_dynamic(self):
        from src.polymarket.tag_cache import CategoryInfo
        from src.telegram_bot.keyboards import category_keyboard

        cats = [
            CategoryInfo(slug="tech", label="Technology"),
            CategoryInfo(slug="science", label="Science"),
        ]
        kb = category_keyboard(dynamic_categories=cats)
        buttons = [btn for row in kb.inline_keyboard for btn in row]
        assert len(buttons) == 2
        assert buttons[0].callback_data == "category:tech"

    def test_category_keyboard_fallback(self):
        from src.telegram_bot.keyboards import category_keyboard

        kb = category_keyboard()
        buttons = [btn for row in kb.inline_keyboard for btn in row]
        assert len(buttons) == 6  # Hardcoded fallback


# ── Formatter Tests ──────────────────────────────────────────────────────


class TestEventFormatters:
    """Event formatting tests."""

    def _make_event(self, title="Test Event", markets=None, volume=1000.0):
        from src.polymarket.models import Event, Market, Token

        if markets is None:
            markets = [
                Market(
                    condition_id="c1",
                    question="Will X happen?",
                    tokens=[Token(token_id="t1", outcome="Yes", price=0.65)],
                    volume_24h=500.0,
                ),
            ]
        return Event(
            id="evt1",
            slug="test-event",
            title=title,
            volume=volume,
            liquidity=500.0,
            markets=markets,
        )

    def test_format_event_list(self):
        from src.telegram_bot.formatters import format_event_list

        events = [self._make_event()]
        text = format_event_list(events, title="Test")
        assert "Test" in text
        assert "Test Event" in text
        assert "1 markets" in text

    def test_format_event_list_empty(self):
        from src.telegram_bot.formatters import format_event_list

        text = format_event_list([], title="Empty")
        assert "No events found" in text

    def test_format_event_detail(self):
        from src.telegram_bot.formatters import format_event_detail

        event = self._make_event()
        text = format_event_detail(event)
        assert "Test Event" in text
        assert "Will X happen?" in text
        assert "65%" in text
        assert "polymarket.com" in text

    def test_format_event_detail_no_markets(self):
        from src.telegram_bot.formatters import format_event_detail

        event = self._make_event(markets=[])
        text = format_event_detail(event)
        assert "No markets" in text


# ── Welcome/Help Text Tests ─────────────────────────────────────────────


class TestUpdatedHelpText:
    """Verify /topics and /events appear in help text."""

    def test_welcome_mentions_topics(self):
        from src.telegram_bot.formatters import format_welcome

        text = format_welcome()
        assert "/topics" in text

    def test_help_mentions_topics_and_events(self):
        from src.telegram_bot.formatters import format_help

        text = format_help()
        assert "/topics" in text
        assert "/events" in text


# ── Handler Registration Test ────────────────────────────────────────────


class TestTopicHandlers:
    """Verify handler module exposes correct handlers."""

    def test_get_handlers_returns_list(self):
        from src.telegram_bot.handlers.topics import get_handlers

        handlers = get_handlers()
        assert len(handlers) == 6  # 2 commands + 4 callbacks

    def test_handler_types(self):
        from telegram.ext import CallbackQueryHandler, CommandHandler

        from src.telegram_bot.handlers.topics import get_handlers

        handlers = get_handlers()
        commands = [h for h in handlers if isinstance(h, CommandHandler)]
        callbacks = [h for h in handlers if isinstance(h, CallbackQueryHandler)]
        assert len(commands) == 2
        assert len(callbacks) == 4


# ── GammaClient API Methods Test ────────────────────────────────────────


class TestGammaClientNewMethods:
    """Verify new GammaClient methods exist and work."""

    @pytest.mark.asyncio
    async def test_get_tags(self):
        from src.polymarket.gamma_client import GammaClient

        client = GammaClient()
        client._get = AsyncMock(return_value=[
            {"slug": "ai", "label": "AI"},
            {"slug": "bitcoin", "label": "Bitcoin"},
        ])
        tags = await client.get_tags()
        assert len(tags) == 2
        assert tags[0]["slug"] == "ai"

    @pytest.mark.asyncio
    async def test_get_categories(self):
        from src.polymarket.gamma_client import GammaClient

        client = GammaClient()
        client._get = AsyncMock(return_value=[
            {"slug": "politics", "label": "Politics"},
        ])
        cats = await client.get_categories()
        assert len(cats) == 1

    @pytest.mark.asyncio
    async def test_get_events_by_tag(self):
        from src.polymarket.gamma_client import GammaClient

        client = GammaClient()
        client._get = AsyncMock(return_value=[
            {
                "id": "1",
                "slug": "test",
                "title": "Test Event",
                "markets": [
                    {
                        "condition_id": "c1",
                        "question": "Test?",
                        "outcomePrices": '["0.5", "0.5"]',
                    }
                ],
            }
        ])
        events = await client.get_events_by_tag("ai", limit=5)
        assert len(events) == 1
        assert events[0].title == "Test Event"
        assert len(events[0].markets) == 1

    @pytest.mark.asyncio
    async def test_get_tags_handles_non_list(self):
        from src.polymarket.gamma_client import GammaClient

        client = GammaClient()
        client._get = AsyncMock(return_value={"error": "not found"})
        tags = await client.get_tags()
        assert tags == []

    @pytest.mark.asyncio
    async def test_get_categories_handles_non_list(self):
        from src.polymarket.gamma_client import GammaClient

        client = GammaClient()
        client._get = AsyncMock(return_value={"error": "not found"})
        cats = await client.get_categories()
        assert cats == []
