"""Tests for Tier 1-2 improvements: agentic search, advanced calibration,
meta-evaluator, foreknowledge detection, hybrid retrieval."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ── Agentic Search Tests ─────────────────────────────────────────────────


class TestAgenticSearch:
    """Tests for the agentic adaptive search capability of forecasters."""

    def test_search_tools_defined(self):
        from src.agents.workers.forecaster import SEARCH_TOOLS

        assert len(SEARCH_TOOLS) == 2
        names = {t["name"] for t in SEARCH_TOOLS}
        assert names == {"search_news", "search_markets"}

    def test_search_guidance_per_perspective(self):
        from src.agents.workers.forecaster import SEARCH_GUIDANCE

        assert "base_rate" in SEARCH_GUIDANCE
        assert "news_driven" in SEARCH_GUIDANCE
        assert "market_signal" in SEARCH_GUIDANCE

        # Base rate should focus on historical parallels
        assert "Historical" in SEARCH_GUIDANCE["base_rate"] or "historical" in SEARCH_GUIDANCE["base_rate"].lower()
        # News driven should search for breaking news
        assert "news" in SEARCH_GUIDANCE["news_driven"].lower()

    def test_perspective_tools_base_rate(self):
        from src.agents.workers.forecaster import Forecaster

        f = Forecaster("base_rate")
        tools = f._get_perspective_tools()
        # base_rate should only get market search (no news)
        assert len(tools) == 1
        assert tools[0]["name"] == "search_markets"

    def test_perspective_tools_news_driven(self):
        from src.agents.workers.forecaster import Forecaster

        f = Forecaster("news_driven")
        tools = f._get_perspective_tools()
        # news_driven should get both tools
        assert len(tools) == 2

    def test_perspective_tools_market_signal(self):
        from src.agents.workers.forecaster import Forecaster

        f = Forecaster("market_signal")
        tools = f._get_perspective_tools()
        # market_signal should only get market search (no news)
        assert len(tools) == 1
        assert tools[0]["name"] == "search_markets"

    def test_build_prompt_basic(self):
        from src.agents.workers.forecaster import Forecaster

        f = Forecaster("base_rate")
        prompt = f._build_prompt("Will X happen?")
        assert "Market question: Will X happen?" in prompt
        assert "Output valid JSON" in prompt

    def test_build_prompt_with_context(self):
        from src.agents.workers.forecaster import Forecaster

        f = Forecaster("news_driven")
        prompt = f._build_prompt(
            "Will BTC hit 100k?",
            market_data={"yes_price": 0.6, "volume_24h": 50000, "liquidity": 100000},
            news_context="Bitcoin surges on ETF approval",
            temporal_context="30 days remaining",
            calibration_context="System tends to be overconfident",
        )
        assert "YES price: 0.6" in prompt
        assert "Bitcoin surges" in prompt
        assert "30 days" in prompt
        assert "overconfident" in prompt

    def test_parse_response_valid(self):
        from src.agents.workers.forecaster import Forecaster

        f = Forecaster("base_rate")
        result = {
            "content": json.dumps({
                "probability": 0.65,
                "reasoning": "Test reasoning",
                "key_factors": ["factor1"],
                "confidence_note": "test",
            }),
            "model": "test-model",
            "cost_usd": 0.01,
        }
        parsed = f._parse_response(result)
        assert parsed["probability"] == 0.65
        assert parsed["perspective"] == "base_rate"

    def test_parse_response_invalid_json(self):
        from src.agents.workers.forecaster import Forecaster

        f = Forecaster("news_driven")
        result = {
            "content": "This is not JSON at all",
            "model": "test-model",
            "cost_usd": 0.01,
        }
        parsed = f._parse_response(result)
        assert parsed["probability"] == 0.5  # Default fallback
        assert parsed["perspective"] == "news_driven"

    @pytest.mark.asyncio
    async def test_search_news_handler_no_rag(self):
        from src.agents.workers.forecaster import _handle_search_news

        # Mock at the point of import inside the handler
        with patch.dict("sys.modules", {"src.rag.retriever": MagicMock(
            retrieve_context=AsyncMock(side_effect=Exception("no RAG"))
        )}):
            result = await _handle_search_news({"query": "test"})
            assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_search_markets_handler_no_db(self):
        from src.agents.workers.forecaster import _handle_search_markets

        # Should gracefully handle missing DB
        result = await _handle_search_markets({"query": "test"})
        assert isinstance(result, str)

    def test_forecast_accepts_agentic_param(self):
        """Verify the forecast method signature accepts agentic_search."""
        from src.agents.workers.forecaster import Forecaster

        f = Forecaster("base_rate")
        # Just verify the method signature accepts the parameter
        import inspect
        sig = inspect.signature(f.forecast)
        assert "agentic_search" in sig.parameters


# ── Advanced Calibration Tests ────────────────────────────────────────────


class TestAdvancedCalibration:
    """Tests for temperature scaling, extremity correction, and per-category calibration."""

    def test_fit_temperature_insufficient_data(self):
        from src.scoring.calibration import _fit_temperature

        result = _fit_temperature([(0.5, 1)] * 5)
        assert result is None

    def test_fit_temperature_well_calibrated(self):
        from src.scoring.calibration import _fit_temperature

        # Perfectly calibrated data: T should be close to 1.0
        predictions = []
        import random
        random.seed(42)
        for _ in range(50):
            p = random.random()
            outcome = 1 if random.random() < p else 0
            predictions.append((p, outcome))

        t = _fit_temperature(predictions)
        assert t is not None
        # For well-calibrated data, temperature should be near 1.0
        assert 0.5 < t < 2.0

    def test_fit_temperature_overconfident(self):
        from src.scoring.calibration import _fit_temperature

        # Overconfident: predicts extremes but outcomes are moderate
        predictions = [
            (0.95, 1), (0.95, 0), (0.95, 1), (0.95, 0), (0.95, 1),
            (0.05, 0), (0.05, 1), (0.05, 0), (0.05, 1), (0.05, 0),
            (0.90, 1), (0.90, 0), (0.10, 0), (0.10, 1),
        ]
        t = _fit_temperature(predictions)
        assert t is not None
        # Overconfident system should have T > 1.0
        assert t > 1.0

    def test_apply_temperature_identity(self):
        from src.scoring.calibration import _apply_temperature

        # T=1.0 should be approximately identity
        result = _apply_temperature(0.7, 1.0)
        assert abs(result - 0.7) < 0.01

    def test_apply_temperature_softens(self):
        from src.scoring.calibration import _apply_temperature

        # T > 1 should soften (pull toward 0.5)
        result_high = _apply_temperature(0.9, 2.0)
        assert result_high < 0.9

        result_low = _apply_temperature(0.1, 2.0)
        assert result_low > 0.1

    def test_apply_temperature_sharpens(self):
        from src.scoring.calibration import _apply_temperature

        # T < 1 should sharpen (push away from 0.5)
        result_high = _apply_temperature(0.7, 0.5)
        assert result_high > 0.7

        result_low = _apply_temperature(0.3, 0.5)
        assert result_low < 0.3

    def test_extremity_correction_high(self):
        from src.scoring.calibration import _apply_extremity_correction

        # Extreme high prediction should be dampened
        result = _apply_extremity_correction(0.95)
        assert result < 0.95
        assert result >= 0.85  # Should not go below threshold

    def test_extremity_correction_low(self):
        from src.scoring.calibration import _apply_extremity_correction

        # Extreme low prediction should be dampened
        result = _apply_extremity_correction(0.05)
        assert result > 0.05
        assert result <= 0.15  # Should not go above threshold

    def test_extremity_correction_moderate(self):
        from src.scoring.calibration import _apply_extremity_correction

        # Moderate predictions should not be affected
        result = _apply_extremity_correction(0.5)
        assert result == 0.5

        result = _apply_extremity_correction(0.7)
        assert result == 0.7

    def test_calibration_adjustment_with_temperature(self):
        from src.scoring.calibration import _calibration_cache, apply_calibration_adjustment

        # Setup cache with temperature and buckets
        _calibration_cache["buckets"] = [
            {"bin_center": 0.1, "predicted_avg": 0.1, "observed_freq": 0.15, "count": 10},
            {"bin_center": 0.3, "predicted_avg": 0.3, "observed_freq": 0.25, "count": 10},
            {"bin_center": 0.5, "predicted_avg": 0.5, "observed_freq": 0.45, "count": 10},
            {"bin_center": 0.7, "predicted_avg": 0.7, "observed_freq": 0.60, "count": 10},
            {"bin_center": 0.9, "predicted_avg": 0.9, "observed_freq": 0.80, "count": 10},
        ]
        _calibration_cache["temperature"] = 1.5  # Overconfident
        _calibration_cache["category_temperatures"] = {}
        _calibration_cache["timestamp"] = 0

        result = apply_calibration_adjustment(0.9)
        assert result is not None
        # Should be pulled lower (temperature softening + extremity correction)
        assert result < 0.9

        # Cleanup
        _calibration_cache["buckets"] = []
        _calibration_cache["temperature"] = None
        _calibration_cache["category_temperatures"] = {}
        _calibration_cache["timestamp"] = 0

    def test_calibration_adjustment_category_specific(self):
        from src.scoring.calibration import _calibration_cache, apply_calibration_adjustment

        _calibration_cache["buckets"] = [
            {"bin_center": 0.1, "predicted_avg": 0.1, "observed_freq": 0.1, "count": 10},
            {"bin_center": 0.3, "predicted_avg": 0.3, "observed_freq": 0.3, "count": 10},
            {"bin_center": 0.5, "predicted_avg": 0.5, "observed_freq": 0.5, "count": 10},
            {"bin_center": 0.7, "predicted_avg": 0.7, "observed_freq": 0.7, "count": 10},
            {"bin_center": 0.9, "predicted_avg": 0.9, "observed_freq": 0.9, "count": 10},
        ]
        _calibration_cache["temperature"] = 1.0  # Global: well calibrated
        _calibration_cache["category_temperatures"] = {
            "crypto": 2.0,  # Crypto: very overconfident
        }
        _calibration_cache["timestamp"] = 0

        # Crypto predictions should use crypto-specific temperature
        result_crypto = apply_calibration_adjustment(0.8, category="crypto")
        # Non-crypto should use global temperature
        result_other = apply_calibration_adjustment(0.8, category="politics")

        assert result_crypto is not None
        assert result_other is not None
        # Crypto should be more dampened (T=2.0 vs T=1.0)
        assert result_crypto < result_other

        # Cleanup
        _calibration_cache["buckets"] = []
        _calibration_cache["temperature"] = None
        _calibration_cache["category_temperatures"] = {}
        _calibration_cache["timestamp"] = 0

    def test_platt_scaling_fallback(self):
        from src.scoring.calibration import _platt_scaling_fallback

        buckets = [
            {"predicted_avg": 0.2, "observed_freq": 0.3, "count": 5},
            {"predicted_avg": 0.5, "observed_freq": 0.5, "count": 5},
            {"predicted_avg": 0.8, "observed_freq": 0.7, "count": 5},
        ]
        result = _platt_scaling_fallback(0.5, buckets)
        assert result is not None
        assert abs(result - 0.5) < 0.01

    def test_get_adjustments_includes_temperature_info(self):
        from src.scoring.calibration import _calibration_cache, get_calibration_adjustments

        _calibration_cache["buckets"] = [
            {"bin_center": 0.1, "predicted_avg": 0.1, "observed_freq": 0.15, "count": 10},
            {"bin_center": 0.5, "predicted_avg": 0.5, "observed_freq": 0.45, "count": 10},
            {"bin_center": 0.9, "predicted_avg": 0.9, "observed_freq": 0.80, "count": 10},
        ]
        _calibration_cache["temperature"] = 1.5
        _calibration_cache["timestamp"] = 0

        result = get_calibration_adjustments()
        assert "OVERCONFIDENT" in result
        assert "T=1.50" in result

        # Cleanup
        _calibration_cache["buckets"] = []
        _calibration_cache["temperature"] = None
        _calibration_cache["timestamp"] = 0


# ── Meta-Evaluator Tests ─────────────────────────────────────────────────


class TestMetaEvaluator:
    """Tests for the reasoning quality meta-evaluator."""

    @pytest.mark.asyncio
    async def test_evaluate_with_mocked_llm(self):
        from src.agents.workers.meta_evaluator import evaluate_reasoning_quality

        mock_response = {
            "content": json.dumps({
                "evaluations": [
                    {
                        "perspective": "base_rate",
                        "evidence_quality": 8,
                        "logical_coherence": 9,
                        "base_rate_awareness": 10,
                        "counter_arguments": 7,
                        "independence": 8,
                        "overall_score": 8.4,
                        "brief_assessment": "Strong base rate analysis",
                    },
                    {
                        "perspective": "news_driven",
                        "evidence_quality": 6,
                        "logical_coherence": 7,
                        "base_rate_awareness": 5,
                        "counter_arguments": 4,
                        "independence": 3,
                        "overall_score": 5.0,
                        "brief_assessment": "Weak, just anchored to market price",
                    },
                ],
                "evaluation_summary": "Base rate forecaster provided stronger reasoning",
                "recommended_weights": [0.65, 0.35],
            }),
            "cost_usd": 0.001,
        }

        with patch("src.agents.workers.meta_evaluator.llm") as mock_llm:
            mock_llm.chat = AsyncMock(return_value=mock_response)

            result = await evaluate_reasoning_quality(
                "Will X happen?",
                [
                    {
                        "probability": 0.6,
                        "reasoning": "Base rate analysis...",
                        "key_factors": ["historical data"],
                        "perspective": "base_rate",
                    },
                    {
                        "probability": 0.7,
                        "reasoning": "Market shows...",
                        "key_factors": ["market price"],
                        "perspective": "news_driven",
                    },
                ],
            )

        assert result is not None
        assert len(result["weights"]) == 2
        assert abs(sum(result["weights"]) - 1.0) < 0.01
        assert result["weights"][0] > result["weights"][1]  # base_rate should be weighted higher
        assert result["evaluation_summary"]

    @pytest.mark.asyncio
    async def test_evaluate_insufficient_forecasters(self):
        from src.agents.workers.meta_evaluator import evaluate_reasoning_quality

        result = await evaluate_reasoning_quality(
            "Will X happen?",
            [{"probability": 0.5, "reasoning": "test"}],
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_evaluate_handles_wrong_weight_count(self):
        from src.agents.workers.meta_evaluator import evaluate_reasoning_quality

        mock_response = {
            "content": json.dumps({
                "evaluations": [],
                "evaluation_summary": "test",
                "recommended_weights": [0.5, 0.3],  # Wrong count for 3 forecasters
            }),
            "cost_usd": 0.001,
        }

        with patch("src.agents.workers.meta_evaluator.llm") as mock_llm:
            mock_llm.chat = AsyncMock(return_value=mock_response)

            result = await evaluate_reasoning_quality(
                "Will X happen?",
                [
                    {"probability": 0.5, "reasoning": "a", "perspective": "base_rate"},
                    {"probability": 0.6, "reasoning": "b", "perspective": "news_driven"},
                    {"probability": 0.7, "reasoning": "c", "perspective": "market_signal"},
                ],
            )

        assert result is not None
        # Should fall back to equal weights
        assert len(result["weights"]) == 3
        for w in result["weights"]:
            assert abs(w - 1 / 3) < 0.01

    @pytest.mark.asyncio
    async def test_evaluate_handles_llm_failure(self):
        from src.agents.workers.meta_evaluator import evaluate_reasoning_quality

        with patch("src.agents.workers.meta_evaluator.llm") as mock_llm:
            mock_llm.chat = AsyncMock(side_effect=Exception("API error"))

            result = await evaluate_reasoning_quality(
                "Will X happen?",
                [
                    {"probability": 0.5, "reasoning": "a", "perspective": "base_rate"},
                    {"probability": 0.6, "reasoning": "b", "perspective": "news_driven"},
                ],
            )

        assert result is None


# ── Foreknowledge Detection Tests ─────────────────────────────────────────


class TestForeknowledgeDetection:
    """Tests for foreknowledge bias detection."""

    def test_no_end_date(self):
        from src.agents.temporal import check_foreknowledge_bias

        market = MagicMock()
        market.end_date = None
        result = check_foreknowledge_bias(market)
        assert result is None

    def test_clearly_contaminated(self):
        from src.agents.temporal import check_foreknowledge_bias

        market = MagicMock()
        # End date well before any model's training cutoff
        market.end_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        result = check_foreknowledge_bias(market)

        assert result is not None
        assert result["is_contaminated"] is True
        assert result["confidence_discount"] == 0.5
        assert "training cutoff" in result["warning"].lower() or "training" in result["warning"].lower()

    def test_near_cutoff(self):
        from src.agents.temporal import check_foreknowledge_bias

        market = MagicMock()
        # End date just after training cutoff -- may have partial info
        market.end_date = datetime(2025, 4, 15, tzinfo=timezone.utc)
        result = check_foreknowledge_bias(market)

        assert result is not None
        # Should be flagged as potentially contaminated
        assert result["is_contaminated"] is True
        assert result["confidence_discount"] == 0.25

    def test_future_market(self):
        from src.agents.temporal import check_foreknowledge_bias

        market = MagicMock()
        # End date far in the future
        market.end_date = datetime.now(timezone.utc) + timedelta(days=365)
        result = check_foreknowledge_bias(market)

        assert result is not None
        assert result["is_contaminated"] is False
        assert result["confidence_discount"] == 0.0

    def test_naive_datetime_handling(self):
        from src.agents.temporal import check_foreknowledge_bias

        market = MagicMock()
        # Naive datetime should be treated as UTC
        market.end_date = datetime(2024, 1, 1)
        result = check_foreknowledge_bias(market)

        assert result is not None
        assert result["is_contaminated"] is True

    def test_model_cutoff_lookup(self):
        from src.agents.temporal import MODEL_KNOWLEDGE_CUTOFFS

        # Verify all models have cutoff dates
        assert "default" in MODEL_KNOWLEDGE_CUTOFFS
        for model, cutoff in MODEL_KNOWLEDGE_CUTOFFS.items():
            assert isinstance(cutoff, datetime)
            assert cutoff.tzinfo is not None


# ── Hybrid Retrieval Tests ────────────────────────────────────────────────
# NOTE: These tests import from retriever which depends on ChromaDB.
# On Python 3.14 ChromaDB has a pydantic v1 compatibility issue,
# so we test BM25 and RRF logic in isolation using mock imports.


class TestHybridRetrieval:
    """Tests for BM25, RRF fusion, and cross-encoder reranking."""

    def _import_retriever(self):
        """Import retriever module, skipping if ChromaDB is unavailable."""
        try:
            from src.rag.retriever import (
                BM25Index,
                _bm25_search,
                _doc_id,
                _reciprocal_rank_fusion,
                _tokenize,
            )
            return BM25Index, _bm25_search, _doc_id, _reciprocal_rank_fusion, _tokenize
        except Exception:
            pytest.skip("ChromaDB not available on this Python version")

    def test_bm25_index_basic(self):
        BM25Index, _, _, _, _ = self._import_retriever()

        bm25 = BM25Index()
        docs = [
            {"document": "Bitcoin price surges to new all-time high"},
            {"document": "Ethereum gas fees drop significantly"},
            {"document": "Federal Reserve announces interest rate decision"},
        ]
        bm25.index(docs)

        assert bm25.corpus_size == 3
        assert bm25.avg_dl > 0

    def test_bm25_search(self):
        BM25Index, _, _, _, _ = self._import_retriever()

        bm25 = BM25Index()
        docs = [
            {"document": "Bitcoin price surges to new all-time high"},
            {"document": "Ethereum gas fees drop significantly"},
            {"document": "Federal Reserve announces interest rate decision"},
        ]
        bm25.index(docs)

        results = bm25.search("Bitcoin price", n_results=2)
        assert len(results) >= 1
        # First result should be the Bitcoin document (index 0)
        assert results[0][0] == 0
        assert results[0][1] > 0  # Positive score

    def test_bm25_no_match(self):
        BM25Index, _, _, _, _ = self._import_retriever()

        bm25 = BM25Index()
        docs = [
            {"document": "Bitcoin price surges"},
            {"document": "Ethereum gas fees drop"},
        ]
        bm25.index(docs)

        results = bm25.search("zebra migration patterns", n_results=5)
        assert len(results) == 0

    def test_bm25_empty_corpus(self):
        BM25Index, _, _, _, _ = self._import_retriever()

        bm25 = BM25Index()
        bm25.index([])
        results = bm25.search("test", n_results=5)
        assert results == []

    def test_reciprocal_rank_fusion(self):
        _, _, _, _reciprocal_rank_fusion, _ = self._import_retriever()

        # Two ranked lists with some overlap
        list1 = ["doc_a", "doc_b", "doc_c"]
        list2 = ["doc_b", "doc_d", "doc_a"]

        fused = _reciprocal_rank_fusion([list1, list2])

        # doc_b should rank highest (rank 2 in list1, rank 1 in list2)
        # doc_a should also rank high (rank 1 in list1, rank 3 in list2)
        assert "doc_b" in fused[:2]
        assert "doc_a" in fused[:2]
        assert len(fused) == 4  # All unique docs present

    def test_reciprocal_rank_fusion_single_list(self):
        _, _, _, _reciprocal_rank_fusion, _ = self._import_retriever()

        result = _reciprocal_rank_fusion([["a", "b", "c"]])
        assert result == ["a", "b", "c"]

    def test_tokenize(self):
        _, _, _, _, _tokenize = self._import_retriever()

        tokens = _tokenize("Bitcoin's price surged 10% today!")
        assert "bitcoin" in tokens
        assert "price" in tokens
        assert "surged" in tokens
        assert "10" in tokens

    def test_doc_id_generation(self):
        _, _, _doc_id, _, _ = self._import_retriever()

        doc = {
            "document": "Test document content",
            "metadata": {"source": "Reuters", "title": "Test Article"},
        }
        doc_id = _doc_id(doc)
        assert "Reuters" in doc_id
        assert "Test Article" in doc_id

    def test_bm25_search_wrapper(self):
        _, _bm25_search, _, _, _ = self._import_retriever()

        docs = [
            {"document": "Bitcoin reaches 100k milestone", "metadata": {"source": "A"}},
            {"document": "Federal reserve meeting notes", "metadata": {"source": "B"}},
            {"document": "Bitcoin mining difficulty increases", "metadata": {"source": "C"}},
        ]
        results = _bm25_search(docs, "Bitcoin mining", n_results=2)
        assert len(results) >= 1
        # Bitcoin mining document should be highest ranked
        assert "mining" in results[0]["document"].lower()


# ── Consensus Integration Tests ──────────────────────────────────────────


class TestConsensusIntegration:
    """Tests for the updated consensus engine with all improvements."""

    def test_consensus_accepts_agentic_param(self):
        """Verify run_consensus_prediction accepts agentic_search parameter."""
        import inspect
        from src.agents.consensus import run_consensus_prediction

        sig = inspect.signature(run_consensus_prediction)
        assert "agentic_search" in sig.parameters
        # Default should be True
        assert sig.parameters["agentic_search"].default is True

    def test_calibration_adjustment_accepts_category(self):
        """Verify apply_calibration_adjustment accepts category parameter."""
        import inspect
        from src.scoring.calibration import apply_calibration_adjustment

        sig = inspect.signature(apply_calibration_adjustment)
        assert "category" in sig.parameters


# ── Temperature Scaling Edge Cases ────────────────────────────────────────


class TestTemperatureScalingEdgeCases:
    def test_extreme_probabilities(self):
        from src.scoring.calibration import _apply_temperature

        # Should handle very extreme probabilities without blowing up
        result_high = _apply_temperature(0.999, 1.5)
        assert 0.01 <= result_high <= 0.99

        result_low = _apply_temperature(0.001, 1.5)
        assert 0.01 <= result_low <= 0.99

    def test_temperature_at_boundary(self):
        from src.scoring.calibration import _apply_temperature

        # Temperature of exactly 1.0
        result = _apply_temperature(0.5, 1.0)
        assert abs(result - 0.5) < 0.01

        # 0.5 should always map to ~0.5 regardless of temperature
        result2 = _apply_temperature(0.5, 3.0)
        assert abs(result2 - 0.5) < 0.01

    def test_fit_temperature_deterministic(self):
        from src.scoring.calibration import _fit_temperature

        # Same data should give same result
        data = [(0.8, 1), (0.2, 0)] * 10
        t1 = _fit_temperature(data)
        t2 = _fit_temperature(data)
        assert t1 == t2


# ── A-MEM Knowledge Graph Tests ─────────────────────────────────────────


class TestKeywordExtraction:
    """Tests for keyword extraction from text."""

    def test_basic_extraction(self):
        from src.memory.knowledge_graph import extract_keywords

        keywords = extract_keywords("Bitcoin price surges to new all-time high after ETF approval")
        assert "bitcoin" in keywords
        assert "surges" in keywords
        assert "approval" in keywords

    def test_stop_words_removed(self):
        from src.memory.knowledge_graph import extract_keywords

        keywords = extract_keywords("Will the president win the election this year?")
        # Stop words like "the", "will", "this" should be removed
        assert "the" not in keywords
        assert "this" not in keywords

    def test_max_keywords(self):
        from src.memory.knowledge_graph import extract_keywords

        text = "a b c d e f g h i j k l m n o p q r s t u v w x y z " * 5
        keywords = extract_keywords(text, max_keywords=5)
        assert len(keywords) <= 5

    def test_empty_text(self):
        from src.memory.knowledge_graph import extract_keywords

        keywords = extract_keywords("")
        assert keywords == []

    def test_frequency_ordering(self):
        from src.memory.knowledge_graph import extract_keywords

        text = "bitcoin bitcoin bitcoin ethereum ethereum solana"
        keywords = extract_keywords(text, max_keywords=3)
        assert keywords[0] == "bitcoin"
        assert keywords[1] == "ethereum"
        assert keywords[2] == "solana"


class TestTagInference:
    """Tests for semantic tag inference."""

    def test_category_tag(self):
        from src.memory.knowledge_graph import infer_tags

        tags = infer_tags("Will X happen?", category="politics")
        assert "cat:politics" in tags

    def test_domain_detection_crypto(self):
        from src.memory.knowledge_graph import infer_tags

        tags = infer_tags("Will Bitcoin reach $100k by end of year?")
        assert "domain:crypto" in tags

    def test_domain_detection_politics(self):
        from src.memory.knowledge_graph import infer_tags

        tags = infer_tags("Will the president win the election?")
        assert "domain:politics" in tags

    def test_bias_tag_from_lesson(self):
        from src.memory.knowledge_graph import infer_tags

        tags = infer_tags(
            "Will X happen?",
            lesson="We were overconfident, predicted 85% but outcome was NO",
        )
        assert "bias:overconfident" in tags

    def test_method_tag_from_lesson(self):
        from src.memory.knowledge_graph import infer_tags

        tags = infer_tags(
            "Will X happen?",
            lesson="Base rate for similar events is around 20%",
        )
        assert "method:base_rate" in tags

    def test_multiple_domains(self):
        from src.memory.knowledge_graph import infer_tags

        tags = infer_tags("Will the Fed raise interest rates, affecting Bitcoin?")
        assert "domain:finance" in tags
        assert "domain:crypto" in tags

    def test_no_tags_for_generic_question(self):
        from src.memory.knowledge_graph import infer_tags

        tags = infer_tags("Yes or no?")
        # No category or domain tags (too generic)
        domain_tags = [t for t in tags if t.startswith("domain:")]
        assert len(domain_tags) == 0


class TestKnowledgeGraphCosine:
    """Tests for the knowledge graph cosine similarity function."""

    def test_identical_vectors(self):
        from src.memory.knowledge_graph import _cosine_similarity

        vec = [1.0, 0.0, 0.5]
        assert abs(_cosine_similarity(vec, vec) - 1.0) < 1e-6

    def test_orthogonal_vectors(self):
        from src.memory.knowledge_graph import _cosine_similarity

        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert abs(_cosine_similarity(a, b)) < 1e-6

    def test_empty_vectors(self):
        from src.memory.knowledge_graph import _cosine_similarity

        assert _cosine_similarity([], []) == 0.0
        assert _cosine_similarity([1.0], []) == 0.0

    def test_different_lengths(self):
        from src.memory.knowledge_graph import _cosine_similarity

        assert _cosine_similarity([1.0, 2.0], [1.0]) == 0.0


class TestKnowledgeGraphAutoLink:
    """Tests for auto-linking episodes."""

    @pytest.mark.asyncio
    async def test_auto_link_no_embedding(self):
        from src.memory.knowledge_graph import KnowledgeGraph

        kg = KnowledgeGraph()
        result = await kg.auto_link_episode(episode_id=1, embedding=[])
        assert result == 0

    @pytest.mark.asyncio
    async def test_auto_link_with_mock_db(self):
        from src.memory.knowledge_graph import KnowledgeGraph

        kg = KnowledgeGraph()

        # Mock the database session and query
        mock_episode = MagicMock()
        mock_episode.id = 2
        mock_episode.embedding = json.dumps([0.9, 0.1, 0.0])
        mock_episode.category = "crypto"
        mock_episode.tags = json.dumps(["domain:crypto"])

        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [mock_episode]

        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.add = MagicMock()
        mock_session.commit = AsyncMock()

        mock_ctx = AsyncMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=mock_session)
        mock_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch("src.storage.database.async_session", return_value=mock_ctx):
            result = await kg.auto_link_episode(
                episode_id=1,
                embedding=[0.8, 0.2, 0.1],
                category="crypto",
                tags=["domain:crypto"],
            )

        # Similarity between [0.8, 0.2, 0.1] and [0.9, 0.1, 0.0] is high
        # so a link should be created (2 adds: fwd + bwd)
        assert result >= 1
        assert mock_session.add.call_count >= 2


class TestKnowledgeGraphMultiHop:
    """Tests for multi-hop traversal."""

    @pytest.mark.asyncio
    async def test_get_linked_episodes_empty(self):
        from src.memory.knowledge_graph import KnowledgeGraph

        kg = KnowledgeGraph()
        result = await kg.get_linked_episodes(episode_ids=[])
        assert result == []

    @pytest.mark.asyncio
    async def test_get_linked_with_mock(self):
        from src.memory.knowledge_graph import KnowledgeGraph

        kg = KnowledgeGraph()

        # Mock link
        mock_link = MagicMock()
        mock_link.target_episode_id = 5
        mock_link.strength = 0.85
        mock_link.link_type = "similar"

        mock_link_result = MagicMock()
        mock_link_result.scalars.return_value.all.return_value = [mock_link]

        # Mock episode
        mock_episode = MagicMock()
        mock_episode.id = 5
        mock_episode.question = "Will Bitcoin reach 100k?"
        mock_episode.predicted_prob = 0.65
        mock_episode.outcome = 1
        mock_episode.brier_score = 0.12
        mock_episode.lesson = "Crypto momentum was underestimated"
        mock_episode.category = "crypto"

        mock_ep_result = MagicMock()
        mock_ep_result.scalars.return_value.all.return_value = [mock_episode]

        call_count = 0

        async def mock_execute(stmt):
            nonlocal call_count
            call_count += 1
            if call_count <= 1:
                return mock_link_result
            return mock_ep_result

        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(side_effect=mock_execute)

        mock_ctx = AsyncMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=mock_session)
        mock_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch("src.storage.database.async_session", return_value=mock_ctx):
            results = await kg.get_linked_episodes(
                episode_ids=[1],
                max_hops=1,
                max_results=5,
            )

        assert len(results) == 1
        assert results[0]["question"] == "Will Bitcoin reach 100k?"
        assert results[0]["link_strength"] == 0.85
        assert results[0]["hop"] == 1


class TestEpisodicMemoryIntegration:
    """Tests for the updated episodic memory with knowledge graph integration."""

    def test_store_episode_signature(self):
        """Verify store_episode still accepts the original parameters."""
        import inspect
        from src.memory.episodic import EpisodicMemory

        sig = inspect.signature(EpisodicMemory.store_episode)
        params = list(sig.parameters.keys())
        assert "self" in params
        assert "prediction_id" in params
        assert "question" in params
        assert "category" in params

    def test_recall_similar_has_multi_hop(self):
        """Verify recall_similar accepts multi_hop parameter."""
        import inspect
        from src.memory.episodic import EpisodicMemory

        sig = inspect.signature(EpisodicMemory.recall_similar)
        assert "multi_hop" in sig.parameters
        assert sig.parameters["multi_hop"].default is True

    def test_orm_episode_has_new_fields(self):
        """Verify EpisodeRow has keywords and tags fields."""
        from src.storage.orm_models import EpisodeRow

        # Check that the new columns exist on the model
        assert hasattr(EpisodeRow, "keywords")
        assert hasattr(EpisodeRow, "tags")
        assert hasattr(EpisodeRow, "links_from")
        assert hasattr(EpisodeRow, "links_to")

    def test_orm_memory_link_exists(self):
        """Verify MemoryLinkRow model exists with expected fields."""
        from src.storage.orm_models import MemoryLinkRow

        assert hasattr(MemoryLinkRow, "source_episode_id")
        assert hasattr(MemoryLinkRow, "target_episode_id")
        assert hasattr(MemoryLinkRow, "link_type")
        assert hasattr(MemoryLinkRow, "strength")

    def test_consensus_episodic_context_format(self):
        """Verify the consensus module references knowledge graph features."""
        import inspect
        from src.agents.consensus import run_consensus_prediction

        source = inspect.getsource(run_consensus_prediction)
        # Should reference multi_hop in the episodic recall
        assert "multi_hop" in source
        # Should reference knowledge graph for cross-market insights
        assert "knowledge_graph" in source or "cross_market" in source


# ── Multi-Market Correlation Tests ───────────────────────────────────────


class TestPearsonCorrelation:
    """Tests for Pearson correlation computation."""

    def test_perfect_positive_correlation(self):
        from src.scoring.correlation import pearson_correlation

        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [2.0, 4.0, 6.0, 8.0, 10.0]
        r = pearson_correlation(xs, ys)
        assert r is not None
        assert abs(r - 1.0) < 0.001

    def test_perfect_negative_correlation(self):
        from src.scoring.correlation import pearson_correlation

        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [10.0, 8.0, 6.0, 4.0, 2.0]
        r = pearson_correlation(xs, ys)
        assert r is not None
        assert abs(r - (-1.0)) < 0.001

    def test_no_correlation(self):
        from src.scoring.correlation import pearson_correlation

        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [3.0, 1.0, 4.0, 2.0, 5.0]
        r = pearson_correlation(xs, ys)
        assert r is not None
        assert abs(r) < 0.5  # Not perfectly correlated

    def test_too_few_samples(self):
        from src.scoring.correlation import pearson_correlation

        r = pearson_correlation([1.0, 2.0], [3.0, 4.0])
        assert r is None

    def test_zero_variance(self):
        from src.scoring.correlation import pearson_correlation

        xs = [5.0, 5.0, 5.0, 5.0, 5.0]
        ys = [1.0, 2.0, 3.0, 4.0, 5.0]
        r = pearson_correlation(xs, ys)
        assert r is None

    def test_empty_lists(self):
        from src.scoring.correlation import pearson_correlation

        r = pearson_correlation([], [])
        assert r is None


class TestCorrelationContext:
    """Tests for correlation context formatting."""

    def test_format_empty(self):
        from src.scoring.correlation import format_correlation_context

        result = format_correlation_context([])
        assert result == ""

    def test_format_with_data(self):
        from src.scoring.correlation import format_correlation_context

        correlations = [
            {
                "market_id": "abc",
                "question": "Will Bitcoin reach 100k?",
                "correlation": 0.85,
                "current_price": 0.65,
                "category": "crypto",
            },
            {
                "market_id": "def",
                "question": "Will ETH reach 5k?",
                "correlation": -0.45,
                "current_price": 0.30,
                "category": "crypto",
            },
        ]
        result = format_correlation_context(correlations)
        assert "CORRELATED MARKETS" in result
        assert "positive" in result
        assert "negative" in result
        assert "strong" in result  # 0.85 is strong
        assert "moderate" in result  # 0.45 is moderate

    def test_correlation_orm_model_exists(self):
        from src.storage.orm_models import MarketCorrelationRow

        assert hasattr(MarketCorrelationRow, "market_a_id")
        assert hasattr(MarketCorrelationRow, "market_b_id")
        assert hasattr(MarketCorrelationRow, "correlation")
        assert hasattr(MarketCorrelationRow, "sample_size")


# ── Answer-Free Confidence Estimation Tests ──────────────────────────────


class TestDifficultyEstimation:
    """Tests for answer-free difficulty estimation."""

    def test_confidence_multipliers(self):
        from src.agents.workers.difficulty_estimator import CONFIDENCE_MULTIPLIERS

        assert CONFIDENCE_MULTIPLIERS["easy"] == 1.0
        assert CONFIDENCE_MULTIPLIERS["very_hard"] < CONFIDENCE_MULTIPLIERS["hard"]
        assert CONFIDENCE_MULTIPLIERS["hard"] < CONFIDENCE_MULTIPLIERS["moderate"]

    def test_apply_difficulty_easy(self):
        from src.agents.workers.difficulty_estimator import apply_difficulty_adjustment

        result = apply_difficulty_adjustment(0.8, {"confidence_multiplier": 1.0})
        assert result == 0.8  # No change for easy

    def test_apply_difficulty_hard(self):
        from src.agents.workers.difficulty_estimator import apply_difficulty_adjustment

        result = apply_difficulty_adjustment(0.8, {"confidence_multiplier": 0.75})
        # 0.8 is 0.3 above 0.5, so adjusted = 0.5 + 0.3 * 0.75 = 0.725
        assert abs(result - 0.725) < 0.001

    def test_apply_difficulty_very_hard(self):
        from src.agents.workers.difficulty_estimator import apply_difficulty_adjustment

        result = apply_difficulty_adjustment(0.9, {"confidence_multiplier": 0.6})
        # 0.9 is 0.4 above 0.5, so adjusted = 0.5 + 0.4 * 0.6 = 0.74
        assert abs(result - 0.74) < 0.001

    def test_apply_difficulty_below_50(self):
        from src.agents.workers.difficulty_estimator import apply_difficulty_adjustment

        result = apply_difficulty_adjustment(0.2, {"confidence_multiplier": 0.75})
        # 0.2 is 0.3 below 0.5, so adjusted = 0.5 + (-0.3) * 0.75 = 0.275
        assert abs(result - 0.275) < 0.001

    def test_apply_difficulty_at_50(self):
        from src.agents.workers.difficulty_estimator import apply_difficulty_adjustment

        result = apply_difficulty_adjustment(0.5, {"confidence_multiplier": 0.6})
        assert abs(result - 0.5) < 0.001  # No change at 50%

    def test_apply_difficulty_bounds(self):
        from src.agents.workers.difficulty_estimator import apply_difficulty_adjustment

        # Should not go below 0.01 or above 0.99
        result_low = apply_difficulty_adjustment(0.001, {"confidence_multiplier": 0.5})
        assert result_low >= 0.01
        result_high = apply_difficulty_adjustment(0.999, {"confidence_multiplier": 0.5})
        assert result_high <= 0.99

    @pytest.mark.asyncio
    async def test_estimate_difficulty_with_mock(self):
        from src.agents.workers.difficulty_estimator import estimate_difficulty

        mock_response = {
            "content": json.dumps({
                "information_availability": 8,
                "predictability": 6,
                "complexity": 4,
                "time_sensitivity": 3,
                "domain_expertise": 2,
                "overall_difficulty": "moderate",
                "confidence_recommendation": "normal",
                "brief_reasoning": "Well-covered topic with clear signals",
            }),
            "cost_usd": 0.001,
        }

        mock_llm = MagicMock()
        mock_llm.chat = AsyncMock(return_value=mock_response)

        with patch("src.agents.llm_client.llm", mock_llm):
            result = await estimate_difficulty("Will X happen?", category="politics")

        assert result is not None
        assert result["overall_difficulty"] == "moderate"
        assert result["confidence_multiplier"] == 0.9

    @pytest.mark.asyncio
    async def test_estimate_difficulty_failure(self):
        from src.agents.workers.difficulty_estimator import estimate_difficulty

        mock_llm = MagicMock()
        mock_llm.chat = AsyncMock(side_effect=Exception("API error"))

        with patch("src.agents.llm_client.llm", mock_llm):
            result = await estimate_difficulty("Will X happen?")

        assert result is None


class TestConsensusIntegrationTier3:
    """Tests for Tier 3 features integrated into consensus."""

    def test_consensus_has_difficulty_estimation(self):
        """Verify consensus runs difficulty estimation."""
        import inspect
        from src.agents.consensus import run_consensus_prediction

        source = inspect.getsource(run_consensus_prediction)
        assert "difficulty" in source.lower()
        assert "estimate_difficulty" in source

    def test_consensus_has_correlation_context(self):
        """Verify consensus includes correlation context."""
        import inspect
        from src.agents.consensus import run_consensus_prediction

        source = inspect.getsource(run_consensus_prediction)
        assert "correlation" in source.lower()
        assert "get_cached_correlations" in source


# ── Automated Benchmarking Tests ─────────────────────────────────────────


class TestBenchmarkMetrics:
    """Tests for benchmarking metric computations."""

    def test_log_loss_correct_confident(self):
        from src.scoring.benchmark import log_loss_single

        # Confident and correct -> low loss
        loss = log_loss_single(0.99, 1)
        assert loss < 0.02

    def test_log_loss_wrong_confident(self):
        from src.scoring.benchmark import log_loss_single

        # Confident and wrong -> high loss
        loss = log_loss_single(0.99, 0)
        assert loss > 4.0

    def test_log_loss_uncertain(self):
        from src.scoring.benchmark import log_loss_single

        # 50/50 -> moderate loss regardless of outcome
        loss = log_loss_single(0.5, 1)
        assert 0.5 < loss < 1.0

    def test_log_loss_clipping(self):
        from src.scoring.benchmark import log_loss_single

        # Should not blow up at extreme values
        loss_zero = log_loss_single(0.0, 1)
        assert math.isfinite(loss_zero)
        loss_one = log_loss_single(1.0, 0)
        assert math.isfinite(loss_one)

    def test_ece_perfect_calibration(self):
        from src.scoring.benchmark import expected_calibration_error

        # Perfectly calibrated: 80% predictions resolve at 80%
        predictions = [(0.8, 1)] * 8 + [(0.8, 0)] * 2
        ece = expected_calibration_error(predictions)
        assert ece < 0.01  # Should be very close to 0

    def test_ece_terrible_calibration(self):
        from src.scoring.benchmark import expected_calibration_error

        # Terribly calibrated: predict 90% but all resolve NO
        predictions = [(0.9, 0)] * 10
        ece = expected_calibration_error(predictions)
        assert ece > 0.5

    def test_ece_empty(self):
        from src.scoring.benchmark import expected_calibration_error

        ece = expected_calibration_error([])
        assert ece == 0.0

    def test_benchmark_orm_model_exists(self):
        from src.storage.orm_models import BenchmarkRunRow

        assert hasattr(BenchmarkRunRow, "avg_brier_score")
        assert hasattr(BenchmarkRunRow, "calibration_error")
        assert hasattr(BenchmarkRunRow, "edge_over_market")
        assert hasattr(BenchmarkRunRow, "category_breakdown")
        assert hasattr(BenchmarkRunRow, "report")
