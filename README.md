# Poly Agent

AI-powered Polymarket prediction agent. Monitors prediction markets, generates probability forecasts via Claude multi-agent consensus, and delivers analysis through a Telegram bot.

## Architecture

```
Polymarket APIs          Claude AI                    Telegram Bot
┌─────────────┐    ┌─────────────────────────┐    ┌──────────────────┐
│ Gamma (REST) │───▶│ Opus Orchestrator       │───▶│ 14 commands      │
│ CLOB (REST)  │    │ ┌─────────────────────┐│    │ Channel broadcast│
│ WebSocket    │    │ │3x Sonnet Forecasters││    │ Price alerts     │
└─────────────┘    │ │(agentic search)     ││    │ Daily digest     │
                   │ └─────────────────────┘│    └──────────────────┘
                   │ Meta-Evaluator (Haiku)  │
                   │ Devil's Advocate (Haiku)│         Storage
                   │ Difficulty Estimator    │    ┌──────────────────┐
                   └─────────────────────────┘    │ SQLite / Postgres│
                                                  │ ChromaDB (RAG)   │
    News (RSS + APIs)                             │ Knowledge Graph  │
    ┌─────────────┐     Hybrid Retrieval          │ Episodic Memory  │
    │ Tavily      │──▶ BM25 + ChromaDB + RRF ──▶ │ Benchmarks       │
    │ NewsAPI     │    cross-encoder reranking     └──────────────────┘
    │ RSS feeds   │
    └─────────────┘
```

### Multi-Agent Consensus Pipeline

Each prediction runs three independent Sonnet forecasters with **diversity enforcement** (MAST framework):

| Forecaster | Info Diet | Temperature | Focus |
|---|---|---|---|
| **base_rate** | No news, no market data | 0.5 | Reference classes, historical frequencies |
| **news_driven** | Full news + market data | 0.7 | Recent developments, breaking news |
| **market_signal** | Market data only, no news | 0.4 | Price action, volume, liquidity |

When all three agree within 5%, a **Devil's Advocate** (Haiku) challenges the consensus to prevent hallucination cascades.

### Prediction Pipeline

The full consensus pipeline runs in this order:

1. **Foreknowledge Detection** — Checks if the market's resolution date falls before model training cutoffs; discounts confidence for potentially contaminated predictions
2. **Context Gathering** — Calibration feedback, temporal reasoning, episodic memory (with knowledge graph), reflections, market correlations
3. **Agentic Search** — Each forecaster autonomously searches for evidence via tool-use (max 3 iterations per forecaster), with perspective-specific tools
4. **Difficulty Estimation** — Haiku pre-assesses question difficulty (runs in parallel with forecasters); pulls overconfident predictions toward 50% on hard questions
5. **Meta-Evaluation** — Haiku scores each forecaster's reasoning quality (evidence, logic, base rates, counter-arguments, independence) and produces quality-weighted consensus
6. **Devil's Advocate** — Challenges groupthink when spread < 5%
7. **Advanced Calibration** — Temperature scaling + extremity correction + per-category adjustment
8. **Difficulty Adjustment** — Reduces confidence on hard/very_hard questions
9. **Foreknowledge Discount** — Pulls toward 50% if training data contamination detected

### Intelligence Enhancements

#### Core Features
- **Calibration Feedback Loop** — Historical accuracy per probability bucket injected into forecaster prompts. Advanced post-hoc correction via temperature scaling, extremity correction, and per-category calibration.
- **Post-Resolution Reflection** — After scoring, Haiku generates a structured lesson ("What went wrong/right?") stored for retrieval on similar future markets.
- **Temporal Reasoning** — Time-to-resolution analysis classifies markets into regimes (IMMINENT → VERY_LONG) and injects time-aware context.
- **Per-Forecaster Tracking** — Each perspective is scored independently; consensus weights shift toward historically better-performing forecasters via inverse-Brier weighting.
- **Incremental Updates** — A single Sonnet "update check" decides MAINTAIN/ADJUST/RECALCULATE, reducing update costs by ~70%.
- **WebSocket Live Monitoring** — Real-time price feeds detect >5% moves within 5-minute windows, triggering instant alerts and optional re-predictions. Reconnection guard prevents duplicate connections.

#### Advanced Intelligence (Research-Backed)
- **Agentic Adaptive Search** (AIA Forecaster pattern) — Forecasters autonomously search for evidence via tool-use instead of relying on static pre-fetched RAG context. Each perspective searches for different evidence types.
- **Score-Based Consensus** (Free-MAD, ICLR 2026) — Meta-evaluator scores reasoning quality across 5 dimensions instead of simple weighted averaging. Explicitly penalizes forecasters that anchor to market prices without independent reasoning.
- **A-MEM Knowledge Graph** (NeurIPS 2025) — Zettelkasten-inspired episodic memory with auto-linking on store, multi-hop traversal, keyword extraction, semantic tags, and cross-market insights. Enables reasoning like "elections affect crypto markets."
- **Hybrid Retrieval** — BM25 sparse + ChromaDB dense retrieval with Reciprocal Rank Fusion and cross-encoder reranking (ms-marco-MiniLM-L-6-v2) for improved keyword recall.
- **Foreknowledge Bias Detection** — Detects when market resolution dates fall before model training cutoffs and discounts confidence to prevent false certainty from training data contamination.
- **Answer-Free Difficulty Estimation** — Pre-forecast difficulty assessment reduces overconfidence on challenging markets by adjusting predictions toward 50% based on question complexity.
- **Multi-Market Correlation Tracking** — Pearson correlation between related markets from historical price snapshots, injected as context for cross-market reasoning.
- **Automated Benchmarking** — ForecastBench-style performance tracking: Brier score, log loss, Expected Calibration Error (ECE), market baseline comparison, per-category breakdown.

#### Market Discovery
- **Topic Browsing** — `/topics` command provides hierarchical drill-down through Polymarket's category/tag system (~100 tags, ~63 categories), fetched from `/tags` and `/categories` API endpoints with 1-hour in-memory TTL cache.
- **Fuzzy Tag Matching** — `/market` command falls back to `difflib.get_close_matches` against cached tags when the hardcoded `TAG_MAP` doesn't match, enabling queries like `/market artificial intelligence` to find AI markets.
- **Dynamic Categories** — `/categories` now loads categories dynamically from the API instead of a hardcoded list of 6.
- **Event Browsing** — `/events [tag]` shows events grouped by topic with market counts, volumes, and drill-down to individual event detail views.

#### Production Hardening
- **Concurrency Safety** — `asyncio.Lock` guards on daily budget checks, cost tracking, calibration cache, and scheduler jobs to prevent race conditions under concurrent predictions.
- **Input Validation** — Telegram command inputs truncated to 500 chars; per-user rate limiting (30s cooldown) on `/predict`; forecaster probability output clamped to 0.01–0.99; difficulty scores clamped to 1–10.
- **Message Safety** — All Telegram messages truncated to 4096-char API limit with clean line-boundary breaks.
- **Error Handling** — Replaced bare `except Exception: pass` patterns with specific exception types and warning-level logging throughout the consensus pipeline. Scheduler jobs track consecutive failures and alert admins after 3.
- **Data Integrity** — Foreign key constraints with `CASCADE` on `AlertRow` and `WatchedMarketRow`; fixed `MemoryLinkRow` cascade configuration to prevent orphan explosion.
- **Retry & Backoff** — CLOB client retries transient HTTP failures (connect errors, timeouts) with exponential backoff (3 attempts).
- **Graceful Shutdown** — WebSocket monitor explicitly stopped during application shutdown to prevent connection leaks.
- **Calibration Safety** — Blend ratio capped at 0.8 until 200+ scored predictions to prevent premature over-trust in calibration data.

## Setup

### Requirements

- Python 3.11+ (3.12 recommended; 3.14 has ChromaDB compatibility issues)
- Anthropic API key
- Telegram bot token (from [@BotFather](https://t.me/BotFather))

### Quick Start

```bash
# Clone and install
git clone <repo-url> && cd poly_agent
pip install -e ".[dev]"

# Configure
cp .env.example .env
# Edit .env with your API keys

# Run
python -m src.main
```

### Docker

```bash
cp .env.example .env
# Edit .env with your API keys
docker-compose up -d
```

## Telegram Commands

| Command | Description |
|---|---|
| `/start` | Welcome message, register as subscriber |
| `/predict <query>` | Run 3-way consensus prediction on a market |
| `/market <query>` | Quick market data lookup (no AI analysis) |
| `/research <topic>` | Full Opus orchestrator research pipeline |
| `/deepdive <query>` | Extended multi-agent market analysis |
| `/trending` | Top markets by 24h volume |
| `/topics` | Browse markets by topic (hierarchical categories + tags) |
| `/events [tag]` | View events for a topic tag |
| `/categories` | Browse markets by category (dynamic from API) |
| `/watchlist` | View your watched markets |
| `/alerts` | Configure price movement alerts |
| `/myalerts` | List your active alerts |
| `/accuracy` | Prediction accuracy report with calibration chart |
| `/health` | Bot status, API health, cost tracking |
| `/settings` | User preferences menu |
| `/help` | Command reference |

## Configuration

All settings are loaded from environment variables (see `.env.example`). Key options:

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | **Required.** Anthropic API key |
| `TELEGRAM_BOT_TOKEN` | — | **Required.** Telegram bot token |
| `TELEGRAM_CHANNEL_ID` | `@polymarket_ai_channel` | Channel for broadcasts |
| `DATABASE_URL` | `sqlite+aiosqlite:///./data/poly_agent.db` | SQLite (dev) or PostgreSQL (prod) |
| `DAILY_COST_LIMIT_USD` | `10.00` | Daily API spend cap |
| `WS_ENABLED` | `false` | Enable WebSocket live monitoring |
| `WS_PRICE_CHANGE_THRESHOLD` | `0.05` | Min price change (5%) to trigger alert |
| `WS_RAPID_REPREDICTION` | `false` | Re-predict on large price moves |
| `DIGEST_PREDICTION_COUNT` | `10` | Markets to predict for daily digest |
| `DIGEST_EDGE_THRESHOLD` | `0.10` | Min \|edge\| (10%) for alpha signals |
| `DIGEST_TIME_HOUR` | `8` | Digest post hour (UTC) |
| `DIGEST_TIME_MINUTE` | `0` | Digest post minute (UTC) |
| `DIGEST_PREDICTION_LEAD_MINUTES` | `60` | Start predictions N min before digest |
| `PREDICTION_JOB_ENABLED` | `false` | Independent repeating prediction job |
| `RESOLVE_INTERVAL` | `3600` | Seconds between resolution checks |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

## Project Structure

```
poly_agent/
├── config/
│   └── settings.py              # Pydantic-settings from .env
├── src/
│   ├── main.py                  # Entry point
│   ├── agents/
│   │   ├── consensus.py         # Full consensus pipeline (9 stages)
│   │   ├── orchestrator.py      # Opus research orchestrator
│   │   ├── temporal.py          # Time-to-resolution + foreknowledge detection
│   │   ├── updater.py           # Incremental prediction updates
│   │   ├── llm_client.py        # Anthropic SDK wrapper + cost tracking
│   │   ├── prompts/
│   │   │   └── system_prompts.py
│   │   └── workers/
│   │       ├── forecaster.py    # Sonnet forecaster with agentic search
│   │       ├── meta_evaluator.py # Reasoning quality scorer (Free-MAD)
│   │       ├── difficulty_estimator.py # Answer-free difficulty assessment
│   │       ├── market_scanner.py
│   │       ├── news_researcher.py
│   │       └── price_analyst.py
│   ├── memory/
│   │   ├── episodic.py          # Episodic memory with knowledge graph
│   │   └── knowledge_graph.py   # A-MEM: auto-link, multi-hop, cross-market
│   ├── polymarket/
│   │   ├── gamma_client.py      # REST API for market data
│   │   ├── tag_cache.py         # In-memory tag/category cache with fuzzy matching
│   │   ├── clob_client.py       # REST API for order books
│   │   ├── websocket_client.py  # Real-time price/trade streaming
│   │   ├── live_monitor.py      # WebSocket integration + alert detection
│   │   └── models.py            # Pydantic data models
│   ├── rag/
│   │   ├── ingestion.py         # News pipeline (RSS + APIs → chunks)
│   │   ├── retriever.py         # Hybrid retrieval (BM25 + dense + RRF)
│   │   ├── embeddings.py        # Sentence-transformer embeddings
│   │   └── vector_store.py      # ChromaDB wrapper
│   ├── scheduler/
│   │   └── jobs.py              # APScheduler job definitions
│   ├── scoring/
│   │   ├── benchmark.py         # Automated benchmarking + performance reports
│   │   ├── brier.py             # Brier score computation
│   │   ├── calibration.py       # Temperature scaling + extremity correction
│   │   ├── correlation.py       # Multi-market correlation tracking
│   │   ├── reflection.py        # Post-resolution lesson generation (Haiku)
│   │   └── tracker.py           # Resolution detection + scoring pipeline
│   ├── storage/
│   │   ├── database.py          # Async SQLAlchemy engine/session
│   │   ├── orm_models.py        # 16 DB tables
│   │   └── repositories.py      # Repository pattern for DB access
│   └── telegram_bot/
│       ├── bot.py               # PTB application setup
│       ├── channel.py           # Channel broadcasting
│       ├── formatters.py        # Message formatting
│       ├── keyboards.py         # Inline keyboard layouts
│       └── handlers/            # One module per command group
└── tests/
    ├── test_enhancements.py     # 31 tests for core intelligence features
    ├── test_improvements.py     # 93 tests for advanced improvements
    ├── test_audit_fixes.py      # 27 tests for production hardening
    ├── test_topics.py           # 38 tests for market discovery (tags, fuzzy, events)
    └── test_predict_digest.py   # 29 tests for predict-then-digest pipeline
```

## Database Tables

| Table | Purpose |
|---|---|
| `markets` | Synced Polymarket market data |
| `price_snapshots` | Historical price/volume snapshots |
| `predictions` | Consensus prediction outputs |
| `prediction_scores` | Brier scores for resolved predictions |
| `prediction_reflections` | Post-resolution lessons (what went wrong/right) |
| `forecaster_scores` | Per-perspective accuracy tracking |
| `episodes` | Episodic memory with embeddings, keywords, and semantic tags |
| `memory_links` | Knowledge graph links between episodes (A-MEM) |
| `market_correlations` | Pearson correlation between related markets |
| `benchmark_runs` | Performance benchmark snapshots over time |
| `subscribers` | Telegram user preferences |
| `alerts` | Price movement alert configurations |
| `watched_markets` | User watchlists |
| `news_articles` | Ingested news article metadata |
| `cost_tracking` | Daily API cost tracking per model |

## Scheduled Jobs

| Job | Interval | Description |
|---|---|---|
| Market sync | 5 min | Fetch all active markets from Gamma API |
| Price snapshots | 1 min | Snapshot prices for top 50 markets |
| Alert check | 30 sec | Evaluate active alerts against current prices |
| News ingestion | 30 min | Ingest news from RSS feeds and APIs |
| **Digest prediction prep** | **7:00 AM UTC** | **Generate fresh predictions for daily digest** |
| **Daily digest** | **8:00 AM UTC** | **Alpha signals + predictions + real top movers + Brier** |
| Predictions (optional) | 6 hours | Independent repeating predictions (off by default) |
| Resolution check | 1 hour | Score predictions on resolved markets |
| Health check | 5 min | Log system status and daily cost |
| Weekly report | Monday 8:00 AM UTC | AI-generated weekly analysis |
| Vector DB prune | 3:00 AM UTC | Remove articles older than 7 days |

### Predict-then-Digest Pipeline

The daily digest uses a two-job architecture to deliver fresh, high-value content:

```
7:00 AM UTC                          8:00 AM UTC
    |                                     |
    v                                     v
job_prepare_digest_predictions       job_daily_digest
    |                                     |
    +- get_trending(limit=10)             +- get fresh predictions (last 4h)
    +- for each market:                   +- get_high_edge_predictions (alpha signals)
    |   +- run_consensus_prediction()     +- get_top_movers (real 24h price changes)
    +- store in PredictionRow             +- get_avg_brier (real Brier score)
                                          +- format_daily_digest_v2() -> 2 messages
                                          +- post to channel
```

**Message 1 — Alpha Signals**: Markets where the AI model significantly disagrees with market price (edge >= 10%). Shows direction (UNDERPRICED/OVERPRICED), edge magnitude, confidence, and top 3 key factors.

**Message 2 — Predictions + Stats**: All predictions with edge and market price, top 24h price movers from actual price snapshots, and real average Brier score (30-day).

## Testing

```bash
pip install -e ".[dev]"
pytest -v
```

366 tests covering: predict-then-digest pipeline (alpha signals, repo queries, formatter, scheduling), agentic search, advanced calibration, meta-evaluation, foreknowledge detection, hybrid retrieval, knowledge graph, market correlation, difficulty estimation, benchmarking, market discovery (tag cache, fuzzy matching, topic browsing, event formatting), all core intelligence features, and production hardening (concurrency locks, input validation, message truncation, data integrity). 9 tests skip on Python 3.14 due to ChromaDB/pydantic v1 incompatibility.

## Cost Estimates

| Operation | Cost | Frequency |
|---|---|---|
| Consensus prediction (3x Sonnet + agentic search) | ~$0.08–0.15 | Per market, every 6h |
| Meta-evaluator (Haiku) | ~$0.003 | Per consensus run |
| Difficulty estimator (Haiku) | ~$0.001 | Per consensus run |
| Devil's Advocate (Haiku) | ~$0.002 | When spread < 5% |
| Post-resolution reflection (Haiku) | ~$0.001 | Per resolved prediction |
| Incremental update check (Sonnet) | ~$0.01 | Per update trigger |
| Opus research pipeline | ~$0.20–0.50 | On-demand via `/research` |

Agentic search adds ~$0.01-0.05 per forecaster (max 3 tool calls each). Daily budget is configurable via `DAILY_COST_LIMIT_USD` (default: $10).

## Research Foundations

The intelligence enhancements are grounded in recent AI agent research:

- **AIA Forecaster** (Bridgewater, arxiv 2511.07678) — Multi-agent LLM matching superforecasters on ForecastBench; inspired agentic adaptive search
- **Free-MAD** (ICLR 2026, arxiv 2509.11035) — Consensus-free multi-agent debate with anti-conformity; inspired meta-evaluator
- **A-MEM** (NeurIPS 2025, arxiv 2502.12110) — Zettelkasten-inspired agentic memory; inspired knowledge graph linking
- **Self-MoA** (arxiv 2502.00674) — Same model multiple times > mixing models; validates 3x Sonnet approach
- **LLM Overconfidence** (arxiv 2505.02151) — All frontier models overconfident by 20-60%; motivated extremity correction
- **CoALA framework** (TMLR 2024) — Episodic + semantic + procedural memory architecture
- **MAST** (2025) — Multi-agent failure taxonomy; diversity enforcement prevents hallucination cascade
- **ForecastBench** (forecastbench.org) — LLM-superforecaster parity projected Nov 2026; inspired benchmarking module
- **Voyager** (TMLR 2024) — Skill library accumulation; inspired the reflection system
- **ACM TOCHI Calibration Study** — Structured calibration feedback improves accuracy 23–43%
