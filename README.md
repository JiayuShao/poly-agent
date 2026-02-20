# Poly Agent

AI-powered Polymarket prediction agent. Monitors prediction markets, generates probability forecasts via Claude multi-agent consensus, and delivers analysis through a Telegram bot.

## Architecture

```
Polymarket APIs          Claude AI               Telegram Bot
┌─────────────┐    ┌──────────────────┐    ┌──────────────────┐
│ Gamma (REST) │───▶│ Opus Orchestrator│───▶│ 14 commands      │
│ CLOB (REST)  │    │ ┌──────────────┐│    │ Channel broadcast│
│ WebSocket    │    │ │3x Sonnet     ││    │ Price alerts     │
└─────────────┘    │ │Forecasters   ││    │ Daily digest     │
                   │ │(consensus)   ││    └──────────────────┘
                   │ └──────────────┘│
                   │ Devil's Advocate│           Storage
                   │ (Haiku)        │    ┌──────────────────┐
                   └────────────────┘    │ SQLite / Postgres│
                                         │ ChromaDB (RAG)   │
    News (RSS + APIs)                    │ Episodic Memory  │
    ┌─────────────┐                      └──────────────────┘
    │ Tavily      │──▶ RAG ingestion ──▶ sentence-transformers
    │ NewsAPI     │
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

### Intelligence Enhancements

The prediction pipeline includes several research-backed enhancements:

- **Calibration Feedback Loop** — Historical accuracy per probability bucket is injected into forecaster prompts. A Platt-style post-hoc adjustment corrects systematic over/under-confidence.
- **Post-Resolution Reflection** — After scoring, Haiku generates a structured lesson ("What went wrong/right?") stored for retrieval on similar future markets.
- **Episodic Memory** (CoALA framework) — Past prediction episodes with sentence-transformer embeddings enable semantic recall of similar experiences.
- **Temporal Reasoning** — Time-to-resolution analysis classifies markets into regimes (IMMINENT → VERY_LONG) and injects time-aware context.
- **Per-Forecaster Tracking** — Each perspective is scored independently; consensus weights shift toward historically better-performing forecasters via inverse-Brier weighting.
- **Incremental Updates** — A single Sonnet "update check" decides MAINTAIN/ADJUST/RECALCULATE, reducing update costs by ~70%.
- **WebSocket Live Monitoring** — Real-time price feeds detect >5% moves within 5-minute windows, triggering instant alerts and optional re-predictions.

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
| `/categories` | Browse markets by category |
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
| `LOG_LEVEL` | `INFO` | Logging verbosity |

## Project Structure

```
poly_agent/
├── config/
│   └── settings.py              # Pydantic-settings from .env
├── src/
│   ├── main.py                  # Entry point
│   ├── agents/
│   │   ├── consensus.py         # 3-way forecaster consensus + Devil's Advocate
│   │   ├── orchestrator.py      # Opus research orchestrator
│   │   ├── temporal.py          # Time-to-resolution analysis
│   │   ├── updater.py           # Incremental prediction updates
│   │   ├── llm_client.py        # Anthropic SDK wrapper + cost tracking
│   │   ├── prompts/
│   │   │   └── system_prompts.py
│   │   └── workers/
│   │       ├── forecaster.py    # Sonnet forecaster (base_rate/news/market)
│   │       ├── market_scanner.py
│   │       ├── news_researcher.py
│   │       └── price_analyst.py
│   ├── memory/
│   │   └── episodic.py          # Episodic memory with semantic search
│   ├── polymarket/
│   │   ├── gamma_client.py      # REST API for market data
│   │   ├── clob_client.py       # REST API for order books
│   │   ├── websocket_client.py  # Real-time price/trade streaming
│   │   ├── live_monitor.py      # WebSocket integration + alert detection
│   │   └── models.py            # Pydantic data models
│   ├── rag/
│   │   ├── ingestion.py         # News pipeline (RSS + APIs → chunks)
│   │   ├── retriever.py         # Context retrieval for forecasters
│   │   ├── embeddings.py        # Sentence-transformer embeddings
│   │   └── vector_store.py      # ChromaDB wrapper
│   ├── scheduler/
│   │   └── jobs.py              # APScheduler job definitions
│   ├── scoring/
│   │   ├── brier.py             # Brier score computation
│   │   ├── calibration.py       # Calibration buckets, charts, feedback loop
│   │   ├── reflection.py        # Post-resolution lesson generation (Haiku)
│   │   └── tracker.py           # Resolution detection + scoring pipeline
│   ├── storage/
│   │   ├── database.py          # Async SQLAlchemy engine/session
│   │   ├── orm_models.py        # All DB tables
│   │   └── repositories.py      # Repository pattern for DB access
│   └── telegram_bot/
│       ├── bot.py               # PTB application setup
│       ├── channel.py           # Channel broadcasting
│       ├── formatters.py        # Message formatting
│       ├── keyboards.py         # Inline keyboard layouts
│       └── handlers/            # One module per command group
└── tests/
    └── test_enhancements.py     # 31 tests for intelligence features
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
| `episodes` | Episodic memory with embeddings for semantic recall |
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
| Predictions | 6 hours | Generate consensus predictions for top markets |
| Resolution check | 1 hour | Score predictions on resolved markets |
| Health check | 5 min | Log system status and daily cost |
| Daily digest | 8:00 AM UTC | Post market summary to channel |
| Weekly report | Monday 8:00 AM UTC | AI-generated weekly analysis |
| Vector DB prune | 3:00 AM UTC | Remove articles older than 7 days |

## Testing

```bash
pip install -e ".[dev]"
pytest -v
```

## Cost Estimates

| Operation | Cost | Frequency |
|---|---|---|
| Consensus prediction (3x Sonnet) | ~$0.05–0.10 | Per market, every 6h |
| Devil's Advocate (Haiku) | ~$0.002 | When spread < 5% |
| Post-resolution reflection (Haiku) | ~$0.001 | Per resolved prediction |
| Incremental update check (Sonnet) | ~$0.01 | Per update trigger |
| Opus research pipeline | ~$0.20–0.50 | On-demand via `/research` |

Daily budget is configurable via `DAILY_COST_LIMIT_USD` (default: $10).

## Research Foundations

The intelligence enhancements are grounded in recent AI agent research:

- **CoALA framework** (TMLR 2024) — Episodic + semantic + procedural memory architecture
- **MAST** (2025) — Multi-agent failure taxonomy; diversity enforcement prevents hallucination cascade
- **ICLR 2024 Self-Correction Study** — LLMs can't self-correct without external signals; market price serves as the correction signal
- **ForecastBench** (ICLR 2025) — GPT-4.5 SOTA Brier = 0.101; superforecasters = 0.081
- **AIA Forecaster** (Nov 2025) — First LLM agent to reach superforecaster parity using ensemble + market consensus
- **Voyager** (TMLR 2024) — Skill library accumulation (3.3x–15.3x improvement); inspired the reflection system
- **ACM TOCHI Calibration Study** — Structured calibration feedback improves accuracy 23–43%
