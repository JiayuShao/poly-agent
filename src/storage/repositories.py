"""Repository pattern for database operations."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import structlog
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.polymarket.models import Market
from src.storage.orm_models import (
    AlertRow,
    CostTrackingRow,
    EpisodeRow,
    ForecasterScoreRow,
    MarketRow,
    PredictionReflectionRow,
    PredictionRow,
    PredictionScoreRow,
    PriceSnapshotRow,
    SubscriberRow,
    WatchedMarketRow,
)

logger = structlog.get_logger()


class MarketRepo:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def upsert(self, market: Market) -> MarketRow:
        """Insert or update a market."""
        existing = await self.session.get(MarketRow, market.condition_id)
        if existing:
            existing.question = market.question
            existing.description = market.description
            existing.category = market.category
            existing.slug = market.slug
            existing.end_date = market.end_date
            existing.active = market.active
            existing.closed = market.closed
            existing.resolved = market.resolved
            existing.volume = market.volume
            existing.volume_24h = market.volume_24h
            existing.liquidity = market.liquidity
            existing.yes_price = market.yes_price
            existing.no_price = market.no_price
            existing.image = market.image
            existing.tags = json.dumps(market.tags)
            existing.tokens_json = json.dumps([t.model_dump() for t in market.tokens])
            return existing
        row = MarketRow(
            condition_id=market.condition_id,
            question=market.question,
            description=market.description,
            category=market.category,
            slug=market.slug,
            end_date=market.end_date,
            active=market.active,
            closed=market.closed,
            resolved=market.resolved,
            volume=market.volume,
            volume_24h=market.volume_24h,
            liquidity=market.liquidity,
            yes_price=market.yes_price,
            no_price=market.no_price,
            image=market.image,
            tags=json.dumps(market.tags),
            tokens_json=json.dumps([t.model_dump() for t in market.tokens]),
        )
        self.session.add(row)
        return row

    async def get(self, condition_id: str) -> MarketRow | None:
        return await self.session.get(MarketRow, condition_id)

    async def search(self, query: str, limit: int = 20) -> list[MarketRow]:
        stmt = (
            select(MarketRow)
            .where(
                MarketRow.question.ilike(f"%{query}%"),
                MarketRow.active.is_(True),
                MarketRow.resolved.is_(False),
                MarketRow.volume_24h > 0,
            )
            .order_by(MarketRow.volume_24h.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_trending(self, limit: int = 10) -> list[MarketRow]:
        now = datetime.utcnow()
        stmt = (
            select(MarketRow)
            .where(
                MarketRow.active.is_(True),
                MarketRow.resolved.is_(False),
                MarketRow.yes_price > 0.03,
                MarketRow.yes_price < 0.97,
                # Exclude markets whose end_date has passed
                (MarketRow.end_date.is_(None)) | (MarketRow.end_date > now),
            )
            .order_by(MarketRow.volume_24h.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_category(self, category: str, limit: int = 20) -> list[MarketRow]:
        """Search markets by category keywords in question text and tags."""
        # Map category slugs to search keywords
        category_keywords = {
            "politics": ["president", "election", "congress", "senate", "trump", "biden", "democrat", "republican", "vote", "governor", "political", "legislation", "supreme court"],
            "crypto": ["bitcoin", "btc", "ethereum", "crypto", "solana", "blockchain", "defi", "altcoin", "memecoin", "dogecoin", "xrp", "cardano"],
            "sports": ["nba", "nfl", "mlb", "soccer", "football", "basketball", "baseball", "championship", "super bowl", "world cup", "tennis", "ufc", "boxing"],
            "science": ["climate change", "space ", "nasa", " ai model", "artificial intelligence", "vaccine", "scientific", "technology", "quantum", "openai", "deepseek", "anthropic"],
            "finance": ["stock", "s&p", "nasdaq", "fed", "interest rate", "gdp", "inflation", "recession", "treasury", "dow jones", "market cap", "ipo"],
            "entertainment": ["oscar", "grammy", "movie", "film", "album", "tv show", "netflix", "streaming", "celebrity", "emmy", "box office"],
        }

        keywords = category_keywords.get(category.lower(), [category])
        from sqlalchemy import or_
        conditions = [MarketRow.question.ilike(f"%{kw}%") for kw in keywords]
        conditions.append(MarketRow.tags.ilike(f"%{category}%"))

        stmt = (
            select(MarketRow)
            .where(or_(*conditions))
            .where(MarketRow.active.is_(True))
            .order_by(MarketRow.volume_24h.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_top_movers(self, limit: int = 5, hours: int = 24) -> list[tuple[MarketRow, float]]:
        """Markets with largest absolute 24h price changes, using price snapshots."""
        from sqlalchemy import and_

        cutoff = datetime.utcnow() - timedelta(hours=hours)

        # Subquery: earliest snapshot per market in window
        old_sub = (
            select(
                PriceSnapshotRow.market_id,
                func.min(PriceSnapshotRow.timestamp).label("min_ts"),
            )
            .where(PriceSnapshotRow.timestamp >= cutoff)
            .group_by(PriceSnapshotRow.market_id)
            .subquery()
        )
        old_price_sub = (
            select(
                PriceSnapshotRow.market_id,
                PriceSnapshotRow.yes_price.label("old_price"),
            )
            .join(old_sub, and_(
                PriceSnapshotRow.market_id == old_sub.c.market_id,
                PriceSnapshotRow.timestamp == old_sub.c.min_ts,
            ))
            .subquery()
        )
        stmt = (
            select(
                MarketRow,
                (MarketRow.yes_price - old_price_sub.c.old_price).label("change"),
            )
            .join(old_price_sub, MarketRow.condition_id == old_price_sub.c.market_id)
            .where(MarketRow.active.is_(True), MarketRow.resolved.is_(False))
            .order_by(func.abs(MarketRow.yes_price - old_price_sub.c.old_price).desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return [(row[0], row[1]) for row in result.all()]

    async def get_resolved_unscored(self) -> list[MarketRow]:
        """Get markets that resolved but have unscored predictions."""
        stmt = (
            select(MarketRow)
            .where(MarketRow.resolved.is_(True))
            .join(PredictionRow)
            .where(PredictionRow.resolved.is_(False))
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count_active(self) -> int:
        stmt = select(func.count()).select_from(MarketRow).where(MarketRow.active.is_(True))
        result = await self.session.execute(stmt)
        return result.scalar() or 0


class PredictionRepo:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, **kwargs) -> PredictionRow:
        row = PredictionRow(**kwargs)
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_for_market(
        self, market_id: str, limit: int = 5
    ) -> list[PredictionRow]:
        stmt = (
            select(PredictionRow)
            .where(PredictionRow.market_id == market_id)
            .order_by(PredictionRow.timestamp.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_unresolved(self) -> list[PredictionRow]:
        stmt = select(PredictionRow).where(PredictionRow.resolved.is_(False))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def mark_resolved(self, prediction_id: int, score: float, outcome: int) -> None:
        await self.session.execute(
            update(PredictionRow)
            .where(PredictionRow.id == prediction_id)
            .values(resolved=True)
        )
        score_row = PredictionScoreRow(
            prediction_id=prediction_id,
            brier_score=score,
            outcome=outcome,
        )
        self.session.add(score_row)

    async def get_scores(
        self, days: int | None = None
    ) -> list[PredictionScoreRow]:
        stmt = select(PredictionScoreRow)
        if days:
            cutoff = datetime.utcnow() - timedelta(days=days)
            stmt = stmt.where(PredictionScoreRow.resolved_at >= cutoff)
        stmt = stmt.order_by(PredictionScoreRow.resolved_at.desc())
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_high_edge_predictions(
        self,
        min_edge: float = 0.10,
        min_confidence: str = "MEDIUM",
        hours: int = 4,
        limit: int = 5,
    ) -> list[PredictionRow]:
        """Find recent predictions where AI strongly disagrees with market."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        confidence_levels = ["HIGH", "MEDIUM"] if min_confidence == "MEDIUM" else ["HIGH"]
        stmt = (
            select(PredictionRow)
            .where(
                PredictionRow.timestamp >= cutoff,
                func.abs(PredictionRow.edge) >= min_edge,
                PredictionRow.confidence.in_(confidence_levels),
            )
            .order_by(func.abs(PredictionRow.edge).desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_avg_brier(self, days: int | None = None) -> float | None:
        """Real average Brier score from scored predictions."""
        stmt = select(func.avg(PredictionScoreRow.brier_score))
        if days:
            cutoff = datetime.utcnow() - timedelta(days=days)
            stmt = stmt.where(PredictionScoreRow.resolved_at >= cutoff)
        result = await self.session.execute(stmt)
        return result.scalar()

    async def get_scored_predictions(
        self, days: int | None = None, category: str | None = None
    ) -> list[tuple[float, int]]:
        """Return (predicted_prob, outcome) tuples for calibration analysis."""
        stmt = (
            select(PredictionRow.predicted_prob, PredictionScoreRow.outcome)
            .join(PredictionScoreRow, PredictionRow.id == PredictionScoreRow.prediction_id)
        )
        if days:
            cutoff = datetime.utcnow() - timedelta(days=days)
            stmt = stmt.where(PredictionScoreRow.resolved_at >= cutoff)
        if category:
            stmt = stmt.join(MarketRow, PredictionRow.market_id == MarketRow.condition_id)
            stmt = stmt.where(MarketRow.category == category)
        result = await self.session.execute(stmt)
        return [(row[0], row[1]) for row in result.all()]

    async def get_scored_with_predictions(
        self, days: int | None = None
    ) -> list[tuple[PredictionRow, PredictionScoreRow]]:
        """Return (prediction, score) pairs for calibration feedback."""
        stmt = (
            select(PredictionRow, PredictionScoreRow)
            .join(PredictionScoreRow, PredictionRow.id == PredictionScoreRow.prediction_id)
        )
        if days:
            cutoff = datetime.utcnow() - timedelta(days=days)
            stmt = stmt.where(PredictionScoreRow.resolved_at >= cutoff)
        stmt = stmt.order_by(PredictionScoreRow.resolved_at.desc())
        result = await self.session.execute(stmt)
        return [(row[0], row[1]) for row in result.all()]


class AlertRepo:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, **kwargs) -> AlertRow:
        row = AlertRow(**kwargs)
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_active(self) -> list[AlertRow]:
        stmt = select(AlertRow).where(AlertRow.active.is_(True))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_for_user(self, chat_id: int) -> list[AlertRow]:
        stmt = (
            select(AlertRow)
            .where(AlertRow.chat_id == chat_id)
            .where(AlertRow.active.is_(True))
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def deactivate(self, alert_id: int) -> None:
        await self.session.execute(
            update(AlertRow).where(AlertRow.id == alert_id).values(active=False)
        )

    async def update_triggered(self, alert_id: int, price: float) -> None:
        await self.session.execute(
            update(AlertRow)
            .where(AlertRow.id == alert_id)
            .values(last_triggered=func.now(), last_price=price)
        )


class SubscriberRepo:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_or_create(self, chat_id: int, username: str = "") -> SubscriberRow:
        existing = await self.session.get(SubscriberRow, chat_id)
        if existing:
            return existing
        row = SubscriberRow(chat_id=chat_id, username=username)
        self.session.add(row)
        await self.session.flush()
        return row

    async def update_preferences(
        self, chat_id: int, categories: list[str] | None = None, **kwargs
    ) -> None:
        values = {**kwargs}
        if categories is not None:
            values["categories"] = json.dumps(categories)
        if values:
            await self.session.execute(
                update(SubscriberRow).where(SubscriberRow.chat_id == chat_id).values(**values)
            )

    async def get_all_active(self) -> list[SubscriberRow]:
        stmt = select(SubscriberRow).where(SubscriberRow.active.is_(True))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_digest_subscribers(self) -> list[SubscriberRow]:
        stmt = (
            select(SubscriberRow)
            .where(SubscriberRow.active.is_(True))
            .where(SubscriberRow.digest_enabled.is_(True))
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())


class WatchlistRepo:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(self, chat_id: int, market_id: str) -> WatchedMarketRow:
        row = WatchedMarketRow(chat_id=chat_id, market_id=market_id)
        self.session.add(row)
        await self.session.flush()
        return row

    async def remove(self, chat_id: int, market_id: str) -> None:
        stmt = (
            select(WatchedMarketRow)
            .where(WatchedMarketRow.chat_id == chat_id)
            .where(WatchedMarketRow.market_id == market_id)
        )
        result = await self.session.execute(stmt)
        row = result.scalar_one_or_none()
        if row:
            await self.session.delete(row)

    async def get_for_user(self, chat_id: int) -> list[WatchedMarketRow]:
        stmt = (
            select(WatchedMarketRow)
            .where(WatchedMarketRow.chat_id == chat_id)
            .order_by(WatchedMarketRow.added_at.desc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())


class ReflectionRepo:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, **kwargs) -> PredictionReflectionRow:
        row = PredictionReflectionRow(**kwargs)
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_similar(
        self, question: str, limit: int = 3
    ) -> list[PredictionReflectionRow]:
        """Find reflections from similar markets using keyword matching."""
        # Extract key words from the question for matching
        words = [w.lower() for w in question.split() if len(w) > 3]
        if not words:
            return []

        from sqlalchemy import or_
        conditions = [
            PredictionReflectionRow.market_question.ilike(f"%{w}%")
            for w in words[:5]
        ]
        stmt = (
            select(PredictionReflectionRow)
            .where(or_(*conditions))
            .order_by(PredictionReflectionRow.created_at.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_for_prediction(
        self, prediction_id: int
    ) -> PredictionReflectionRow | None:
        stmt = select(PredictionReflectionRow).where(
            PredictionReflectionRow.prediction_id == prediction_id
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()


class ForecasterScoreRepo:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, **kwargs) -> ForecasterScoreRow:
        row = ForecasterScoreRow(**kwargs)
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_optimal_weights(
        self, category: str = ""
    ) -> dict[str, float]:
        """Compute optimal weights per forecaster based on historical accuracy.

        Returns dict mapping perspective → weight (summing to 1.0).
        Falls back to equal weights if insufficient data.
        """
        stmt = select(
            ForecasterScoreRow.perspective,
            func.avg(ForecasterScoreRow.brier_score).label("avg_brier"),
            func.count().label("cnt"),
        ).group_by(ForecasterScoreRow.perspective)

        if category:
            stmt = stmt.where(ForecasterScoreRow.category == category)

        result = await self.session.execute(stmt)
        rows = result.all()

        # Need at least 10 scores per forecaster for meaningful weights
        perspectives = {}
        for row in rows:
            if row.cnt >= 10:
                perspectives[row.perspective] = row.avg_brier

        if len(perspectives) < 2:
            # Not enough data — equal weights
            return {
                "base_rate": 1 / 3,
                "news_driven": 1 / 3,
                "market_signal": 1 / 3,
            }

        # Inverse Brier weighting: lower Brier = higher weight
        # Add small epsilon to avoid division by zero
        inv_scores = {p: 1.0 / (b + 0.001) for p, b in perspectives.items()}
        total = sum(inv_scores.values())
        weights = {p: v / total for p, v in inv_scores.items()}

        # Fill in any missing perspectives with minimum weight
        for p in ["base_rate", "news_driven", "market_signal"]:
            if p not in weights:
                weights[p] = 0.1

        # Renormalize
        total = sum(weights.values())
        return {p: v / total for p, v in weights.items()}


class CostTrackingRepo:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
    ) -> None:
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        stmt = (
            select(CostTrackingRow)
            .where(CostTrackingRow.date == date_str)
            .where(CostTrackingRow.model == model)
        )
        result = await self.session.execute(stmt)
        existing = result.scalar_one_or_none()

        if existing:
            existing.input_tokens += input_tokens
            existing.output_tokens += output_tokens
            existing.total_cost_usd += cost_usd
            existing.call_count += 1
        else:
            row = CostTrackingRow(
                date=date_str,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_cost_usd=cost_usd,
                call_count=1,
            )
            self.session.add(row)

    async def get_daily_total(self, date_str: str | None = None) -> float:
        if not date_str:
            date_str = datetime.utcnow().strftime("%Y-%m-%d")
        stmt = (
            select(func.sum(CostTrackingRow.total_cost_usd))
            .where(CostTrackingRow.date == date_str)
        )
        result = await self.session.execute(stmt)
        return result.scalar() or 0.0
