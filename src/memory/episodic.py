"""Episodic memory — store and recall past prediction experiences.

Implements the CoALA framework's episodic memory component with
A-MEM (NeurIPS 2025) knowledge graph enhancements:
- Store structured episodes (question, prediction, outcome, lesson, embedding)
- Auto-extract keywords and semantic tags on store
- Auto-link to similar existing episodes (Zettelkasten-style)
- Semantic search via sentence-transformers cosine similarity
- Multi-hop retrieval via knowledge graph links
- Inject top-K similar + linked episodes as forecaster context

Uses SQLite-backed storage with embeddings computed via sentence-transformers
(avoids ChromaDB pydantic compatibility issues).
"""

from __future__ import annotations

import json

import structlog

logger = structlog.get_logger()

# Lazy-loaded embedding model
_model = None
_EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 dimension


def _get_model():
    """Lazy-load the sentence-transformers model."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("embedding_model_loaded", model="all-MiniLM-L6-v2")
        except ImportError:
            logger.warning("sentence_transformers_not_installed")
            return None
    return _model


def _compute_embedding(text: str) -> list[float]:
    """Compute embedding vector for text."""
    model = _get_model()
    if model is None:
        return []
    embedding = model.encode(text, normalize_embeddings=True)
    return embedding.tolist()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class EpisodicMemory:
    """Store and recall past prediction experiences using semantic search + knowledge graph."""

    async def store_episode(
        self,
        prediction_id: int,
        question: str,
        predicted_prob: float,
        outcome: int,
        brier_score: float,
        lesson: str,
        category: str = "",
    ) -> None:
        """Store an episode with embedding, keywords, tags, and auto-link to similar episodes."""
        embedding = _compute_embedding(question)

        # Extract keywords and tags for knowledge graph
        try:
            from src.memory.knowledge_graph import extract_keywords, infer_tags

            keywords = extract_keywords(f"{question} {lesson}")
            tags = infer_tags(question, category=category, lesson=lesson)
        except Exception:
            keywords = []
            tags = []

        try:
            from src.storage.database import async_session
            from src.storage.orm_models import EpisodeRow

            async with async_session() as session:
                row = EpisodeRow(
                    prediction_id=prediction_id,
                    question=question,
                    predicted_prob=predicted_prob,
                    outcome=outcome,
                    brier_score=brier_score,
                    lesson=lesson,
                    category=category,
                    embedding=json.dumps(embedding),
                    keywords=json.dumps(keywords),
                    tags=json.dumps(tags),
                )
                session.add(row)
                await session.commit()
                await session.refresh(row)
                episode_id = row.id

            logger.debug(
                "episode_stored",
                prediction_id=prediction_id,
                has_embedding=bool(embedding),
                keywords=keywords[:5],
                tags=tags[:5],
            )

            # Auto-link to similar episodes via knowledge graph
            if embedding:
                try:
                    from src.memory.knowledge_graph import knowledge_graph

                    links = await knowledge_graph.auto_link_episode(
                        episode_id=episode_id,
                        embedding=embedding,
                        category=category,
                        tags=tags,
                    )
                    if links > 0:
                        logger.debug(
                            "episode_linked",
                            episode_id=episode_id,
                            links_created=links,
                        )
                except Exception as e:
                    logger.warning(
                        "episode_auto_link_failed",
                        episode_id=episode_id,
                        error=type(e).__name__,
                        detail=str(e),
                    )

        except Exception as e:
            logger.warning(
                "episode_store_failed",
                prediction_id=prediction_id,
                error=type(e).__name__,
                detail=str(e),
            )

    async def recall_similar(
        self,
        question: str,
        top_k: int = 3,
        multi_hop: bool = True,
    ) -> list[dict]:
        """Recall similar past episodes via semantic search + knowledge graph links.

        Pipeline:
        1. Semantic search (embedding cosine similarity) for top-K direct matches
        2. Multi-hop traversal via knowledge graph links for additional context
        3. Merge and deduplicate results

        Returns list of dicts with question, outcome, lesson, similarity score.
        """
        query_embedding = _compute_embedding(question)

        if not query_embedding:
            return await self._recall_keyword(question, top_k)

        try:
            from sqlalchemy import select

            from src.storage.database import async_session
            from src.storage.orm_models import EpisodeRow

            async with async_session() as session:
                stmt = select(EpisodeRow).order_by(EpisodeRow.created_at.desc()).limit(200)
                result = await session.execute(stmt)
                episodes = result.scalars().all()

            if not episodes:
                return []

            # Compute similarities
            scored = []
            for ep in episodes:
                ep_embedding = json.loads(ep.embedding) if ep.embedding else []
                if not ep_embedding:
                    continue
                sim = _cosine_similarity(query_embedding, ep_embedding)
                scored.append((sim, ep))

            scored.sort(key=lambda x: x[0], reverse=True)

            # Direct semantic matches
            direct_results = []
            direct_ids = []
            for sim, ep in scored[:top_k]:
                if sim < 0.3:
                    continue
                outcome_str = "YES" if ep.outcome == 1 else "NO"
                direct_results.append({
                    "question": ep.question,
                    "predicted_prob": ep.predicted_prob,
                    "outcome": outcome_str,
                    "brier_score": ep.brier_score,
                    "lesson": ep.lesson,
                    "similarity": round(sim, 3),
                    "category": ep.category,
                    "source": "direct",
                })
                direct_ids.append(ep.id)

            # Multi-hop: follow knowledge graph links from direct matches
            linked_results = []
            if multi_hop and direct_ids:
                try:
                    from src.memory.knowledge_graph import knowledge_graph

                    linked = await knowledge_graph.get_linked_episodes(
                        episode_ids=direct_ids,
                        max_hops=2,
                        max_results=top_k,
                    )
                    # Deduplicate: only include linked episodes not already in direct results
                    direct_questions = {r["question"] for r in direct_results}
                    for item in linked:
                        if item["question"] not in direct_questions:
                            item["source"] = f"linked_hop{item.get('hop', 1)}"
                            item["similarity"] = item.pop("link_strength", 0)
                            item.pop("hop", None)
                            item.pop("link_type", None)
                            linked_results.append(item)
                except Exception:
                    logger.debug("multi_hop_recall_unavailable")

            # Merge: direct matches first, then linked
            all_results = direct_results + linked_results
            return all_results[:top_k * 2]  # Allow more results when links add value

        except Exception:
            logger.warning("episode_recall_failed")
            return []

    async def _recall_keyword(
        self, question: str, top_k: int = 3
    ) -> list[dict]:
        """Fallback keyword-based recall when embeddings aren't available."""
        try:
            from sqlalchemy import or_, select

            from src.storage.database import async_session
            from src.storage.orm_models import EpisodeRow

            words = [w.lower() for w in question.split() if len(w) > 3]
            if not words:
                return []

            conditions = [EpisodeRow.question.ilike(f"%{w}%") for w in words[:5]]

            async with async_session() as session:
                stmt = (
                    select(EpisodeRow)
                    .where(or_(*conditions))
                    .order_by(EpisodeRow.created_at.desc())
                    .limit(top_k)
                )
                result = await session.execute(stmt)
                episodes = result.scalars().all()

            results = []
            for ep in episodes:
                outcome_str = "YES" if ep.outcome == 1 else "NO"
                results.append({
                    "question": ep.question,
                    "predicted_prob": ep.predicted_prob,
                    "outcome": outcome_str,
                    "brier_score": ep.brier_score,
                    "lesson": ep.lesson,
                    "similarity": 0.0,
                    "category": ep.category,
                    "source": "keyword",
                })
            return results
        except Exception:
            return []


# Singleton
episodic_memory = EpisodicMemory()
