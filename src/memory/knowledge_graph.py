"""Knowledge graph for interconnected episodic memory (A-MEM inspired).

Implements Zettelkasten-style memory linking:
- Auto-link new episodes to similar existing ones on store
- Multi-hop traversal: follow links from initial matches for richer context
- Keyword extraction for sparse matching alongside embeddings
- Link types: similar (embedding), category (same market type), causal (outcome-related)

Reference: A-MEM (NeurIPS 2025, arxiv 2502.12110)
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

import structlog

logger = structlog.get_logger()

# Minimum similarity to create a link between episodes
LINK_SIMILARITY_THRESHOLD = 0.55

# Maximum links per episode (prevent over-connection)
MAX_LINKS_PER_EPISODE = 5

# Stop words for keyword extraction
_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "just",
    "don", "now", "and", "but", "or", "if", "while", "that", "this",
    "what", "which", "who", "whom", "these", "those", "it", "its",
    "they", "them", "their", "we", "us", "our", "you", "your", "he",
    "him", "his", "she", "her", "about", "up", "down", "much", "many",
    "any", "market", "price", "will", "yes", "question",
})


def extract_keywords(text: str, max_keywords: int = 10) -> list[str]:
    """Extract meaningful keywords from text using TF-based scoring.

    Simple but effective: tokenize, remove stop words, score by frequency,
    return top-K. No external dependencies needed.
    """
    text = text.lower()
    tokens = re.findall(r"\b[a-z][a-z0-9]{2,}\b", text)

    # Count frequencies, skip stop words
    freq: dict[str, int] = {}
    for token in tokens:
        if token not in _STOP_WORDS and len(token) > 2:
            freq[token] = freq.get(token, 0) + 1

    # Sort by frequency descending, then alphabetically for ties
    sorted_keywords = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
    return [kw for kw, _ in sorted_keywords[:max_keywords]]


def infer_tags(question: str, category: str = "", lesson: str = "") -> list[str]:
    """Infer semantic tags from question content and category.

    Tags enable fast category-based linking without embedding computation.
    """
    tags = []
    text = f"{question} {lesson}".lower()

    # Category tag
    if category:
        tags.append(f"cat:{category.lower()}")

    # Domain tags from content patterns
    domain_patterns = {
        "politics": ["election", "president", "vote", "congress", "senate", "democrat", "republican", "trump", "biden"],
        "crypto": ["bitcoin", "ethereum", "btc", "eth", "crypto", "token", "blockchain", "defi"],
        "sports": ["win", "championship", "nba", "nfl", "mlb", "soccer", "football", "team", "player"],
        "finance": ["stock", "market", "fed", "inflation", "gdp", "recession", "rate", "treasury"],
        "tech": ["ai", "google", "apple", "microsoft", "openai", "model", "launch", "release"],
        "geopolitics": ["war", "conflict", "sanction", "treaty", "nato", "china", "russia", "ukraine"],
        "science": ["climate", "temperature", "vaccine", "fda", "study", "research"],
    }

    for domain, patterns in domain_patterns.items():
        if any(p in text for p in patterns):
            tags.append(f"domain:{domain}")

    # Outcome-related tags from lesson
    if lesson:
        lesson_lower = lesson.lower()
        if any(w in lesson_lower for w in ["overconfident", "too high", "overshoot"]):
            tags.append("bias:overconfident")
        if any(w in lesson_lower for w in ["underconfident", "too low", "undershoot"]):
            tags.append("bias:underconfident")
        if any(w in lesson_lower for w in ["base rate", "reference class", "historical"]):
            tags.append("method:base_rate")
        if any(w in lesson_lower for w in ["news", "breaking", "event"]):
            tags.append("method:news_driven")

    return tags


class KnowledgeGraph:
    """Manages episode links and multi-hop traversal."""

    async def auto_link_episode(
        self,
        episode_id: int,
        embedding: list[float],
        category: str = "",
        tags: list[str] | None = None,
    ) -> int:
        """Find and create links from a new episode to existing similar ones.

        Uses embedding similarity for 'similar' links and category matching
        for 'category' links.

        Returns the number of links created.
        """
        if not embedding:
            return 0

        try:
            from sqlalchemy import select

            from src.storage.database import async_session
            from src.storage.orm_models import EpisodeRow, MemoryLinkRow

            async with async_session() as session:
                # Fetch recent episodes (candidates for linking)
                stmt = (
                    select(EpisodeRow)
                    .where(EpisodeRow.id != episode_id)
                    .order_by(EpisodeRow.created_at.desc())
                    .limit(200)
                )
                result = await session.execute(stmt)
                candidates = result.scalars().all()

                if not candidates:
                    return 0

                # Score candidates by embedding similarity
                scored = []
                for cand in candidates:
                    cand_embedding = json.loads(cand.embedding) if cand.embedding else []
                    if not cand_embedding:
                        continue
                    sim = _cosine_similarity(embedding, cand_embedding)
                    scored.append((sim, cand))

                scored.sort(key=lambda x: x[0], reverse=True)

                links_created = 0
                for sim, cand in scored[:MAX_LINKS_PER_EPISODE]:
                    if sim < LINK_SIMILARITY_THRESHOLD:
                        break

                    # Determine link type
                    link_type = "similar"
                    if category and cand.category == category:
                        link_type = "category"

                    # Check for tag overlap (boost connection type)
                    if tags:
                        cand_tags = json.loads(cand.tags) if cand.tags else []
                        shared_tags = set(tags) & set(cand_tags)
                        if any(t.startswith("domain:") for t in shared_tags):
                            link_type = "category"

                    # Create bidirectional links
                    link_fwd = MemoryLinkRow(
                        source_episode_id=episode_id,
                        target_episode_id=cand.id,
                        link_type=link_type,
                        strength=sim,
                    )
                    link_bwd = MemoryLinkRow(
                        source_episode_id=cand.id,
                        target_episode_id=episode_id,
                        link_type=link_type,
                        strength=sim,
                    )
                    session.add(link_fwd)
                    session.add(link_bwd)
                    links_created += 1

                if links_created > 0:
                    await session.commit()

                logger.debug(
                    "episode_auto_linked",
                    episode_id=episode_id,
                    links_created=links_created,
                )
                return links_created

        except Exception as e:
            logger.warning("auto_link_failed", episode_id=episode_id, error=str(e))
            return 0

    async def get_linked_episodes(
        self,
        episode_ids: list[int],
        max_hops: int = 1,
        max_results: int = 5,
    ) -> list[dict]:
        """Multi-hop traversal: get episodes linked to the given seed episodes.

        Starting from seed episode IDs, follow links up to max_hops levels deep.
        Returns episodes not in the seed set, sorted by link strength.

        Args:
            episode_ids: Starting episode IDs (from initial semantic search).
            max_hops: How many link levels to traverse (1 = direct links only).
            max_results: Maximum episodes to return.

        Returns:
            List of dicts with episode data and traversal metadata.
        """
        if not episode_ids:
            return []

        try:
            from sqlalchemy import select

            from src.storage.database import async_session
            from src.storage.orm_models import EpisodeRow, MemoryLinkRow

            visited: set[int] = set(episode_ids)
            frontier: set[int] = set(episode_ids)
            linked_episodes: dict[int, dict] = {}  # id -> {episode_data, strength, hop}

            async with async_session() as session:
                for hop in range(1, max_hops + 1):
                    if not frontier:
                        break

                    # Get all links from frontier episodes
                    stmt = (
                        select(MemoryLinkRow)
                        .where(MemoryLinkRow.source_episode_id.in_(frontier))
                    )
                    result = await session.execute(stmt)
                    links = result.scalars().all()

                    next_frontier: set[int] = set()
                    for link in links:
                        target_id = link.target_episode_id
                        if target_id in visited:
                            continue

                        # Track the best strength for this target
                        if target_id not in linked_episodes or link.strength > linked_episodes[target_id]["strength"]:
                            linked_episodes[target_id] = {
                                "episode_id": target_id,
                                "strength": link.strength,
                                "hop": hop,
                                "link_type": link.link_type,
                            }
                        next_frontier.add(target_id)

                    visited.update(next_frontier)
                    frontier = next_frontier

                if not linked_episodes:
                    return []

                # Sort by strength descending, take top results
                sorted_linked = sorted(
                    linked_episodes.values(),
                    key=lambda x: x["strength"],
                    reverse=True,
                )[:max_results]

                # Fetch the actual episode data
                target_ids = [item["episode_id"] for item in sorted_linked]
                stmt = select(EpisodeRow).where(EpisodeRow.id.in_(target_ids))
                result = await session.execute(stmt)
                episodes_by_id = {ep.id: ep for ep in result.scalars().all()}

                results = []
                for item in sorted_linked:
                    ep = episodes_by_id.get(item["episode_id"])
                    if not ep:
                        continue
                    outcome_str = "YES" if ep.outcome == 1 else "NO"
                    results.append({
                        "question": ep.question,
                        "predicted_prob": ep.predicted_prob,
                        "outcome": outcome_str,
                        "brier_score": ep.brier_score,
                        "lesson": ep.lesson,
                        "category": ep.category,
                        "link_strength": round(item["strength"], 3),
                        "hop": item["hop"],
                        "link_type": item["link_type"],
                    })

                return results

        except Exception as e:
            logger.warning("multi_hop_retrieval_failed", error=str(e))
            return []

    async def get_cross_market_insights(
        self,
        category: str,
        tags: list[str] | None = None,
        limit: int = 5,
    ) -> list[dict]:
        """Get insights from related markets via shared tags/category.

        Enables cross-market reasoning: "elections affect crypto markets"
        by finding episodes that share domain tags.
        """
        if not category and not tags:
            return []

        try:
            from sqlalchemy import or_, select

            from src.storage.database import async_session
            from src.storage.orm_models import EpisodeRow

            async with async_session() as session:
                conditions = []
                if category:
                    conditions.append(EpisodeRow.category == category)
                if tags:
                    # Search for episodes whose tags JSON contains any of our tags
                    for tag in tags[:3]:  # Limit tag searches
                        conditions.append(EpisodeRow.tags.contains(tag))

                if not conditions:
                    return []

                stmt = (
                    select(EpisodeRow)
                    .where(or_(*conditions))
                    .order_by(EpisodeRow.brier_score.asc())  # Best predictions first
                    .limit(limit)
                )
                result = await session.execute(stmt)
                episodes = result.scalars().all()

                return [
                    {
                        "question": ep.question,
                        "predicted_prob": ep.predicted_prob,
                        "outcome": "YES" if ep.outcome == 1 else "NO",
                        "brier_score": ep.brier_score,
                        "lesson": ep.lesson,
                        "category": ep.category,
                    }
                    for ep in episodes
                ]

        except Exception as e:
            logger.warning("cross_market_insights_failed", error=str(e))
            return []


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


# Singleton
knowledge_graph = KnowledgeGraph()
