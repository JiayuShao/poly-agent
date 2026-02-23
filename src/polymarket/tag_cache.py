"""In-memory cache for Polymarket tags and categories.

Fetches from Gamma API /tags and /categories endpoints, caches for 1 hour.
Provides fuzzy matching for user queries against tag slugs and labels.
"""

from __future__ import annotations

import difflib
import time
from dataclasses import dataclass, field

import structlog

logger = structlog.get_logger()

# Cache TTL: 1 hour
CACHE_TTL_SECONDS = 3600


@dataclass
class TagInfo:
    """A Polymarket tag (e.g. 'ai', 'bitcoin', 'nba')."""

    slug: str
    label: str

    @classmethod
    def from_api(cls, data: dict) -> TagInfo:
        slug = data.get("slug", data.get("tag_slug", ""))
        label = data.get("label", data.get("name", slug))
        return cls(slug=slug, label=label)


@dataclass
class CategoryInfo:
    """A Polymarket category (hierarchical grouping of tags)."""

    slug: str
    label: str
    parent_slug: str = ""
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_api(cls, data: dict) -> CategoryInfo:
        slug = data.get("slug", "")
        label = data.get("label", data.get("name", slug))
        parent = data.get("parent", data.get("parent_slug", ""))
        tags = data.get("tags", [])
        if isinstance(tags, list):
            tags = [t.get("slug", t) if isinstance(t, dict) else str(t) for t in tags]
        else:
            tags = []
        return cls(slug=slug, label=label, parent_slug=parent, tags=tags)


class TagCache:
    """In-memory cache for Polymarket tags and categories with TTL refresh."""

    def __init__(self) -> None:
        self._tags: list[TagInfo] = []
        self._categories: list[CategoryInfo] = []
        self._last_refresh: float = 0.0
        self._loading: bool = False

    @property
    def is_stale(self) -> bool:
        return (time.time() - self._last_refresh) > CACHE_TTL_SECONDS

    async def ensure_loaded(self) -> None:
        """Refresh cache if stale. Safe to call repeatedly."""
        if not self.is_stale and self._tags:
            return
        await self.refresh()

    async def refresh(self) -> None:
        """Fetch fresh data from Gamma API."""
        if self._loading:
            return
        self._loading = True
        try:
            from config.settings import settings
            from src.polymarket.gamma_client import GammaClient

            gamma = GammaClient(settings.gamma_api_url)
            try:
                raw_tags = await gamma.get_tags()
                raw_categories = await gamma.get_categories()

                self._tags = [TagInfo.from_api(t) for t in raw_tags]
                self._categories = [CategoryInfo.from_api(c) for c in raw_categories]
                self._last_refresh = time.time()

                logger.info(
                    "tag_cache_refreshed",
                    tags=len(self._tags),
                    categories=len(self._categories),
                )
            finally:
                await gamma.close()
        except Exception:
            logger.exception("tag_cache_refresh_failed")
        finally:
            self._loading = False

    def get_all_tags(self) -> list[TagInfo]:
        """Return all cached tags."""
        return list(self._tags)

    def get_top_categories(self) -> list[CategoryInfo]:
        """Return root categories (no parent)."""
        return [c for c in self._categories if not c.parent_slug]

    def get_children(self, parent_slug: str) -> list[CategoryInfo]:
        """Return child categories of a given parent."""
        return [c for c in self._categories if c.parent_slug == parent_slug]

    def get_tags_for_category(self, category_slug: str) -> list[TagInfo]:
        """Return tags belonging to a category."""
        cat = next((c for c in self._categories if c.slug == category_slug), None)
        if not cat:
            return []
        tag_slugs = set(cat.tags)
        return [t for t in self._tags if t.slug in tag_slugs]

    def fuzzy_match_tag(self, query: str, cutoff: float = 0.6) -> str | None:
        """Find the best matching tag slug for a user query.

        Matches against both tag slugs and labels using difflib.
        Returns the best matching slug, or None if no match above cutoff.
        """
        if not self._tags:
            return None

        query_lower = query.lower().strip()

        # Exact slug match first
        for tag in self._tags:
            if tag.slug == query_lower:
                return tag.slug

        # Exact label match
        for tag in self._tags:
            if tag.label.lower() == query_lower:
                return tag.slug

        # Substring match (query is contained in slug/label or vice versa)
        for tag in self._tags:
            if query_lower in tag.slug or query_lower in tag.label.lower():
                return tag.slug
            if tag.slug in query_lower or tag.label.lower() in query_lower:
                return tag.slug

        # Fuzzy match against slugs
        slugs = [t.slug for t in self._tags]
        slug_matches = difflib.get_close_matches(
            query_lower, slugs, n=1, cutoff=cutoff
        )
        if slug_matches:
            return slug_matches[0]

        # Fuzzy match against labels
        labels = {t.label.lower(): t.slug for t in self._tags}
        label_matches = difflib.get_close_matches(
            query_lower, list(labels.keys()), n=1, cutoff=cutoff
        )
        if label_matches:
            return labels[label_matches[0]]

        return None


# Module-level singleton
tag_cache = TagCache()
