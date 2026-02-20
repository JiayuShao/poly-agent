"""News fetchers: RSS feeds, NewsAPI, Tavily."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import httpx
import structlog

from config.settings import settings

logger = structlog.get_logger()


@dataclass
class Article:
    """Normalized article from any source."""

    url: str
    title: str
    content: str
    source: str
    published_at: datetime | None = None
    category: str = ""
    metadata: dict = field(default_factory=dict)


# --- RSS Feeds ---

# Key RSS feeds for prediction market topics
RSS_FEEDS = [
    # General news
    ("https://feeds.bbci.co.uk/news/rss.xml", "BBC News", "general"),
    ("https://rss.nytimes.com/services/xml/rss/nyt/World.xml", "NYT World", "general"),
    ("https://feeds.reuters.com/reuters/topNews", "Reuters", "general"),
    # Crypto
    ("https://cointelegraph.com/rss", "CoinTelegraph", "crypto"),
    ("https://www.coindesk.com/arc/outboundfeeds/rss/", "CoinDesk", "crypto"),
    # Politics
    ("https://www.politico.com/rss/politicopicks.xml", "Politico", "politics"),
    ("https://feeds.feedburner.com/realclearpolitics/qlMj", "RealClearPolitics", "politics"),
    # Finance
    ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=^GSPC", "Yahoo Finance", "finance"),
]


async def fetch_rss_articles(max_per_feed: int = 10) -> list[Article]:
    """Fetch articles from RSS feeds."""
    import feedparser

    articles = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        for feed_url, source_name, category in RSS_FEEDS:
            try:
                resp = await client.get(feed_url)
                feed = feedparser.parse(resp.text)
                for entry in feed.entries[:max_per_feed]:
                    published = None
                    if hasattr(entry, "published_parsed") and entry.published_parsed:
                        published = datetime(*entry.published_parsed[:6])

                    articles.append(
                        Article(
                            url=entry.get("link", ""),
                            title=entry.get("title", ""),
                            content=entry.get("summary", entry.get("description", "")),
                            source=source_name,
                            published_at=published,
                            category=category,
                        )
                    )
            except Exception:
                logger.warning("rss_fetch_failed", feed=feed_url)

    logger.info("rss_articles_fetched", count=len(articles))
    return articles


# --- NewsAPI ---


async def fetch_newsapi_articles(
    query: str = "prediction market OR cryptocurrency OR politics",
    page_size: int = 20,
) -> list[Article]:
    """Fetch articles from NewsAPI."""
    if not settings.news_api_key:
        return []

    articles = []
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": query,
                    "apiKey": settings.news_api_key,
                    "pageSize": page_size,
                    "sortBy": "publishedAt",
                    "language": "en",
                },
            )
            data = resp.json()
            for item in data.get("articles", []):
                published = None
                if item.get("publishedAt"):
                    try:
                        published = datetime.fromisoformat(
                            item["publishedAt"].replace("Z", "+00:00")
                        )
                    except ValueError:
                        pass

                content = item.get("content", "") or item.get("description", "")
                if content:
                    articles.append(
                        Article(
                            url=item.get("url", ""),
                            title=item.get("title", ""),
                            content=content,
                            source=item.get("source", {}).get("name", "NewsAPI"),
                            published_at=published,
                            category="general",
                        )
                    )
    except Exception:
        logger.warning("newsapi_fetch_failed")

    logger.info("newsapi_articles_fetched", count=len(articles))
    return articles


# --- Tavily Search ---


async def search_tavily(query: str, max_results: int = 5) -> list[Article]:
    """Search for recent articles using Tavily API."""
    if not settings.tavily_api_key:
        return []

    articles = []
    try:
        from tavily import AsyncTavilyClient

        client = AsyncTavilyClient(api_key=settings.tavily_api_key)
        results = await client.search(query, max_results=max_results, search_depth="advanced")

        for item in results.get("results", []):
            articles.append(
                Article(
                    url=item.get("url", ""),
                    title=item.get("title", ""),
                    content=item.get("content", ""),
                    source="Tavily",
                    category="search",
                    metadata={"score": item.get("score", 0)},
                )
            )
    except Exception:
        logger.warning("tavily_search_failed", query=query)

    return articles
