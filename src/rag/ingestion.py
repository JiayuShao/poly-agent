"""News ingestion pipeline: fetch → chunk → embed → store."""

from __future__ import annotations

import hashlib
from datetime import datetime

import structlog

from src.rag.news_sources import Article, fetch_newsapi_articles, fetch_rss_articles
from src.rag.vector_store import VectorStore
from src.storage.database import async_session
from src.storage.orm_models import NewsArticleRow

logger = structlog.get_logger()

CHUNK_SIZE = 500  # tokens (approx 4 chars per token)
CHUNK_OVERLAP = 50


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks by approximate token count."""
    # Approximate: 1 token ≈ 4 characters
    char_size = chunk_size * 4
    char_overlap = overlap * 4

    if len(text) <= char_size:
        return [text] if text.strip() else []

    chunks = []
    start = 0
    while start < len(text):
        end = start + char_size

        # Try to break at sentence boundary
        if end < len(text):
            # Look for last period, question mark, or newline before the end
            for sep in [".\n", ". ", "?\n", "? ", "\n\n", "\n"]:
                last_sep = text.rfind(sep, start + char_size // 2, end)
                if last_sep != -1:
                    end = last_sep + len(sep)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - char_overlap
        if start >= len(text):
            break

    return chunks


async def ingest_articles(articles: list[Article]) -> int:
    """Ingest articles into ChromaDB and track in database.

    Returns number of new chunks added.
    """
    vector_store = VectorStore("news")
    total_chunks = 0

    async with async_session() as session:
        for article in articles:
            if not article.url or not article.content:
                continue

            # Check if already ingested
            from sqlalchemy import select

            stmt = select(NewsArticleRow).where(NewsArticleRow.url == article.url)
            result = await session.execute(stmt)
            if result.scalar_one_or_none():
                continue

            # Chunk the content
            chunks = chunk_text(article.content)
            if not chunks:
                continue

            # Generate unique IDs
            ids = [
                hashlib.sha256(f"{article.url}:{i}".encode()).hexdigest()[:16]
                for i in range(len(chunks))
            ]

            # Metadata for each chunk
            metadatas = [
                {
                    "url": article.url,
                    "title": article.title,
                    "source": article.source,
                    "category": article.category,
                    "published_at": article.published_at.isoformat() if article.published_at else "",
                    "chunk_index": i,
                }
                for i in range(len(chunks))
            ]

            # Add to vector store
            vector_store.add_documents(texts=chunks, metadatas=metadatas, ids=ids)

            # Track in database
            row = NewsArticleRow(
                url=article.url,
                title=article.title,
                source=article.source,
                published_at=article.published_at,
                category=article.category,
                chunk_count=len(chunks),
            )
            session.add(row)
            total_chunks += len(chunks)

        await session.commit()

    logger.info("ingestion_complete", articles=len(articles), chunks=total_chunks)
    return total_chunks


async def run_ingestion_pipeline() -> int:
    """Full ingestion pipeline: fetch from all sources → ingest."""
    # Fetch from sources in parallel
    import asyncio

    rss_task = fetch_rss_articles()
    newsapi_task = fetch_newsapi_articles()

    results = await asyncio.gather(rss_task, newsapi_task, return_exceptions=True)

    all_articles: list[Article] = []
    for result in results:
        if isinstance(result, list):
            all_articles.extend(result)
        elif isinstance(result, Exception):
            logger.warning("source_fetch_failed", error=str(result))

    logger.info("articles_collected", count=len(all_articles))

    if not all_articles:
        return 0

    return await ingest_articles(all_articles)


async def prune_old_articles(days: int = 7) -> int:
    """Remove articles older than `days` from ChromaDB and database."""
    from datetime import timedelta

    from sqlalchemy import delete, select

    cutoff = datetime.utcnow() - timedelta(days=days)
    removed = 0

    async with async_session() as session:
        # Find old articles
        stmt = select(NewsArticleRow).where(NewsArticleRow.ingested_at < cutoff)
        result = await session.execute(stmt)
        old_articles = result.scalars().all()

        if old_articles:
            # Remove from ChromaDB
            vector_store = VectorStore("news")
            for article in old_articles:
                try:
                    vector_store.delete_by_metadata({"url": article.url})
                except Exception:
                    pass
                removed += 1

            # Remove from database
            await session.execute(
                delete(NewsArticleRow).where(NewsArticleRow.ingested_at < cutoff)
            )
            await session.commit()

    logger.info("pruned_old_articles", removed=removed, cutoff_days=days)
    return removed
