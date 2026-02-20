"""Semantic search with optional Haiku reranking."""

from __future__ import annotations

import structlog

from src.rag.vector_store import VectorStore

logger = structlog.get_logger()


async def retrieve_context(
    query: str,
    n_results: int = 10,
    top_k: int = 5,
    rerank: bool = True,
    category: str | None = None,
) -> str:
    """Retrieve relevant news context for a query.

    1. Semantic search in ChromaDB for top n_results
    2. Optionally rerank with Haiku to get top_k
    3. Return formatted context string

    Returns concatenated text from top relevant articles.
    """
    vector_store = VectorStore("news")

    # Check if we have any documents
    if vector_store.count() == 0:
        return ""

    where = {"category": category} if category else None
    results = vector_store.search(query, n_results=n_results, where=where)

    if not results:
        return ""

    if rerank and len(results) > top_k:
        results = await _rerank_with_haiku(query, results, top_k)
    else:
        results = results[:top_k]

    # Format context
    context_parts = []
    for r in results:
        source = r["metadata"].get("source", "Unknown")
        title = r["metadata"].get("title", "")
        text = r["document"]
        context_parts.append(f"[{source}] {title}\n{text}")

    context = "\n\n---\n\n".join(context_parts)
    logger.debug("context_retrieved", query=query[:50], results=len(results))
    return context


async def _rerank_with_haiku(
    query: str, results: list[dict], top_k: int
) -> list[dict]:
    """Use Haiku to rerank search results for relevance."""
    try:
        from src.agents.llm_client import llm

        # Build reranking prompt
        passages = []
        for i, r in enumerate(results):
            text = r["document"][:200]
            source = r["metadata"].get("source", "")
            passages.append(f"[{i}] ({source}) {text}")

        prompt = (
            f"Query: {query}\n\n"
            f"Rank these passages by relevance to the query. "
            f"Return ONLY the indices of the top {top_k} most relevant passages, "
            f"comma-separated. Example: 3,0,7,1,4\n\n"
            + "\n".join(passages)
        )

        response = await llm.haiku(prompt, temperature=0.0, max_tokens=100)

        # Parse indices
        indices = []
        for part in response.strip().split(","):
            part = part.strip()
            if part.isdigit():
                idx = int(part)
                if 0 <= idx < len(results):
                    indices.append(idx)
            if len(indices) >= top_k:
                break

        if indices:
            return [results[i] for i in indices]
    except Exception:
        logger.warning("reranking_failed")

    # Fallback: return top_k by vector distance
    return results[:top_k]
