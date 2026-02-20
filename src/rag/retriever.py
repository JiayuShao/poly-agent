"""Hybrid retrieval: dense (ChromaDB) + sparse (BM25) with cross-encoder reranking.

Pipeline:
1. Dense retrieval via ChromaDB (semantic similarity)
2. Sparse retrieval via BM25 (keyword matching)
3. Reciprocal Rank Fusion (RRF) to merge results
4. Optional reranking via cross-encoder model or Haiku fallback
"""

from __future__ import annotations

import math
import re

import structlog

from src.rag.vector_store import VectorStore

logger = structlog.get_logger()

# RRF constant (standard value from literature)
RRF_K = 60

# Cross-encoder model for reranking (loaded lazily)
_cross_encoder = None
_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _get_cross_encoder():
    """Lazily load the cross-encoder model for reranking."""
    global _cross_encoder
    if _cross_encoder is None:
        try:
            from sentence_transformers import CrossEncoder

            _cross_encoder = CrossEncoder(_CROSS_ENCODER_MODEL)
            logger.info("cross_encoder_loaded", model=_CROSS_ENCODER_MODEL)
        except (ImportError, Exception) as e:
            logger.debug("cross_encoder_not_available", error=str(e))
            return None
    return _cross_encoder


class BM25Index:
    """Simple in-memory BM25 index for sparse retrieval.

    Lightweight implementation that doesn't require external libraries.
    Rebuilt on each search from the document collection.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs: dict[str, int] = {}
        self.doc_lens: list[int] = []
        self.avg_dl: float = 0
        self.corpus_size: int = 0
        self.term_freqs: list[dict[str, int]] = []
        self.documents: list[dict] = []

    def index(self, documents: list[dict]) -> None:
        """Build BM25 index from a list of document dicts."""
        self.documents = documents
        self.corpus_size = len(documents)
        self.doc_freqs = {}
        self.doc_lens = []
        self.term_freqs = []

        for doc in documents:
            text = doc.get("document", "")
            tokens = _tokenize(text)
            self.doc_lens.append(len(tokens))

            # Term frequencies for this document
            tf: dict[str, int] = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
            self.term_freqs.append(tf)

            # Document frequencies (how many docs contain each term)
            for token in set(tokens):
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1

        self.avg_dl = sum(self.doc_lens) / max(self.corpus_size, 1)

    def search(self, query: str, n_results: int = 10) -> list[tuple[int, float]]:
        """Search the index and return (doc_index, score) tuples."""
        if not self.documents:
            return []

        query_tokens = _tokenize(query)
        scores: list[float] = [0.0] * self.corpus_size

        for token in query_tokens:
            if token not in self.doc_freqs:
                continue

            df = self.doc_freqs[token]
            idf = math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1)

            for i in range(self.corpus_size):
                tf = self.term_freqs[i].get(token, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[i]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
                scores[i] += idf * numerator / denominator

        # Sort by score descending
        scored = [(i, s) for i, s in enumerate(scores) if s > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:n_results]


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    text = text.lower()
    tokens = re.findall(r"\b\w+\b", text)
    return tokens


def _reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = RRF_K,
) -> list[str]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion.

    Args:
        ranked_lists: List of lists, each containing document IDs in ranked order.
        k: RRF constant (default 60).

    Returns:
        Merged ranked list of document IDs.
    """
    scores: dict[str, float] = {}
    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list):
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)

    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in sorted_docs]


async def retrieve_context(
    query: str,
    n_results: int = 10,
    top_k: int = 5,
    rerank: bool = True,
    category: str | None = None,
) -> str:
    """Retrieve relevant news context using hybrid retrieval.

    Pipeline:
    1. Dense retrieval (ChromaDB semantic search)
    2. Sparse retrieval (BM25 keyword matching)
    3. RRF fusion of both result sets
    4. Cross-encoder reranking (if available) or Haiku fallback

    Returns concatenated text from top relevant articles.
    """
    vector_store = VectorStore("news")

    # Check if we have any documents
    if vector_store.count() == 0:
        return ""

    where = {"category": category} if category else None

    # 1. Dense retrieval (ChromaDB)
    dense_results = vector_store.search(query, n_results=n_results, where=where)

    if not dense_results:
        return ""

    # 2. Sparse retrieval (BM25)
    sparse_results = _bm25_search(dense_results, query, n_results=n_results)

    # 3. RRF fusion
    if sparse_results:
        # Create document ID mapping
        doc_map: dict[str, dict] = {}
        for r in dense_results:
            doc_id = _doc_id(r)
            doc_map[doc_id] = r
        for r in sparse_results:
            doc_id = _doc_id(r)
            if doc_id not in doc_map:
                doc_map[doc_id] = r

        # Create ranked lists
        dense_ranked = [_doc_id(r) for r in dense_results]
        sparse_ranked = [_doc_id(r) for r in sparse_results]

        # Fuse rankings
        fused_ids = _reciprocal_rank_fusion([dense_ranked, sparse_ranked])
        fused_results = [doc_map[did] for did in fused_ids if did in doc_map]
    else:
        fused_results = dense_results

    # 4. Rerank
    if rerank and len(fused_results) > top_k:
        fused_results = await _rerank(query, fused_results, top_k)
    else:
        fused_results = fused_results[:top_k]

    # Format context
    context_parts = []
    for r in fused_results:
        source = r["metadata"].get("source", "Unknown")
        title = r["metadata"].get("title", "")
        text = r["document"]
        context_parts.append(f"[{source}] {title}\n{text}")

    context = "\n\n---\n\n".join(context_parts)
    logger.debug("context_retrieved", query=query[:50], results=len(fused_results))
    return context


def _doc_id(result: dict) -> str:
    """Generate a unique ID for a search result."""
    meta = result.get("metadata", {})
    title = meta.get("title", "")
    source = meta.get("source", "")
    # Use first 50 chars of document as part of ID to handle duplicates
    doc_prefix = result.get("document", "")[:50]
    return f"{source}:{title}:{doc_prefix}"


def _bm25_search(
    dense_results: list[dict],
    query: str,
    n_results: int = 10,
) -> list[dict]:
    """Run BM25 search over the same document set as dense retrieval.

    We index the dense results (which are already a candidate set from ChromaDB)
    and re-rank them using BM25. This is efficient because we avoid maintaining
    a separate full-corpus BM25 index.
    """
    if not dense_results:
        return []

    try:
        bm25 = BM25Index()
        bm25.index(dense_results)
        scored = bm25.search(query, n_results=n_results)
        return [dense_results[idx] for idx, _ in scored]
    except Exception as e:
        logger.warning("bm25_search_failed", error=str(e))
        return []


async def _rerank(
    query: str, results: list[dict], top_k: int
) -> list[dict]:
    """Rerank results using cross-encoder (preferred) or Haiku (fallback)."""
    # Try cross-encoder first (faster, cheaper, no API call)
    reranked = _rerank_with_cross_encoder(query, results, top_k)
    if reranked is not None:
        return reranked

    # Fall back to Haiku reranking
    return await _rerank_with_haiku(query, results, top_k)


def _rerank_with_cross_encoder(
    query: str, results: list[dict], top_k: int
) -> list[dict] | None:
    """Use a cross-encoder model to rerank search results."""
    encoder = _get_cross_encoder()
    if encoder is None:
        return None

    try:
        pairs = [(query, r["document"][:512]) for r in results]
        scores = encoder.predict(pairs)

        # Sort by score descending
        scored = list(zip(scores, results))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]
    except Exception:
        logger.debug("cross_encoder_reranking_failed")
        return None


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
