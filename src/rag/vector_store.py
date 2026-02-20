"""ChromaDB wrapper for document storage and retrieval."""

from __future__ import annotations

from pathlib import Path

import chromadb
import structlog

from config.settings import settings
from src.rag.embeddings import embed_query, embed_texts

logger = structlog.get_logger()

_client: chromadb.ClientAPI | None = None


def get_chroma_client() -> chromadb.ClientAPI:
    """Get or create the ChromaDB persistent client.

    Lazy initialization: only connects when first used, not at import time.
    Raises RuntimeError if ChromaDB is unavailable.
    """
    global _client
    if _client is None:
        try:
            persist_dir = settings.chroma_persist_dir
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            _client = chromadb.PersistentClient(path=persist_dir)
            logger.info("chromadb_initialized", path=persist_dir)
        except Exception as e:
            logger.error("chromadb_init_failed", error=str(e))
            raise RuntimeError(f"ChromaDB unavailable: {e}") from e
    return _client


def get_collection(name: str = "news") -> chromadb.Collection:
    """Get or create a ChromaDB collection."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


class VectorStore:
    """Wraps ChromaDB for document storage and semantic search."""

    def __init__(self, collection_name: str = "news"):
        self.collection_name = collection_name
        self._collection: chromadb.Collection | None = None

    @property
    def collection(self) -> chromadb.Collection:
        if self._collection is None:
            self._collection = get_collection(self.collection_name)
        return self._collection

    def add_documents(
        self,
        texts: list[str],
        metadatas: list[dict] | None = None,
        ids: list[str] | None = None,
    ) -> None:
        """Add documents with embeddings to the vector store."""
        if not texts:
            return

        embeddings = embed_texts(texts)

        if ids is None:
            import hashlib

            ids = [hashlib.sha256(t.encode()).hexdigest()[:16] for t in texts]

        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas or [{}] * len(texts),
            ids=ids,
        )
        logger.info("documents_added", count=len(texts), collection=self.collection_name)

    def search(
        self,
        query: str,
        n_results: int = 10,
        where: dict | None = None,
    ) -> list[dict]:
        """Semantic search for documents matching the query.

        Returns list of dicts with keys: document, metadata, distance
        """
        query_embedding = embed_query(query)

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        documents = []
        for i in range(len(results["documents"][0])):
            documents.append({
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i] if results["distances"] else 0.0,
            })

        return documents

    def delete_by_metadata(self, where: dict) -> None:
        """Delete documents matching metadata filter."""
        self.collection.delete(where=where)

    def count(self) -> int:
        """Return the number of documents in the collection."""
        return self.collection.count()
