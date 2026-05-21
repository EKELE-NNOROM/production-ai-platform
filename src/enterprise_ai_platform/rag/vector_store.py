"""
Vector database abstraction — Chroma (local) or Qdrant (cloud-native).

Implements a small protocol so ``RAGPipeline`` does not depend on a specific vendor.
Switch backends with ``VECTOR_STORE_BACKEND=chroma|qdrant`` in environment variables.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from enterprise_ai_platform.config import get_settings
from enterprise_ai_platform.logging_setup import get_logger

logger = get_logger(__name__)


class VectorStoreBackend(ABC):
    """
    Interface for embedding storage and similarity search.

    Implementations must support upsert (``add_documents``) and query (``similarity_search``).
    """

    @abstractmethod
    def add_documents(self, documents: list[Document], embeddings: Embeddings) -> int:
        """
        Index document chunks with embeddings.

        Args:
            documents: LangChain ``Document`` objects with ``page_content`` and metadata.
            embeddings: Model used to vectorize text.

        Returns:
            Number of chunks written.
        """
        ...

    @abstractmethod
    def similarity_search(
        self,
        query: str,
        embeddings: Embeddings,
        k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """
        Find the top-k most similar chunks to a query string.

        Args:
            query: Natural-language search text.
            embeddings: Same model used at ingest time.
            k: Maximum results to return.
            filter_metadata: Optional metadata equality filter (e.g. ``region=Ontario``).

        Returns:
            List of ``(Document, relevance_score)`` tuples, best match first.
        """
        ...


class ChromaBackend(VectorStoreBackend):
    """
    Persistent ChromaDB — no extra Docker services for local development.

    Data is stored on disk under ``CHROMA_PERSIST_DIR``.
    """

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        """
        Initialize a persistent Chroma client and collection.

        Args:
            persist_dir: Filesystem path for Chroma persistence.
            collection_name: Logical collection name (shared with Qdrant setting).
        """
        import chromadb
        from langchain_community.vectorstores import Chroma

        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection_name = collection_name
        self._persist_dir = persist_dir
        self._Chroma = Chroma
        self._store: Chroma | None = None

    def _get_store(self, embeddings: Embeddings):
        """Lazy-init LangChain Chroma wrapper on first use."""
        if self._store is None:
            self._store = self._Chroma(
                client=self._client,
                collection_name=self._collection_name,
                embedding_function=embeddings,
                persist_directory=str(self._persist_dir),
            )
        return self._store

    def add_documents(self, documents: list[Document], embeddings: Embeddings) -> int:
        """Upsert chunks with unique UUID ids."""
        store = self._get_store(embeddings)
        ids = [str(uuid4()) for _ in documents]
        store.add_documents(documents, ids=ids)
        logger.info("chroma_ingested", count=len(documents))
        return len(documents)

    def similarity_search(
        self,
        query: str,
        embeddings: Embeddings,
        k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """Run vector search with optional Chroma metadata filter."""
        store = self._get_store(embeddings)
        pairs = store.similarity_search_with_relevance_scores(
            query, k=k, filter=filter_metadata or None
        )
        return list(pairs)


class QdrantBackend(VectorStoreBackend):
    """
    Qdrant vector database for Docker Compose and production clusters.

    Auto-creates a 384-dim cosine collection for ``all-MiniLM-L6-v2`` embeddings.
    """

    def __init__(self, url: str, collection_name: str) -> None:
        """
        Connect to Qdrant and ensure the target collection exists.

        Args:
            url: Qdrant HTTP endpoint (e.g. ``http://localhost:6333``).
            collection_name: Collection to read/write.
        """
        from langchain_community.vectorstores import Qdrant
        from qdrant_client import QdrantClient
        from qdrant_client.http.models import Distance, VectorParams

        self._url = url
        self._collection = collection_name
        self._client = QdrantClient(url=url)
        self._Qdrant = Qdrant
        if not self._client.collection_exists(collection_name):
            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            )
        self._vectorstore: Qdrant | None = None

    def _get_store(self, embeddings: Embeddings):
        """Lazy-init LangChain Qdrant wrapper."""
        if self._vectorstore is None:
            self._vectorstore = self._Qdrant(
                client=self._client,
                collection_name=self._collection,
                embeddings=embeddings,
            )
        return self._vectorstore

    def add_documents(self, documents: list[Document], embeddings: Embeddings) -> int:
        """Upsert chunks into Qdrant."""
        store = self._get_store(embeddings)
        store.add_documents(documents)
        logger.info("qdrant_ingested", count=len(documents))
        return len(documents)

    def similarity_search(
        self,
        query: str,
        embeddings: Embeddings,
        k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """
        Vector search; applies metadata filter in Python if Qdrant filter not used.

        Note: Post-filter may return fewer than ``k`` results.
        """
        store = self._get_store(embeddings)
        pairs = store.similarity_search_with_relevance_scores(query, k=k)
        if filter_metadata:
            pairs = [
                (doc, score)
                for doc, score in pairs
                if all(doc.metadata.get(key) == val for key, val in filter_metadata.items())
            ]
        return pairs


def create_vector_store() -> VectorStoreBackend:
    """
    Factory: instantiate the configured vector store backend.

    Returns:
        ``ChromaBackend`` or ``QdrantBackend`` based on ``VECTOR_STORE_BACKEND``.
    """
    settings = get_settings()
    if settings.vector_store_backend.lower() == "qdrant":
        return QdrantBackend(settings.qdrant_url, settings.qdrant_collection)
    return ChromaBackend(
        Path(settings.chroma_persist_dir),
        settings.qdrant_collection,
    )
