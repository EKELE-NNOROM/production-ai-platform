"""
Local embedding service using sentence-transformers (BRD §6.1).

Converts text chunks and queries into dense vectors for similarity search.
No API key required — suitable for local dev; swap for OpenAI/Cohere in production.
"""

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from enterprise_ai_platform.config import get_settings
from enterprise_ai_platform.logging_setup import get_logger

logger = get_logger(__name__)


class LocalSentenceTransformerEmbeddings(Embeddings):
    """
    LangChain-compatible wrapper around HuggingFace ``sentence-transformers``.

    Default model ``all-MiniLM-L6-v2`` outputs 384-dimensional vectors (matches Qdrant config).
    """

    def __init__(self, model_name: str) -> None:
        """
        Load the embedding model into memory.

        Args:
            model_name: HuggingFace model id (from ``EMBEDDING_MODEL`` setting).
        """
        from sentence_transformers import SentenceTransformer

        logger.info("loading_embedding_model", model=model_name)
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of document chunks for vector index upsert.

        Args:
            texts: List of chunk strings.

        Returns:
            List of embedding vectors (one per input string).
        """
        vectors = self._model.encode(texts, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        """
        Embed a single search query.

        Args:
            text: User question or search string.

        Returns:
            One embedding vector used for similarity search against the index.
        """
        return self.embed_documents([text])[0]


@lru_cache
def get_embeddings() -> Embeddings:
    """
    Return a cached embedding model singleton.

    First call downloads/loads the transformer weights (can take several seconds).

    Returns:
        Configured ``LocalSentenceTransformerEmbeddings`` instance.
    """
    settings = get_settings()
    return LocalSentenceTransformerEmbeddings(settings.embedding_model)
