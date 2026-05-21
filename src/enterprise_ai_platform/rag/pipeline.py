"""
End-to-end RAG pipeline (BRD §6.1, §12).

Lifecycle:
  1. **Ingest** — load markdown/text, chunk, embed, store in vector DB
  2. **Retrieve** — semantic search with optional metadata filters
  3. **Format** — build ``context_text`` and ``RetrievedChunk`` citations for the LLM

Used by the agent tool ``search_knowledge`` and the direct ``POST /v1/rag/search`` API.
"""

from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from enterprise_ai_platform.config import get_settings
from enterprise_ai_platform.logging_setup import get_logger
from enterprise_ai_platform.monitoring.metrics import MetricsCollector
from enterprise_ai_platform.rag.embeddings import get_embeddings
from enterprise_ai_platform.rag.vector_store import create_vector_store

logger = get_logger(__name__)


class RetrievedChunk(BaseModel):
    """
    One passage returned from vector search, with citation fields.

    Attributes:
        content: Text chunk shown to the LLM.
        score: Similarity/relevance score (higher = better match).
        source: Filename or document id from metadata.
        doc_type: Category (policy, ops, incident, etc.).
        region: Geographic filter tag if set at ingest.
        page: Optional page number for PDF-derived docs.
    """

    content: str
    score: float
    source: str
    doc_type: str = ""
    region: str = ""
    page: int | None = None


class RAGResult(BaseModel):
    """
    Full retrieval result for one query.

    Attributes:
        query: Original search string.
        chunks: Ranked list of ``RetrievedChunk``.
        context_text: Pre-formatted block injected into the LLM prompt.
    """

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    context_text: str = ""


class RAGPipeline:
    """
    Orchestrates document ingestion and semantic retrieval.

    Chunking defaults (~800 chars, 120 overlap) suit policy PDFs and ops runbooks.
    """

    def __init__(self, metrics: MetricsCollector | None = None) -> None:
        """
        Wire embeddings, vector store, text splitter, and optional metrics.

        Args:
            metrics: Collector for retrieval SLO metrics; creates one if omitted.
        """
        self._embeddings = get_embeddings()
        self._store = create_vector_store()
        self._metrics = metrics or MetricsCollector()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=120,
            separators=["\n\n", "\n", ". ", " "],
        )

    def load_text_file(self, path: Path, metadata: dict[str, Any]) -> list[Document]:
        """
        Read a UTF-8 text/markdown file and split into LangChain documents.

        Args:
            path: Filesystem path to the source file.
            metadata: Tags merged into every chunk (region, doc_type, etc.).

        Returns:
            Initial documents before secondary chunking in ``ingest_documents``.
        """
        text = path.read_text(encoding="utf-8")
        base_meta = {"source": str(path.name), **metadata}
        return self._splitter.create_documents([text], metadatas=[base_meta])

    def ingest_documents(self, documents: list[Document]) -> int:
        """
        Chunk, embed, and upsert documents into the vector index.

        Args:
            documents: One or more loaded documents (may be further split).

        Returns:
            Number of chunks indexed (0 if input empty).
        """
        if not documents:
            return 0
        chunks = self._splitter.split_documents(documents)
        count = self._store.add_documents(chunks, self._embeddings)
        logger.info("rag_ingest_complete", chunks=count)
        return count

    def ingest_directory(self, directory: Path, default_metadata: dict[str, Any] | None = None) -> int:
        """
        Batch-ingest all ``.md`` and ``.txt`` files under a directory tree.

        Args:
            directory: Root folder (e.g. ``data/documents``).
            default_metadata: Tags applied to every file in addition to per-file tags.

        Returns:
            Total chunks indexed across all files.
        """
        total = 0
        meta = default_metadata or {}
        for path in sorted(directory.glob("**/*")):
            if path.suffix.lower() in {".md", ".txt"}:
                docs = self.load_text_file(path, {**meta, "doc_type": path.stem})
                total += self.ingest_documents(docs)
        return total

    def retrieve(
        self,
        query: str,
        k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> RAGResult:
        """
        Run semantic search and build LLM-ready context.

        Args:
            query: Natural-language question.
            k: Maximum chunks to retrieve.
            filter_metadata: Metadata equality filter (e.g. ``{"region": "Ontario"}``).

        Returns:
            ``RAGResult`` with chunks, scores, and concatenated ``context_text``.
        """
        settings = get_settings()
        pairs = self._store.similarity_search(
            query,
            self._embeddings,
            k=k,
            filter_metadata=filter_metadata,
        )

        chunks: list[RetrievedChunk] = []
        for doc, score in pairs:
            chunks.append(
                RetrievedChunk(
                    content=doc.page_content,
                    score=round(float(score), 4),
                    source=doc.metadata.get("source", "unknown"),
                    doc_type=doc.metadata.get("doc_type", ""),
                    region=doc.metadata.get("region", ""),
                    page=doc.metadata.get("page"),
                )
            )

        top_score = chunks[0].score if chunks else 0.0
        self._metrics.record_retrieval(
            settings.qdrant_collection,
            len(chunks),
            top_score,
        )

        context_text = "\n\n---\n\n".join(
            f"[{c.source}] (score={c.score})\n{c.content}" for c in chunks
        )

        return RAGResult(query=query, chunks=chunks, context_text=context_text)
