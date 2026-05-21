"""
Pydantic request/response models for the HTTP API.

These models drive OpenAPI documentation at ``/docs`` and validate JSON bodies
on every endpoint.
"""

from typing import Any

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    """Credentials for ``POST /auth/login``."""

    username: str
    password: str


class QueryRequest(BaseModel):
    """
    Natural-language question from business users.

    Attributes:
        query: Main question text (3–4000 characters).
        region: Optional geographic filter for tools and RAG.
        conversation_id: Reserved for future multi-turn session tracking.
    """

    query: str = Field(..., min_length=3, max_length=4000, examples=[
        "Why did refill eligibility drop in Ontario last week?",
    ])
    region: str | None = Field(default=None, description="Optional region filter")
    conversation_id: str | None = None


class Citation(BaseModel):
    """
    A document source cited in an agent answer.

    Attributes:
        source: Filename or document id from RAG metadata.
        score: Retrieval relevance score.
        region: Region tag on the chunk, if any.
    """

    source: str | None = None
    score: float | None = None
    region: str | None = None


class QueryResponse(BaseModel):
    """
    Response from ``POST /v1/agent/query``.

    Attributes:
        answer: Grounded natural-language response.
        citations: Sources used from RAG retrieval.
        tools_used: Explainability list (rag_search, feature_store, etc.).
        model: LLM model identifier.
        latency_ms: Server-side processing time.
        workflow: Classified intent (operational / knowledge / general).
    """

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    model: str = ""
    latency_ms: float = 0
    workflow: str = ""


class RAGSearchRequest(BaseModel):
    """
    Direct vector search without running the full agent.

    Attributes:
        query: Search text.
        k: Number of chunks to return (1–20).
        region: Optional metadata filter.
    """

    query: str
    k: int = Field(default=5, ge=1, le=20)
    region: str | None = None


class RAGSearchResponse(BaseModel):
    """
    Raw retrieval results for debugging or custom UIs.

    Attributes:
        query: Echo of the search query.
        chunks: Serialized ``RetrievedChunk`` dicts.
        context_preview: Truncated text block as sent to an LLM.
    """

    query: str
    chunks: list[dict[str, Any]]
    context_preview: str


class InferenceAPIRequest(BaseModel):
    """
    ML inference request for ``POST /v1/ml/infer``.

    Attributes:
        model_name: Production model name in the registry.
        records: Batch of feature dictionaries, one per prediction row.
    """

    model_name: str
    records: list[dict[str, Any]]


class InferenceAPIResponse(BaseModel):
    """
    ML inference response returned to API clients.

    Attributes:
        model_name: Model that served the request.
        model_version: Registry version (e.g. ``v1``).
        predictions: Scores or class labels per input row.
        latency_ms: Inference wall time in milliseconds.
    """

    model_name: str
    model_version: str
    predictions: list[float | int]
    latency_ms: float
