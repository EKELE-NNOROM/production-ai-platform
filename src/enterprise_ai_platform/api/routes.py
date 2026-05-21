"""
HTTP API routes — external surface of the platform (BRD §9 API Layer).

Each route applies:
  - RBAC via ``require_permission``
  - Audit logging via ``AuditLogger``
  - Shared services from ``request.app.state`` (wired in ``main.lifespan``)
"""

import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from prometheus_client import generate_latest

from enterprise_ai_platform.api.schemas import (
    InferenceAPIRequest,
    InferenceAPIResponse,
    LoginRequest,
    QueryRequest,
    QueryResponse,
    RAGSearchRequest,
    RAGSearchResponse,
)
from enterprise_ai_platform.governance.audit import AuditLogger
from enterprise_ai_platform.governance.auth import AuthService, Token, User, require_permission
from enterprise_ai_platform.governance.safety import SafetyGuard
from enterprise_ai_platform.ml.inference import InferenceRequest, InferenceService
from enterprise_ai_platform.ml.registry import ModelRegistry
from enterprise_ai_platform.monitoring.metrics import MetricsCollector
from enterprise_ai_platform.orchestration.agent import AgentOrchestrator
from enterprise_ai_platform.rag.pipeline import RAGPipeline

router = APIRouter()


def _get_state(request: Request, key: str) -> Any:
    """
    Read a shared service from FastAPI application state.

    Args:
        request: Current HTTP request.
        key: Attribute name set during lifespan (e.g. ``orchestrator``).

    Returns:
        The service instance stored on ``app.state``.
    """
    return getattr(request.app.state, key)


@router.post("/auth/login", response_model=Token, tags=["Auth"])
async def login(body: LoginRequest, request: Request) -> Token:
    """
    Authenticate and return a JWT bearer token.

    Demo users are defined in ``governance.auth.DEMO_USERS``. Failed logins are audited.
    """
    auth: AuthService = _get_state(request, "auth")
    audit: AuditLogger = _get_state(request, "audit")
    user = auth.authenticate(body.username, body.password)
    if not user:
        await audit.log(body.username, "auth.login", status="denied")
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = auth.create_access_token(user)
    await audit.log(user.username, "auth.login", status="success")
    return Token(access_token=token)


@router.post("/v1/agent/query", response_model=QueryResponse, tags=["Agent"])
async def agent_query(
    body: QueryRequest,
    request: Request,
    user: Annotated[User, Depends(require_permission("agents:run"))],
) -> QueryResponse:
    """
    Primary endpoint: run the LangGraph agent with RAG and enterprise tools.

    Pipeline: safety check → orchestrator → audit log → JSON response.

    Example question: *Why did refill eligibility drop in Ontario last week?*
    """
    safety: SafetyGuard = _get_state(request, "safety")
    audit: AuditLogger = _get_state(request, "audit")
    orchestrator: AgentOrchestrator = _get_state(request, "orchestrator")
    metrics: MetricsCollector = _get_state(request, "metrics")

    check = safety.check_user_input(body.query)
    if not check.allowed:
        await audit.log(
            user.username,
            "agent.query",
            status="blocked",
            details={"reason": check.reason},
        )
        metrics.record_error("safety", "prompt_injection")
        raise HTTPException(status_code=400, detail=check.reason)

    try:
        result = await orchestrator.run(
            check.sanitized_text or body.query,
            region=body.region,
        )
    except Exception as exc:
        metrics.record_error("orchestrator", type(exc).__name__)
        await audit.log(user.username, "agent.query", status="error", details={"error": str(exc)})
        raise HTTPException(status_code=500, detail="Agent workflow failed") from exc

    await audit.log(
        user.username,
        "agent.query",
        resource="agent",
        details={
            "query": body.query[:200],
            "tools": result.tools_used,
            "workflow": result.workflow,
            "latency_ms": result.latency_ms,
        },
    )

    return QueryResponse(
        answer=result.answer,
        citations=result.citations,
        tools_used=result.tools_used,
        model=result.model,
        latency_ms=result.latency_ms,
        workflow=result.workflow,
    )


@router.post("/v1/rag/search", response_model=RAGSearchResponse, tags=["RAG"])
async def rag_search(
    body: RAGSearchRequest,
    request: Request,
    user: Annotated[User, Depends(require_permission("rag:search"))],
) -> RAGSearchResponse:
    """
    Direct semantic search — skips the agent for debugging or lightweight UIs.

    Returns ranked chunks and a context preview without calling the LLM.
    """
    rag: RAGPipeline = _get_state(request, "rag")
    audit: AuditLogger = _get_state(request, "audit")
    filter_meta = {"region": body.region} if body.region else None
    result = rag.retrieve(body.query, k=body.k, filter_metadata=filter_meta)
    await audit.log(user.username, "rag.search", details={"query": body.query[:120]})
    return RAGSearchResponse(
        query=result.query,
        chunks=[c.model_dump() for c in result.chunks],
        context_preview=result.context_text[:1500],
    )


@router.post("/v1/ml/infer", response_model=InferenceAPIResponse, tags=["ML"])
async def ml_infer(
    body: InferenceAPIRequest,
    request: Request,
    user: Annotated[User, Depends(require_permission("ml:infer"))],
) -> InferenceAPIResponse:
    """
    Score a batch of feature records using the production registry model.

    Requires a model version in ``PRODUCTION`` stage (see ``scripts/seed_data.py``).
    """
    inference: InferenceService = _get_state(request, "inference")
    audit: AuditLogger = _get_state(request, "audit")
    resp = inference.predict(
        InferenceRequest(model_name=body.model_name, records=body.records)
    )
    await audit.log(
        user.username,
        "ml.infer",
        resource=body.model_name,
        details={"batch_size": len(body.records)},
    )
    return InferenceAPIResponse(**resp.model_dump())


@router.get("/v1/ml/models", tags=["ML"])
async def list_models(
    request: Request,
    user: Annotated[User, Depends(require_permission("ml:infer"))],
) -> list[dict]:
    """
    List all models and versions in the registry (all stages).

    Returns:
        JSON list of ``ModelVersion`` dicts.
    """
    registry: ModelRegistry = _get_state(request, "registry")
    return [m.model_dump() for m in registry.list_models()]


@router.get("/v1/features/schema", tags=["Features"])
async def feature_schema(
    request: Request,
    user: Annotated[User, Depends(require_permission("features:read"))],
) -> dict:
    """
    Discover available feature views and column names.

    Returns:
        Map of parquet view name → list of column names.
    """
    from enterprise_ai_platform.ml.feature_store import FeatureStore

    return FeatureStore().describe_schema()


@router.get("/v1/audit/logs", tags=["Governance"])
async def audit_logs(
    request: Request,
    user: Annotated[User, Depends(require_permission("audit:read"))],
    limit: int = 50,
) -> list[dict]:
    """
    Return recent audit events (admin only).

    Args:
        limit: Max rows, newest first (query param, default 50).
    """
    audit: AuditLogger = _get_state(request, "audit")
    return await audit.list_recent(limit=limit)


@router.get("/health", tags=["Ops"])
async def health() -> dict:
    """
    Liveness probe for load balancers and Docker healthcheck.

    Returns:
        ``{"status": "healthy", "service": "..."}``
    """
    return {"status": "healthy", "service": "enterprise-ai-platform"}


@router.get("/metrics", tags=["Ops"])
async def metrics_endpoint() -> bytes:
    """
    Prometheus exposition format (BRD §6.4).

    Scrape this path from Prometheus/Grafana; not intended for browser use.
    """
    return generate_latest()
