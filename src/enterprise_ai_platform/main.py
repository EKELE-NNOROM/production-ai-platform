"""
Application entrypoint — wires FastAPI, lifespan, and shared platform services.

Startup sequence:
  1. ``configure_logging()`` — structlog JSON or console
  2. ``AuditLogger.init_db()`` — SQLite audit tables
  3. Register singletons on ``app.state`` (dependency injection without a DI framework)
  4. Mount routes from ``api.routes`` and CORS middleware

Run locally::

    uvicorn enterprise_ai_platform.main:app --reload

Or::

    enterprise-ai
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from enterprise_ai_platform import __version__
from enterprise_ai_platform.api.routes import router
from enterprise_ai_platform.config import get_settings
from enterprise_ai_platform.governance.audit import AuditLogger
from enterprise_ai_platform.governance.auth import AuthService
from enterprise_ai_platform.governance.safety import SafetyGuard
from enterprise_ai_platform.logging_setup import configure_logging, get_logger
from enterprise_ai_platform.ml.inference import InferenceService
from enterprise_ai_platform.ml.registry import ModelRegistry
from enterprise_ai_platform.monitoring.metrics import MetricsCollector
from enterprise_ai_platform.orchestration.agent import AgentOrchestrator
from enterprise_ai_platform.rag.pipeline import RAGPipeline

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan: initialize resources on startup, log on shutdown.

    Services attached to ``app.state`` are retrieved in route handlers via
    ``request.app.state.<name>``.

    Yields:
        Control back to FastAPI while the server is running.
    """
    settings = get_settings()
    configure_logging()
    logger.info("platform_starting", env=settings.app_env, version=__version__)

    audit = AuditLogger()
    await audit.init_db()

    metrics = MetricsCollector()
    metrics.set_build_info(__version__, settings.app_env)

    app.state.settings = settings
    app.state.auth = AuthService()
    app.state.audit = audit
    app.state.safety = SafetyGuard()
    app.state.metrics = metrics
    app.state.rag = RAGPipeline(metrics=metrics)
    app.state.registry = ModelRegistry()
    app.state.inference = InferenceService(registry=app.state.registry, metrics=metrics)
    app.state.orchestrator = AgentOrchestrator(
        rag=app.state.rag,
        llm=None,
        metrics=metrics,
    )

    yield
    logger.info("platform_shutdown")


def create_app() -> FastAPI:
    """
    Application factory — used by uvicorn and tests.

    Returns:
        Configured ``FastAPI`` instance with router and middleware.
    """
    settings = get_settings()
    app = FastAPI(
        title="Enterprise AI Knowledge & Decision Assistant",
        description=(
            "Production-grade RAG, agentic workflows, feature store, MLOps, "
            "and AI governance — see brd.md for requirements."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.app_env == "development" else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


# Module-level app for uvicorn: ``uvicorn enterprise_ai_platform.main:app``
app = create_app()


def run() -> None:
    """
    CLI entry point registered as console script ``enterprise-ai``.

    Reads ``API_HOST`` and ``API_PORT`` from settings; enables reload in development.
    """
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "enterprise_ai_platform.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.app_env == "development",
    )


if __name__ == "__main__":
    run()
