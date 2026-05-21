"""
Prometheus metrics for LLMOps and platform SLOs (BRD §6.4).

Exposes counters and histograms scraped at ``GET /metrics``. Grafana alert rules
can target:

- ``ai_request_duration_seconds`` — response latency SLO (< 3s)
- ``ai_tokens_total`` — cost and usage by model
- ``rag_retrieval_top_score`` — retrieval quality proxy
- ``ai_errors_total`` — failures by component
"""

from prometheus_client import Counter, Histogram, Info

# Histogram: end-to-end latency per API route and agent workflow type.
REQUEST_LATENCY = Histogram(
    "ai_request_duration_seconds",
    "End-to-end AI request latency",
    ["endpoint", "workflow"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0),
)

# Counter: approximate token usage split into prompt vs completion for chargeback.
TOKENS_USED = Counter(
    "ai_tokens_total",
    "Approximate tokens consumed (prompt + completion)",
    ["model", "direction"],
)

# Counter: how many document chunks retrieval returned (RAG throughput).
RETRIEVAL_HITS = Counter(
    "rag_retrieval_documents_total",
    "Documents returned from vector search",
    ["collection"],
)

# Histogram: best cosine/relevance score per query — low scores may indicate bad retrieval.
RETRIEVAL_SCORE = Histogram(
    "rag_retrieval_top_score",
    "Best similarity score from retrieval",
    ["collection"],
    buckets=(0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

# Counter: handled exceptions grouped by subsystem (orchestrator, safety, etc.).
ERRORS = Counter(
    "ai_errors_total",
    "Handled errors by component",
    ["component", "error_type"],
)

# Histogram: sklearn/real-time inference latency for MLOps dashboards.
INFERENCE_LATENCY = Histogram(
    "ml_inference_duration_seconds",
    "Batch or real-time model inference latency",
    ["model_name", "mode"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0),
)

# Info: static build metadata attached once at startup.
PLATFORM_INFO = Info("ai_platform", "Build and environment metadata")


class MetricsCollector:
    """
    Facade over Prometheus metric primitives.

    Business code calls these methods instead of importing ``Counter``/``Histogram``
    directly, keeping metric names consistent and easing unit tests (mock this class).
    """

    def record_request(self, endpoint: str, workflow: str, duration_sec: float) -> None:
        """
        Record wall-clock time for a completed AI request.

        Args:
            endpoint: HTTP path or logical route (e.g. ``/v1/agent/query``).
            workflow: Agent intent label (``operational``, ``knowledge``, ``general``).
            duration_sec: Elapsed seconds from request start to response ready.
        """
        REQUEST_LATENCY.labels(endpoint=endpoint, workflow=workflow).observe(duration_sec)

    def record_tokens(self, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        """
        Increment token counters for LLM cost tracking.

        Args:
            model: Model identifier (``gpt-4o-mini`` or ``mock-grounded-llm``).
            prompt_tokens: Estimated input tokens.
            completion_tokens: Estimated output tokens.
        """
        TOKENS_USED.labels(model=model, direction="prompt").inc(prompt_tokens)
        TOKENS_USED.labels(model=model, direction="completion").inc(completion_tokens)

    def record_retrieval(self, collection: str, doc_count: int, top_score: float) -> None:
        """
        Observe RAG retrieval volume and best match score.

        Args:
            collection: Vector collection name.
            doc_count: Number of chunks returned (may be 0).
            top_score: Highest relevance score in the result set.
        """
        RETRIEVAL_HITS.labels(collection=collection).inc(doc_count)
        if doc_count > 0:
            RETRIEVAL_SCORE.labels(collection=collection).observe(top_score)

    def record_error(self, component: str, error_type: str) -> None:
        """
        Count a handled failure for alerting.

        Args:
            component: Subsystem name (``safety``, ``orchestrator``, etc.).
            error_type: Exception class name or error code.
        """
        ERRORS.labels(component=component, error_type=error_type).inc()

    def record_inference(self, model_name: str, mode: str, duration_sec: float) -> None:
        """
        Record ML inference latency.

        Args:
            model_name: Registered model name in the model registry.
            mode: ``realtime`` or ``batch``.
            duration_sec: Time spent in ``predict()`` including model load.
        """
        INFERENCE_LATENCY.labels(model_name=model_name, mode=mode).observe(duration_sec)

    def set_build_info(self, version: str, env: str) -> None:
        """
        Publish static platform metadata once at startup.

        Args:
            version: Application version string from ``__version__``.
            env: ``APP_ENV`` value (development, staging, production).
        """
        PLATFORM_INFO.info({"version": version, "environment": env})
