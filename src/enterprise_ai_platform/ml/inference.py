"""
Real-time and batch inference service (BRD §6.3).

Loads the production sklearn model from the registry, runs ``predict()`` on feature
records, and records latency metrics for MLOps dashboards.
"""

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from enterprise_ai_platform.logging_setup import get_logger
from enterprise_ai_platform.ml.registry import ModelRegistry
from enterprise_ai_platform.monitoring.metrics import MetricsCollector

logger = get_logger(__name__)


class InferenceRequest(BaseModel):
    """
    Batch prediction request body.

    Attributes:
        model_name: Registered name (must have a PRODUCTION version).
        records: List of feature dicts — one dict per row to score.
    """

    model_name: str
    records: list[dict[str, Any]] = Field(
        description="Batch of feature dicts for prediction",
    )


class InferenceResponse(BaseModel):
    """
    Prediction response with model version and timing.

    Attributes:
        model_name: Echo of requested model.
        model_version: Registry version string used for scoring.
        predictions: Class labels or scores per input row.
        latency_ms: Wall-clock milliseconds for the batch.
    """

    model_name: str
    model_version: str
    predictions: list[float | int]
    latency_ms: float


class InferenceService:
    """
    Serves sklearn models from the file-based registry.

    Models are cached in memory after first load to avoid repeated disk I/O.
    """

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        """
        Args:
            registry: Model registry; creates default if omitted.
            metrics: Prometheus facade for inference latency.
        """
        self._registry = registry or ModelRegistry()
        self._metrics = metrics or MetricsCollector()
        self._cache: dict[str, Any] = {}

    def _load_model(self, name: str) -> tuple[Any, str]:
        """
        Load production model from disk, with in-process caching.

        Args:
            name: Model name in the registry.

        Returns:
            Tuple of ``(sklearn_model, version_string)``.

        Raises:
            ValueError: No production version registered.
            FileNotFoundError: Artifact directory has no ``.joblib`` file.
        """
        if name in self._cache:
            return self._cache[name]

        prod = self._registry.get_production(name)
        if prod is None:
            raise ValueError(f"No production model registered for '{name}'")

        artifact_dir = Path(prod.artifact_path)
        model_files = list(artifact_dir.glob("*.joblib"))
        if not model_files:
            raise FileNotFoundError(f"No .joblib artifact in {artifact_dir}")

        model = joblib.load(model_files[0])
        self._cache[name] = (model, prod.version)
        return model, prod.version

    def predict(self, request: InferenceRequest) -> InferenceResponse:
        """
        Run batch inference on one or more feature records.

        Aligns input columns to ``model.feature_names_in_`` when the sklearn model
        exposes training feature order.

        Args:
            request: Model name and feature records.

        Returns:
            Predictions, version, and latency.

        Raises:
            ValueError: Model not in production.
            FileNotFoundError: Missing artifact on disk.
        """
        start = time.perf_counter()
        model, version = self._load_model(request.model_name)

        df = pd.DataFrame(request.records)
        if hasattr(model, "feature_names_in_"):
            df = df[[c for c in model.feature_names_in_ if c in df.columns]]

        preds = model.predict(df)
        if isinstance(preds, np.ndarray):
            preds = preds.tolist()

        latency_ms = (time.perf_counter() - start) * 1000
        self._metrics.record_inference(request.model_name, "realtime", latency_ms / 1000)

        logger.info(
            "inference_complete",
            model=request.model_name,
            version=version,
            batch_size=len(request.records),
            latency_ms=round(latency_ms, 2),
        )

        return InferenceResponse(
            model_name=request.model_name,
            model_version=version,
            predictions=preds,
            latency_ms=round(latency_ms, 2),
        )
