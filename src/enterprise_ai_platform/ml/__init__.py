"""MLOps: feature store, model registry, inference (BRD §6.3)."""

from enterprise_ai_platform.ml.feature_store import FeatureStore
from enterprise_ai_platform.ml.inference import InferenceService
from enterprise_ai_platform.ml.registry import ModelRegistry

__all__ = ["FeatureStore", "InferenceService", "ModelRegistry"]
