"""
Model registry — versioned sklearn artifacts with stage promotion (BRD §6.3).

Lifecycle: register (staging) → promote to production → archive older versions.
Manifest persisted as ``registry.json`` under ``MODEL_REGISTRY_PATH``.
"""

import json
import shutil
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from enterprise_ai_platform.config import get_settings
from enterprise_ai_platform.logging_setup import get_logger

logger = get_logger(__name__)


class ModelStage(str, Enum):
    """
    Deployment stage for a registered model version.

    Only one version per model name should be ``PRODUCTION`` at a time.
    """

    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


class ModelVersion(BaseModel):
    """
    Metadata for one registered model artifact.

    Attributes:
        name: Logical model name (e.g. ``refill_eligibility_risk``).
        version: Semantic version string (e.g. ``v1``).
        stage: Current deployment stage.
        created_at: ISO timestamp when registered.
        metrics: Training/eval metrics (accuracy, AUC, etc.).
        artifact_path: Directory containing ``.joblib`` or model folder.
    """

    name: str
    version: str
    stage: ModelStage = ModelStage.STAGING
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metrics: dict[str, float] = Field(default_factory=dict)
    artifact_path: str = ""


class ModelRegistry:
    """
    File-based model registry (demo stand-in for MLflow or Vertex Model Registry).

    Stores version metadata in JSON and copies artifacts under ``{root}/{name}/{version}/``.
    """

    def __init__(self) -> None:
        """Load existing manifest from disk or start empty."""
        settings = get_settings()
        self._root = Path(settings.model_registry_path)
        self._root.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self._root / "registry.json"
        self._versions: dict[str, list[ModelVersion]] = self._load()

    def _load(self) -> dict[str, list[ModelVersion]]:
        """Parse ``registry.json`` into in-memory version lists."""
        if not self._manifest_path.exists():
            return {}
        data = json.loads(self._manifest_path.read_text())
        return {
            name: [ModelVersion(**v) for v in versions]
            for name, versions in data.items()
        }

    def _save(self) -> None:
        """Persist in-memory registry to ``registry.json``."""
        serializable = {
            name: [v.model_dump() for v in versions]
            for name, versions in self._versions.items()
        }
        self._manifest_path.write_text(json.dumps(serializable, indent=2))

    def register(
        self,
        name: str,
        version: str,
        artifact_src: Path,
        metrics: dict[str, float] | None = None,
    ) -> ModelVersion:
        """
        Copy an artifact to the registry and record it as STAGING.

        Args:
            name: Model name used at inference time.
            version: Version label (unique per name).
            artifact_src: Path to ``.joblib`` file or model directory.
            metrics: Optional evaluation metrics from training.

        Returns:
            New ``ModelVersion`` record.
        """
        dest_dir = self._root / name / version
        dest_dir.mkdir(parents=True, exist_ok=True)
        if artifact_src.is_file():
            shutil.copy2(artifact_src, dest_dir / artifact_src.name)
        else:
            shutil.copytree(artifact_src, dest_dir / "model", dirs_exist_ok=True)

        record = ModelVersion(
            name=name,
            version=version,
            stage=ModelStage.STAGING,
            metrics=metrics or {},
            artifact_path=str(dest_dir),
        )
        self._versions.setdefault(name, []).append(record)
        self._save()
        logger.info("model_registered", name=name, version=version)
        return record

    def promote(self, name: str, version: str, stage: ModelStage) -> ModelVersion:
        """
        Change deployment stage for a version.

        Promoting to ``PRODUCTION`` automatically archives any other production version
        of the same model name (rollback = promote an older version again).

        Args:
            name: Model name.
            version: Target version string.
            stage: New stage.

        Returns:
            Updated ``ModelVersion``.

        Raises:
            ValueError: If name/version not found.
        """
        for mv in self._versions.get(name, []):
            if mv.version == version:
                if stage == ModelStage.PRODUCTION:
                    for other in self._versions[name]:
                        if other.stage == ModelStage.PRODUCTION and other.version != version:
                            other.stage = ModelStage.ARCHIVED
                mv.stage = stage
                self._save()
                return mv
        raise ValueError(f"Model {name}@{version} not found")

    def get_production(self, name: str) -> ModelVersion | None:
        """
        Return the current production version for a model, if any.

        Args:
            name: Model name.

        Returns:
            ``ModelVersion`` in ``PRODUCTION`` stage, or ``None``.
        """
        for mv in self._versions.get(name, []):
            if mv.stage == ModelStage.PRODUCTION:
                return mv
        return None

    def list_models(self) -> list[ModelVersion]:
        """
        List all registered versions across all model names.

        Returns:
            Flat list of every ``ModelVersion`` in the registry.
        """
        return [mv for versions in self._versions.values() for mv in versions]
