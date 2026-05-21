"""
Feast-inspired feature store (BRD §9) using parquet offline store.

Serves pre-computed ML features to the agent and inference pipeline. Production would
use Feast with BigQuery/Snowflake; this module mirrors ``get_online_features`` patterns.
"""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from enterprise_ai_platform.config import get_settings
from enterprise_ai_platform.logging_setup import get_logger

logger = get_logger(__name__)


class FeatureVector(BaseModel):
    """
    Feature values for one entity at a point in time.

    Attributes:
        entity_id: Store cluster or customer id.
        event_date: As-of date for the feature row.
        features: Column name → value map (numeric features for ML).
    """

    entity_id: str
    event_date: date
    features: dict[str, float | int | str] = Field(default_factory=dict)


class FeatureStore:
    """
    Reads ML features from parquet files under ``FEATURE_STORE_PATH``.

    File layout: ``{feature_view}.parquet`` (e.g. ``store_refill_features.parquet``).
    """

    def __init__(self) -> None:
        """Ensure the feature store directory exists."""
        settings = get_settings()
        self._base = Path(settings.feature_store_path)
        self._base.mkdir(parents=True, exist_ok=True)

    def _load_view(self, feature_view: str) -> pd.DataFrame:
        """
        Load one feature view parquet into a DataFrame.

        Args:
            feature_view: Stem filename without extension.

        Returns:
            DataFrame or empty frame if file missing.
        """
        path = self._base / f"{feature_view}.parquet"
        if not path.exists():
            logger.warning("feature_view_missing", view=feature_view, path=str(path))
            return pd.DataFrame()
        return pd.read_parquet(path)

    def get_online_features(
        self,
        feature_view: str,
        entity_ids: list[str],
        *,
        region: str | None = None,
    ) -> list[FeatureVector]:
        """
        Fetch the latest feature row per entity (online serving pattern).

        Mimics Feast ``get_online_features``: for each entity id, take the most recent
        ``event_date`` row after optional region filter.

        Args:
            feature_view: Parquet file stem (e.g. ``store_refill_features``).
            entity_ids: List of entity/store ids to look up.
            region: If set, filter rows to this region before lookup.

        Returns:
            One ``FeatureVector`` per entity found; empty list if no data.
        """
        df = self._load_view(feature_view)
        if df.empty:
            return []

        if region and "region" in df.columns:
            df = df[df["region"] == region]

        results: list[FeatureVector] = []
        feature_cols = [
            c
            for c in df.columns
            if c not in {"entity_id", "event_date", "region", "store_id"}
        ]

        for eid in entity_ids:
            rows = df[df["entity_id"] == eid] if "entity_id" in df.columns else df[df["store_id"] == eid]
            if rows.empty:
                continue
            row = rows.sort_values("event_date", ascending=False).iloc[0]
            feats = {col: row[col] for col in feature_cols if pd.notna(row[col])}
            results.append(
                FeatureVector(
                    entity_id=eid,
                    event_date=pd.to_datetime(row["event_date"]).date(),
                    features=feats,
                )
            )
        return results

    def get_aggregate_by_region(self, feature_view: str, region: str) -> dict[str, Any]:
        """
        Regional rollup for operational intelligence questions.

        Computes mean of numeric features and store count — fed to the agent as JSON.

        Args:
            feature_view: Parquet view name.
            region: Region label (e.g. ``Ontario``).

        Returns:
            Dict with ``region``, ``store_count``, ``metrics``, ``latest_week``; empty if no data.
        """
        df = self._load_view(feature_view)
        if df.empty or "region" not in df.columns:
            return {}
        subset = df[df["region"] == region]
        if subset.empty:
            return {}
        numeric = subset.select_dtypes(include="number")
        return {
            "region": region,
            "store_count": len(subset),
            "metrics": numeric.mean().round(4).to_dict(),
            "latest_week": subset["event_date"].max() if "event_date" in subset else None,
        }

    def describe_schema(self) -> dict[str, list[str]]:
        """
        List column names for each parquet feature view.

        Returns:
            Map of view name → column list (for ``GET /v1/features/schema``).
        """
        schema: dict[str, list[str]] = {}
        for path in self._base.glob("*.parquet"):
            df = pd.read_parquet(path)
            schema[path.stem] = list(df.columns)
        return schema

    def export_manifest(self) -> str:
        """
        Export schema as indented JSON string.

        Returns:
            JSON manifest of all feature views and columns.
        """
        return json.dumps(self.describe_schema(), indent=2)
