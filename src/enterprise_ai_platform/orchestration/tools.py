"""
Agent tools — data access layer for the LangGraph workflow (BRD §6.2).

Each method returns a JSON string consumed by the LLM in the ``generate`` node.
Tools are intentionally side-effect free (read-only) except ML inference scoring.
"""

import json
from typing import Any

import pandas as pd

from enterprise_ai_platform.ml.feature_store import FeatureStore
from enterprise_ai_platform.rag.pipeline import RAGPipeline


class OperationalMetricsDB:
    """
    Lightweight stand-in for a warehouse table (BigQuery / Snowflake).

    Reads daily refill KPIs from ``data/operational/refill_metrics.csv`` seeded by
    ``scripts/seed_data.py``. Powers operational questions about eligibility trends.
    """

    def __init__(self, csv_path: str | None = None) -> None:
        """
        Load operational metrics CSV into memory.

        Args:
            csv_path: Override path; defaults to ``data/operational/refill_metrics.csv``.
        """
        from enterprise_ai_platform.config import get_settings

        settings = get_settings()
        path = csv_path or str(settings.data_dir / "operational" / "refill_metrics.csv")
        self._df = pd.read_csv(path) if pd.io.common.file_exists(path) else pd.DataFrame()

    def query_refill_trend(self, region: str, weeks: int = 2) -> dict[str, Any]:
        """
        Aggregate recent refill eligibility metrics for a region.

        Args:
            region: Case-insensitive region name (e.g. ``Ontario``).
            weeks: Lookback window in weeks (converted to ~7 rows per week).

        Returns:
            Dict with avg eligibility/denial rates, incident count, top denial reasons;
            or an error/message dict if no data.
        """
        if self._df.empty:
            return {"error": "no operational data loaded"}
        df = self._df[self._df["region"].str.lower() == region.lower()].tail(weeks * 7)
        if df.empty:
            return {"region": region, "message": "No rows for region"}
        return {
            "region": region,
            "avg_eligibility_rate": round(df["eligibility_rate"].mean(), 4),
            "avg_denial_rate": round(df["denial_rate"].mean(), 4),
            "incident_count": int(df["incident_flag"].sum()),
            "top_denial_reasons": df["denial_reason"].value_counts().head(3).to_dict(),
            "weeks_analyzed": weeks,
        }


class AgentToolkit:
    """
    Facade grouping all tools the LangGraph agent can call.

    Initialized once per ``AgentOrchestrator`` with shared RAG and feature store instances.
    """

    def __init__(self, rag: RAGPipeline, features: FeatureStore) -> None:
        """
        Args:
            rag: Shared RAG pipeline for document retrieval.
            features: Shared feature store for ML features.
        """
        self.rag = rag
        self.features = features
        self.ops_db = OperationalMetricsDB()

    def search_knowledge(self, query: str, region: str | None = None) -> str:
        """
        Semantic search over enterprise documents (RAG tool).

        Args:
            query: User question or search phrase.
            region: Optional metadata filter applied at retrieval.

        Returns:
            JSON string with ``chunks`` list and ``context_preview`` (truncated).
        """
        filter_meta = {"region": region} if region else None
        result = self.rag.retrieve(query, k=4, filter_metadata=filter_meta)
        return json.dumps(
            {
                "chunks": [c.model_dump() for c in result.chunks],
                "context_preview": result.context_text[:2000],
            },
            default=str,
        )

    def get_feature_metrics(self, region: str) -> str:
        """
        Regional feature store rollup (Feast-style aggregates).

        Args:
            region: Geographic region for filtering.

        Returns:
            JSON string from ``FeatureStore.get_aggregate_by_region``.
        """
        agg = self.features.get_aggregate_by_region("store_refill_features", region)
        return json.dumps(agg, default=str)

    def get_operational_metrics(self, region: str) -> str:
        """
        SQL-like operational KPIs from the CSV warehouse stub.

        Args:
            region: Region to analyze.

        Returns:
            JSON string with eligibility/denial trends and incidents.
        """
        return json.dumps(self.ops_db.query_refill_trend(region), default=str)

    def run_ml_risk_score(self, region: str) -> str:
        """
        Score eligibility risk using the production sklearn model.

        Builds one feature row from regional aggregates and calls ``InferenceService``.

        Args:
            region: Region used for feature lookup and ``region_ontario`` flag.

        Returns:
            JSON prediction response or ``{"error": "..."}`` on failure.
        """
        from enterprise_ai_platform.ml.inference import InferenceRequest, InferenceService

        agg = self.features.get_aggregate_by_region("store_refill_features", region)
        if not agg or not agg.get("metrics"):
            return json.dumps({"error": "no features for region"})
        record = {**agg["metrics"], "region_ontario": 1.0 if region.lower() == "ontario" else 0.0}
        try:
            resp = InferenceService().predict(
                InferenceRequest(model_name="refill_eligibility_risk", records=[record])
            )
            return json.dumps(resp.model_dump())
        except Exception as exc:
            return json.dumps({"error": str(exc)})
