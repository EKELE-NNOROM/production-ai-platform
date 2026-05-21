#!/usr/bin/env python3
"""
Seed demo data for local development and CI.

Creates three artifacts under ``data/``:

1. ``operational/refill_metrics.csv`` — daily eligibility KPIs (Ontario dip in week 20)
2. ``feature_store/store_refill_features.parquet`` — ML features per region
3. ``model_registry/`` — trained ``refill_eligibility_risk`` model promoted to production

Run before first API start::

    python scripts/seed_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from enterprise_ai_platform.config import get_settings
from enterprise_ai_platform.ml.registry import ModelRegistry, ModelStage


def seed_operational_metrics(data_dir: Path) -> None:
    """
    Write synthetic daily refill metrics CSV.

    Simulates the Ontario eligibility drop described in ``incident_2025_w20.md``
    so agent questions about "last week" return realistic trends.

    Args:
        data_dir: Repository ``data/`` root.
    """
    ops_dir = data_dir / "operational"
    ops_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-05-01", periods=21, freq="D")
    rows = []
    for d in dates:
        base_elig = 0.912 if d.day < 12 else (0.874 if d.day < 19 else 0.908)
        rows.append(
            {
                "date": d.date().isoformat(),
                "region": "Ontario",
                "eligibility_rate": base_elig + rng.normal(0, 0.005),
                "denial_rate": 1 - base_elig + rng.normal(0, 0.005),
                "denial_reason": "D-02" if d.day < 19 else "D-01",
                "incident_flag": 1 if 12 <= d.day <= 18 else 0,
            }
        )
        rows.append(
            {
                "date": d.date().isoformat(),
                "region": "Quebec",
                "eligibility_rate": 0.90 + rng.normal(0, 0.004),
                "denial_rate": 0.10 + rng.normal(0, 0.004),
                "denial_reason": "D-01",
                "incident_flag": 0,
            }
        )

    pd.DataFrame(rows).to_csv(ops_dir / "refill_metrics.csv", index=False)
    print(f"Wrote {ops_dir / 'refill_metrics.csv'}")


def seed_feature_store(data_dir: Path) -> None:
    """
    Write parquet feature view used by FeatureStore and ML inference.

    Args:
        data_dir: Repository ``data/`` root.
    """
    fs_dir = data_dir / "feature_store"
    fs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(
        [
            {
                "entity_id": "ON-CLUSTER-1",
                "store_id": "ON-CLUSTER-1",
                "region": "Ontario",
                "event_date": "2025-05-18",
                "avg_days_since_fill": 42.1,
                "coverage_valid_rate": 0.88,
                "ohip_validation_latency_p95": 8.2,
                "denial_rate_7d": 0.126,
                "region_ontario": 1.0,
            },
            {
                "entity_id": "QC-CLUSTER-1",
                "store_id": "QC-CLUSTER-1",
                "region": "Quebec",
                "event_date": "2025-05-18",
                "avg_days_since_fill": 38.0,
                "coverage_valid_rate": 0.94,
                "ohip_validation_latency_p95": 1.8,
                "denial_rate_7d": 0.098,
                "region_ontario": 0.0,
            },
        ]
    )
    path = fs_dir / "store_refill_features.parquet"
    df.to_parquet(path, index=False)
    print(f"Wrote {path}")


def train_and_register_model(data_dir: Path) -> None:
    """
    Train a sklearn classifier on synthetic data and register it as production.

    The model predicts elevated denial risk (binary) from operational features.
    Artifact is copied into the registry and promoted to ``PRODUCTION``.

    Args:
        data_dir: Repository ``data/`` root.
    """
    rng = np.random.default_rng(0)
    n = 500
    X = pd.DataFrame(
        {
            "avg_days_since_fill": rng.uniform(10, 90, n),
            "coverage_valid_rate": rng.uniform(0.7, 1.0, n),
            "ohip_validation_latency_p95": rng.uniform(0.5, 12, n),
            "denial_rate_7d": rng.uniform(0.02, 0.25, n),
            "region_ontario": rng.integers(0, 2, n),
        }
    )
    y = (X["denial_rate_7d"] > 0.11).astype(int)

    model = GradientBoostingClassifier(n_estimators=50, max_depth=3)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    model.fit(X_train, y_train)
    accuracy = float(model.score(X_test, y_test))

    registry_dir = data_dir / "model_registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    artifact = registry_dir / "refill_eligibility_risk_v1.joblib"
    joblib.dump(model, artifact)

    registry = ModelRegistry()
    registry.register(
        "refill_eligibility_risk",
        "v1",
        artifact,
        metrics={"accuracy": accuracy},
    )
    registry.promote("refill_eligibility_risk", "v1", ModelStage.PRODUCTION)
    print(f"Registered model accuracy={accuracy:.3f}")


def main() -> None:
    """Run all seed steps in order."""
    settings = get_settings()
    data_dir = settings.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    seed_operational_metrics(data_dir)
    seed_feature_store(data_dir)
    train_and_register_model(data_dir)
    print("Seed complete.")


if __name__ == "__main__":
    main()
