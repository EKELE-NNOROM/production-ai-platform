"""Pytest fixtures — isolated Chroma + in-memory audit for fast CI."""

import pytest
from httpx import ASGITransport, AsyncClient

from enterprise_ai_platform.config import get_settings
from enterprise_ai_platform.main import create_app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(tmp_path, monkeypatch):
    """HTTP client against FastAPI app with temp data dirs."""
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "chroma")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("SQLITE_URL", f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("FEATURE_STORE_PATH", str(tmp_path / "features"))
    monkeypatch.setenv("MODEL_REGISTRY_PATH", str(tmp_path / "registry"))

    get_settings.cache_clear()

    # Seed minimal data
    import pandas as pd

    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    pd.DataFrame(
        [
            {
                "entity_id": "ON-1",
                "region": "Ontario",
                "event_date": "2025-05-18",
                "denial_rate_7d": 0.12,
                "coverage_valid_rate": 0.88,
                "ohip_validation_latency_p95": 8.0,
                "avg_days_since_fill": 40,
                "region_ontario": 1.0,
            }
        ]
    ).to_parquet(feat_dir / "store_refill_features.parquet")

    ops = tmp_path / "operational"
    ops.mkdir()
    pd.DataFrame(
        [
            {
                "date": "2025-05-15",
                "region": "Ontario",
                "eligibility_rate": 0.87,
                "denial_rate": 0.13,
                "denial_reason": "D-02",
                "incident_flag": 1,
            }
        ]
    ).to_csv(ops / "refill_metrics.csv", index=False)

    monkeypatch.setattr(
        "enterprise_ai_platform.config.Settings.data_dir",
        property(lambda self: tmp_path),
    )

    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    get_settings.cache_clear()
