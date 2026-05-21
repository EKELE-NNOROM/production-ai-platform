#!/usr/bin/env python3
"""
Ingest enterprise documents into the vector index (BRD §6.1).

Reads all ``.md`` files from ``data/documents/``, chunks them, embeds with
sentence-transformers, and upserts into Chroma or Qdrant (per ``VECTOR_STORE_BACKEND``).

Run after ``seed_data.py`` and before starting the API::

    python scripts/ingest_documents.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprise_ai_platform.config import get_settings
from enterprise_ai_platform.rag.pipeline import RAGPipeline


def main() -> None:
    """
    Ingest each markdown document with region/doc_type metadata.

    Ontario-specific filenames get ``region=Ontario`` for filtered retrieval.
    """
    settings = get_settings()
    docs_dir = settings.data_dir / "documents"
    if not docs_dir.exists():
        print(f"No documents directory at {docs_dir}")
        return

    pipeline = RAGPipeline()
    total = 0
    for path in sorted(docs_dir.glob("*.md")):
        region = "Ontario" if "ontario" in path.name.lower() else ""
        meta = {"region": region, "doc_type": "policy" if "policy" in path.name else "ops"}
        docs = pipeline.load_text_file(path, meta)
        total += pipeline.ingest_documents(docs)
        print(f"Ingested {path.name}")

    print(f"Total chunks indexed: {total}")


if __name__ == "__main__":
    main()
