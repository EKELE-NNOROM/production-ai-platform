FROM python:3.11-slim

WORKDIR /app

# System deps for sentence-transformers / healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY scripts ./scripts

RUN pip install --no-cache-dir -e ".[dev]" \
    && python scripts/seed_data.py \
    && python scripts/ingest_documents.py

EXPOSE 8000

CMD ["uvicorn", "enterprise_ai_platform.main:app", "--host", "0.0.0.0", "--port", "8000"]
