# Enterprise AI Knowledge & Decision Assistant

Production-grade AI/ML platform integrating **RAG**, **LangGraph agents**, **Feature Store**, **MLOps**, **LLMOps**, and **AI governance** — aligned with [brd.md](brd.md).

---

## What This Repo Implements

| BRD Area | Implementation |
|----------|----------------|
| RAG (§6.1) | Document ingestion, embeddings, Chroma/Qdrant vector search, citations |
| LLM (§6.2) | OpenAI + mock provider, prompt orchestration, agent tool calling |
| ML Platform (§6.3) | Parquet feature store, sklearn registry, real-time inference API |
| Monitoring (§6.4) | Prometheus metrics (`/metrics`), structured logs |
| Governance (§6.5) | JWT RBAC, audit logs, PII masking, prompt-injection guard |
| CI/CD | GitHub Actions (ruff + pytest) |
| IaC | Terraform Cloud Run skeleton |

### Example query (healthcare / retail use case)

```http
POST /v1/agent/query
Authorization: Bearer <token>

{
  "query": "Why did refill eligibility drop in Ontario last week?"
}
```

The agent runs: **RAG retrieval** → **feature store metrics** → **operational SQL** → **ML risk model** → **grounded LLM answer** with citations.

### Understand the code flow

For a **step-by-step walkthrough** (diagrams, sequence charts, file reading order, debugger breakpoints):

**[docs/END_TO_END_FLOW.md](docs/END_TO_END_FLOW.md)** · Sequence diagrams: **[docs/diagrams/agent-query-sequence.md](docs/diagrams/agent-query-sequence.md)**

---

## Quick Start (Local)

### Prerequisites

- Python 3.11+
- (Optional) Docker for Qdrant + Prometheus stack

### 1. Install

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[dev]"
copy .env.example .env
```

### 2. Seed data & ingest documents

```bash
python scripts/seed_data.py
python scripts/ingest_documents.py
```

### 3. Run API

```bash
uvicorn enterprise_ai_platform.main:app --reload --port 8000
```

Open **http://localhost:8000/docs** for interactive OpenAPI.

### Demo users

| User | Password | Role |
|------|----------|------|
| `operator@enterprise.com` | `operator123` | Agent + ML infer |
| `analyst@enterprise.com` | `analyst123` | RAG search only |
| `admin@enterprise.com` | `admin123` | Full access + audit |

### 4. Example API flow

```bash
# Login
curl -X POST http://localhost:8000/auth/login ^
  -H "Content-Type: application/json" ^
  -d "{\"username\":\"operator@enterprise.com\",\"password\":\"operator123\"}"

# Agent query (use token from login)
curl -X POST http://localhost:8000/v1/agent/query ^
  -H "Authorization: Bearer YOUR_TOKEN" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"Why did refill eligibility drop in Ontario last week?\"}"
```

Set `OPENAI_API_KEY` in `.env` for live LLM responses; otherwise a **grounded mock LLM** uses retrieved context.

---

## Docker Compose

```bash
docker compose up --build
```

- API: http://localhost:8000  
- Qdrant: http://localhost:6333  
- Prometheus: http://localhost:9090  

---

## Project Structure

```text
src/enterprise_ai_platform/
├── api/              # FastAPI routes (API Gateway surface)
├── orchestration/    # LangGraph agent + tools
├── rag/              # Embeddings, vector store, retrieval
├── llm/              # OpenAI / mock LLM provider
├── ml/               # Feature store, registry, inference
├── governance/       # RBAC, audit, safety
├── monitoring/       # Prometheus metrics
├── config.py         # Central settings
└── main.py           # App entrypoint

data/
├── documents/        # Enterprise policies & runbooks
├── operational/      # CSV metrics (seeded)
├── feature_store/    # Parquet features (seeded)
└── model_registry/   # Sklearn artifacts

scripts/              # seed_data.py, ingest_documents.py
terraform/            # Cloud Run IaC skeleton
monitoring/           # prometheus.yml
tests/                # pytest integration tests
```

---

## Architecture

```text
Users / Applications
        ↓
FastAPI (api/routes.py) — RBAC + safety + audit
        ↓
AgentOrchestrator (LangGraph)
        ↓
Tools: RAG | Feature Store | Ops DB | ML Inference
        ↓
LLM Provider (OpenAI or mock)
        ↓
Chroma / Qdrant + Parquet + SQLite audit
        ↓
Prometheus /metrics + structured logs
```

---

## Tests

```bash
pytest tests/ -v
ruff check src tests
```

---

## License

MIT — demonstration / educational enterprise AI platform.
