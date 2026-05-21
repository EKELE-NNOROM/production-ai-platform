# End-to-End Code Flow Guide

This document explains **how a request moves through the platform** and **which files to read in order** when learning the codebase.

---

## 1. Big picture (diagram)

See **[diagrams/architecture-overview.md](diagrams/architecture-overview.md)** for the component map (Mermaid flowchart).

All diagrams: **[diagrams/README.md](diagrams/README.md)**

---

## 2. Startup flow (before any HTTP request)

**Entry:** `src/enterprise_ai_platform/main.py`

| Step | What happens | File |
|------|----------------|------|
| 1 | Uvicorn loads `main:app` | `main.py` → `create_app()` |
| 2 | FastAPI **lifespan** runs | `main.py` → `lifespan()` |
| 3 | Logging configured | `logging_setup.py` |
| 4 | Audit DB tables created | `governance/audit.py` → `init_db()` |
| 5 | Services stored on `app.state` | `main.py` (see list below) |
| 6 | Routes mounted | `api/routes.py` |

**Objects on `app.state` (shared singletons):**

| `app.state` key | Class | Role |
|-----------------|-------|------|
| `auth` | `AuthService` | Login + JWT |
| `audit` | `AuditLogger` | Compliance log |
| `safety` | `SafetyGuard` | Block bad prompts |
| `metrics` | `MetricsCollector` | Prometheus |
| `rag` | `RAGPipeline` | Vector search |
| `registry` | `ModelRegistry` | Model versions |
| `inference` | `InferenceService` | sklearn predict |
| `orchestrator` | `AgentOrchestrator` | LangGraph agent |

**One-time data setup (CLI, not automatic on API start):**

```text
python scripts/seed_data.py      → data/operational, feature_store, model_registry
python scripts/ingest_documents.py → embeds data/documents/*.md into vector DB
```

---

## 3. Main user journey: “Why did refill eligibility drop in Ontario?”

This is the **happy path** most of the platform is built for.

### Sequence diagram

The full sequence is hard to read inline — use the dedicated diagram file:

**[diagrams/agent-query-sequence.md](diagrams/agent-query-sequence.md)**

It includes four smaller phase diagrams (login → gate → tools → LLM) plus one combined view. For a large zoomable render, paste the Mermaid block into [mermaid.live](https://mermaid.live).

### Step-by-step with file + function names

1. **`api/routes.py` → `agent_query()`**  
   - Loads `safety`, `orchestrator`, `audit`, `metrics` from `request.app.state`.

2. **`governance/safety.py` → `SafetyGuard.check_user_input()`**  
   - Regex scan for prompt injection; optional PII mask.  
   - If blocked → HTTP 400, audit `status=blocked`.

3. **`orchestration/agent.py` → `AgentOrchestrator.run()`**  
   - Builds initial `AgentState` dict.  
   - Calls `await self._graph.ainvoke(initial)`.

4. **LangGraph node: `classify`** (inside `_build_graph`)  
   - `_classify_intent()` → `"operational"` if query mentions why/drop/incident.  
   - `_extract_region()` → `"Ontario"` from regex.

5. **LangGraph node: `gather_tools`**  
   - Always: `AgentToolkit.search_knowledge()` → `RAGPipeline.retrieve()`.  
   - If operational: feature rollup, ops CSV, ML risk score.

6. **`orchestration/tools.py`** (tool implementations)  
   - `search_knowledge` → `rag/pipeline.py`  
   - `get_feature_metrics` → `ml/feature_store.py`  
   - `get_operational_metrics` → reads `data/operational/refill_metrics.csv`  
   - `run_ml_risk_score` → `ml/inference.py` + production model from registry

7. **LangGraph node: `generate_answer`** (async)  
   - Merges RAG chunks + tool JSON into one `context` string.  
   - `LLMProvider.generate()` in `llm/provider.py`.  
   - OpenAI if `OPENAI_API_KEY` set; else `_generate_mock()`.

8. **Back to `api/routes.py`**  
   - Maps `AgentResponse` → `QueryResponse`.  
   - `audit.log()` with tools used and latency.  
   - Returns JSON to client.

---

## 4. RAG-only path (no agent, no LLM)

**Endpoint:** `POST /v1/rag/search`  
**Permission:** `rag:search` (analyst role)

```text
routes.rag_search()
  → RAGPipeline.retrieve(query, k, filter_metadata)
       → vector_store.similarity_search()   # Chroma or Qdrant
       → embeddings.embed_query()
  → return chunks + context_preview
```

**Ingest path (offline):**

```text
scripts/ingest_documents.py
  → RAGPipeline.load_text_file() per .md in data/documents/
  → RAGPipeline.ingest_documents()
       → RecursiveCharacterTextSplitter (chunk)
       → vector_store.add_documents() (embed + index)
```

---

## 5. ML inference path (direct API)

**Endpoint:** `POST /v1/ml/infer`  
**Permission:** `ml:infer`

```text
routes.ml_infer()
  → InferenceService.predict(InferenceRequest)
       → ModelRegistry.get_production(model_name)
       → joblib.load(.joblib artifact)
       → sklearn model.predict(DataFrame)
       → MetricsCollector.record_inference()
```

Model must exist from `scripts/seed_data.py` → `train_and_register_model()`.

---

## 6. Auth & permissions (every protected route)

```text
Authorization: Bearer <JWT>
  → routes.* uses Depends(require_permission("..."))
       → get_current_user() decodes JWT (governance/auth.py)
       → has_permission(user, permission) checks ROLE_PERMISSIONS
```

| Role | Can run agent | Can RAG search | Can ML infer | Can read audit |
|------|---------------|----------------|--------------|----------------|
| analyst | No | Yes | No | No |
| operator | Yes | Yes | Yes | No |
| admin | Yes | Yes | Yes | Yes |

---

## 7. Recommended reading order (≈ 45 min)

Read in this order the **first time** you explore the repo:

| Order | File | Why |
|-------|------|-----|
| 1 | `docs/END_TO_END_FLOW.md` | This guide |
| 2 | `main.py` | Wiring + lifespan |
| 3 | `api/routes.py` | All HTTP entry points |
| 4 | `orchestration/agent.py` | Core business logic (graph) |
| 5 | `orchestration/tools.py` | What data the agent fetches |
| 6 | `rag/pipeline.py` | How documents become answers |
| 7 | `llm/provider.py` | How context becomes text |
| 8 | `governance/safety.py` + `auth.py` | Security gates |
| 9 | `scripts/seed_data.py` | Demo data story |
| 10 | `config.py` | All env toggles |

Then drill into: `vector_store.py`, `feature_store.py`, `inference.py`, `registry.py`, `audit.py`, `metrics.py`.

---

## 8. Trace it yourself (hands-on)

### A. Run the API with logs

```powershell
cd c:\Users\Owner\OneDrive\Documents\GitHubProjects2026\production-ai-platform
.\.venv\Scripts\python scripts\seed_data.py
.\.venv\Scripts\python scripts\ingest_documents.py
.\.venv\Scripts\uvicorn enterprise_ai_platform.main:app --reload --port 8000
```

Open http://localhost:8000/docs and execute **login** then **agent query**. Watch the terminal for structlog lines (`audit_event`, `rag_ingest_complete`, `inference_complete`, etc.).

### B. Set breakpoints (debugger)

Good breakpoint locations:

| Breakpoint | You'll see |
|------------|------------|
| `routes.py` → `agent_query` | Request body + user |
| `safety.py` → `check_user_input` | Allow/block decision |
| `agent.py` → `gather_tools` | Which tools run |
| `tools.py` → `search_knowledge` | RAG JSON |
| `provider.py` → `generate` | Final LLM call |
| `audit.py` → `log` | What gets persisted |

### C. Direct RAG test (skip agent)

```http
POST /v1/rag/search
{"query": "refill eligibility Ontario", "k": 3, "region": "Ontario"}
```

Confirms vector index without LangGraph or LLM.

---

## 9. Data dependencies (what must exist)

```text
data/
├── documents/*.md          ← ingest_documents.py → vector store
├── operational/refill_metrics.csv  ← seed_data.py → ops tool
├── feature_store/*.parquet         ← seed_data.py → feature tool + ML
└── model_registry/                 ← seed_data.py → inference + ml tool
```

If any are missing, tools return empty JSON or errors — the agent still runs but answers have less grounding.

---

## 10. Configuration switches that change flow

| Env variable | Effect on flow |
|--------------|----------------|
| `OPENAI_API_KEY` | Real LLM vs mock in `llm/provider.py` |
| `VECTOR_STORE_BACKEND` | Chroma (local disk) vs Qdrant (docker) |
| `ENABLE_PROMPT_INJECTION_GUARD` | Block vs pass queries in `safety.py` |
| `ENABLE_PII_MASKING` | Mask emails/phones before agent |

See `.env.example` and `config.py`.

---

## 11. Quick reference: “who calls whom”

```text
main.lifespan
  └── creates → RAGPipeline, AgentOrchestrator, InferenceService, ...

routes.agent_query
  └── SafetyGuard.check_user_input
  └── AgentOrchestrator.run
        └── LangGraph classify
        └── LangGraph gather_tools
              └── AgentToolkit → RAGPipeline | FeatureStore | OperationalMetricsDB | InferenceService
        └── LangGraph generate_answer
              └── LLMProvider.generate
  └── AuditLogger.log

routes.rag_search
  └── RAGPipeline.retrieve

routes.ml_infer
  └── InferenceService.predict
        └── ModelRegistry.get_production
```

---

## 12. Related docs

- **Diagrams:** [diagrams/README.md](diagrams/README.md) · [agent query sequence](diagrams/agent-query-sequence.md) · [architecture](diagrams/architecture-overview.md)
- Business requirements: [brd.md](../brd.md)
- Setup & commands: [README.md](../README.md)
- Module docstrings: hover symbols in IDE or read `src/enterprise_ai_platform/**`
