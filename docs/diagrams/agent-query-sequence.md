# Agent query — sequence diagrams

Example: *"Why did refill eligibility drop in Ontario last week?"*

The flow is split into **four phases** so each diagram stays easy to read. For a single combined view, see [Full sequence (all phases)](#full-sequence-all-phases) at the bottom.

---

## Phase 1 — Login

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as api/routes.py
    participant Auth as governance/auth.py

    User->>API: POST /auth/login
    API->>Auth: authenticate(username, password)
    Auth-->>API: User + role
    API->>Auth: create_access_token(user)
    Auth-->>API: JWT
    API-->>User: access_token
```

---

## Phase 2 — Request gate (auth + safety)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as api/routes.py
    participant Auth as governance/auth.py
    participant Safety as governance/safety.py

    User->>API: POST /v1/agent/query + Bearer JWT
    API->>Auth: require_permission("agents:run")
    Auth-->>API: User (operator/admin)

    API->>Safety: check_user_input(query)
    alt prompt injection detected
        Safety-->>API: blocked
        API-->>User: HTTP 400
    else allowed
        Safety-->>API: sanitized query
    end
```

---

## Phase 3 — LangGraph agent (tools)

```mermaid
sequenceDiagram
    autonumber
    participant API as api/routes.py
    participant Agent as orchestration/agent.py
    participant Tools as orchestration/tools.py
    participant RAG as rag/pipeline.py
    participant FS as ml/feature_store.py
    participant Ops as operational CSV
    participant ML as ml/inference.py

    API->>Agent: run(query, region)

    Note over Agent: Node 1 — classify
    Agent->>Agent: intent = operational
    Agent->>Agent: region = Ontario

    Note over Agent: Node 2 — gather_tools
    Agent->>Tools: search_knowledge(query)
    Tools->>RAG: retrieve(query, region)
    RAG-->>Tools: chunks + scores
    Tools-->>Agent: JSON (rag)

    Agent->>Tools: get_feature_metrics(Ontario)
    Tools->>FS: get_aggregate_by_region()
    FS-->>Tools: metrics JSON
    Tools-->>Agent: JSON (features)

    Agent->>Tools: get_operational_metrics(Ontario)
    Tools->>Ops: query_refill_trend()
    Ops-->>Tools: eligibility trends
    Tools-->>Agent: JSON (ops)

    Agent->>Tools: run_ml_risk_score(Ontario)
    Tools->>ML: predict(refill_eligibility_risk)
    ML-->>Tools: prediction JSON
    Tools-->>Agent: JSON (ml)
```

---

## Phase 4 — LLM answer + audit

```mermaid
sequenceDiagram
    autonumber
    participant API as api/routes.py
    participant Agent as orchestration/agent.py
    participant LLM as llm/provider.py
    participant Audit as governance/audit.py
    actor User

    Note over Agent: Node 3 — generate_answer
    Agent->>Agent: merge RAG + tool JSON into context
    Agent->>LLM: generate(query, context)
    alt OPENAI_API_KEY set
        LLM->>LLM: ChatOpenAI.ainvoke()
    else no API key
        LLM->>LLM: mock grounded template
    end
    LLM-->>Agent: answer text

    Agent-->>API: AgentResponse

    API->>Audit: log(agent.query, tools, latency)
    API-->>User: JSON answer + citations
```

---

## Full sequence (all phases)

> **Tip:** Paste this block into [mermaid.live](https://mermaid.live) and use zoom/fit for a large view.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as routes
    participant Auth as auth
    participant Safety as safety
    participant Agent as agent
    participant Tools as tools
    participant RAG as RAG
    participant FS as features
    participant Ops as CSV
    participant ML as ML
    participant LLM as LLM
    participant Audit as audit

    rect rgb(240, 248, 255)
        Note over User,Auth: Phase 1 — Login
        User->>API: POST /auth/login
        API->>Auth: authenticate()
        Auth-->>User: JWT
    end

    rect rgb(255, 248, 240)
        Note over User,Safety: Phase 2 — Gate
        User->>API: POST /v1/agent/query
        API->>Auth: permission check
        API->>Safety: check_user_input()
        Safety-->>API: OK
    end

    rect rgb(240, 255, 240)
        Note over Agent,ML: Phase 3 — Tools
        API->>Agent: run()
        Agent->>Tools: RAG + features + ops + ML
        Tools->>RAG: retrieve
        Tools->>FS: aggregates
        Tools->>Ops: trends
        Tools->>ML: predict
    end

    rect rgb(248, 240, 255)
        Note over Agent,User: Phase 4 — Answer
        Agent->>LLM: generate()
        LLM-->>Agent: answer
        Agent-->>API: response
        API->>Audit: log
        API-->>User: JSON
    end
```

---

## Code map (same flow as text)

| Step | File | Function |
|------|------|----------|
| Login | `api/routes.py` | `login()` |
| Permission | `governance/auth.py` | `require_permission()` |
| Safety | `governance/safety.py` | `check_user_input()` |
| Orchestration | `orchestration/agent.py` | `run()` → LangGraph |
| Tools | `orchestration/tools.py` | `search_knowledge`, etc. |
| LLM | `llm/provider.py` | `generate()` |
| Audit | `governance/audit.py` | `log()` |

See [END_TO_END_FLOW.md](../END_TO_END_FLOW.md) §3 for detailed prose.
