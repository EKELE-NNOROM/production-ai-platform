# Architecture overview

High-level component map for the Enterprise AI Platform.

```mermaid
flowchart TB
    subgraph Client
        U[User / curl / Swagger UI]
    end

    subgraph API["api/routes.py"]
        LOGIN["POST /auth/login"]
        QUERY["POST /v1/agent/query"]
        RAG["POST /v1/rag/search"]
        ML["POST /v1/ml/infer"]
    end

    subgraph Gov["governance/"]
        AUTH[auth.py<br/>JWT + RBAC]
        SAFE[safety.py<br/>PII + injection]
        AUD[audit.py<br/>SQLite log]
    end

    subgraph Orch["orchestration/"]
        AGENT[agent.py<br/>LangGraph]
        TOOLS[tools.py<br/>RAG, features, ops, ML]
    end

    subgraph Data["Data layer"]
        RAGP[rag/pipeline.py]
        VEC[rag/vector_store.py]
        FS[ml/feature_store.py]
        OPS[(operational CSV)]
        INF[ml/inference.py]
    end

    subgraph LLM["llm/provider.py"]
        OAI[OpenAI API]
        MOCK[Mock answer]
    end

    U --> LOGIN --> AUTH
    U --> QUERY --> AUTH --> SAFE --> AGENT
    AGENT --> TOOLS
    TOOLS --> RAGP --> VEC
    TOOLS --> FS
    TOOLS --> OPS
    TOOLS --> INF
    AGENT --> LLM
    QUERY --> AUD
    LLM --> OAI
    LLM --> MOCK
```

**Agent query detail:** [agent-query-sequence.md](agent-query-sequence.md)
