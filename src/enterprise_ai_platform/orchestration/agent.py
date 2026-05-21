"""
LangGraph agent workflow — AI Orchestration Layer (BRD §6.2, §8).

State machine::

    classify → gather_tools → generate_answer → END

- **classify**: Detect intent (operational vs knowledge) and region from the query
- **gather_tools**: Call RAG, feature store, ops DB, and ML inference as needed
- **generate_answer**: Merge tool JSON into context and call ``LLMProvider``
"""

import json
import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from enterprise_ai_platform.llm.provider import LLMProvider
from enterprise_ai_platform.logging_setup import get_logger
from enterprise_ai_platform.ml.feature_store import FeatureStore
from enterprise_ai_platform.monitoring.metrics import MetricsCollector
from enterprise_ai_platform.orchestration.tools import AgentToolkit
from enterprise_ai_platform.rag.pipeline import RAGPipeline

logger = get_logger(__name__)


class AgentResponse(BaseModel):
    """
    API-facing result after a full agent run.

    Attributes:
        answer: Final natural-language response.
        citations: RAG sources (filename, score, region).
        tools_used: Which tools ran (for explainability / audit).
        model: LLM model id.
        latency_ms: End-to-end milliseconds.
        workflow: Classified intent (``operational``, ``knowledge``, ``general``).
    """

    answer: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    model: str = ""
    latency_ms: float = 0
    workflow: str = "operational_intelligence"


class AgentState(TypedDict):
    """
    Mutable state passed between LangGraph nodes.

    Each node reads and updates keys on this dict; the compiled graph persists
    state through the run until ``generate_answer`` sets ``answer``.
    """

    query: str
    region: str | None
    intent: str
    tool_outputs: dict[str, str]
    context: str
    answer: str
    citations: list[dict[str, Any]]
    tools_used: list[str]
    model: str


def _extract_region(query: str) -> str | None:
    """
    Extract a Canadian province name from the query text.

    Demo implementation uses regex; production would use NER or a geocoding service.

    Args:
        query: User question.

    Returns:
        Matched region name or ``None``.
    """
    match = re.search(r"\b(Ontario|Quebec|BC|Alberta|Manitoba)\b", query, re.I)
    return match.group(1) if match else None


class AgentOrchestrator:
    """
    Builds and runs the LangGraph workflow for enterprise Q&A.

    Coordinates RAG, feature store, operational data, ML inference, and the LLM.
    """

    def __init__(
        self,
        rag: RAGPipeline | None = None,
        features: FeatureStore | None = None,
        llm: LLMProvider | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        """
        Args:
            rag: RAG pipeline instance (shared with API for ingest).
            features: Feature store for regional metrics.
            llm: LLM provider; default creates one with metrics.
            metrics: Prometheus collector for request latency.
        """
        self._rag = rag or RAGPipeline()
        self._features = features or FeatureStore()
        self._llm = llm or LLMProvider()
        self._metrics = metrics or MetricsCollector()
        self._tools = AgentToolkit(self._rag, self._features)
        self._graph = self._build_graph()

    def _classify_intent(self, query: str) -> str:
        """
        Rule-based intent classification.

        Args:
            query: User question (lowercased internally).

        Returns:
            ``operational`` | ``knowledge`` | ``general``
        """
        q = query.lower()
        if any(w in q for w in ("why", "drop", "decrease", "incident", "last week")):
            return "operational"
        if any(w in q for w in ("requirement", "policy", "eligible", "enrollment")):
            return "knowledge"
        return "general"

    def _build_graph(self):
        """
        Construct the LangGraph ``StateGraph`` and compile it.

        Returns:
            Compiled graph supporting ``ainvoke`` for async LLM node.
        """

        def classify(state: AgentState) -> AgentState:
            """Node: set intent and region on state."""
            state["intent"] = self._classify_intent(state["query"])
            if not state.get("region"):
                state["region"] = _extract_region(state["query"])
            return state

        def gather_tools(state: AgentState) -> AgentState:
            """Node: invoke tools based on intent; store JSON outputs on state."""
            outputs: dict[str, str] = {}
            used: list[str] = []
            region = state.get("region") or "Ontario"

            outputs["rag"] = self._tools.search_knowledge(state["query"], state.get("region"))
            used.append("rag_search")

            if state["intent"] in ("operational", "general"):
                outputs["features"] = self._tools.get_feature_metrics(region)
                outputs["ops"] = self._tools.get_operational_metrics(region)
                outputs["ml"] = self._tools.run_ml_risk_score(region)
                used.extend(["feature_store", "operational_db", "ml_inference"])

            state["tool_outputs"] = outputs
            state["tools_used"] = used
            return state

        async def generate_answer(state: AgentState) -> AgentState:
            """Node: build LLM context from tool outputs and call ``LLMProvider.generate``."""
            context_parts = []
            citations: list[dict[str, Any]] = []

            rag_data = json.loads(state["tool_outputs"].get("rag", "{}"))
            for chunk in rag_data.get("chunks", []):
                citations.append(
                    {
                        "source": chunk.get("source"),
                        "score": chunk.get("score"),
                        "region": chunk.get("region"),
                    }
                )
                context_parts.append(chunk.get("content", ""))

            for key, payload in state["tool_outputs"].items():
                if key != "rag":
                    context_parts.append(f"## Tool: {key}\n{payload}")

            context = "\n\n".join(context_parts)
            llm_resp = await self._llm.generate(state["query"], context)
            state["context"] = context
            state["answer"] = llm_resp.content
            state["model"] = llm_resp.model
            state["citations"] = citations
            return state

        graph = StateGraph(AgentState)
        graph.add_node("classify", classify)
        graph.add_node("gather", gather_tools)
        graph.add_node("generate", generate_answer)
        graph.set_entry_point("classify")
        graph.add_edge("classify", "gather")
        graph.add_edge("gather", "generate")
        graph.add_edge("generate", END)
        return graph.compile()

    async def run(
        self,
        query: str,
        *,
        region: str | None = None,
        conversation_history: list[tuple[str, str]] | None = None,
    ) -> AgentResponse:
        """
        Execute the full agent workflow for one user question.

        Args:
            query: Natural-language question (already safety-checked at API layer).
            region: Optional override for regional tools; auto-detected if omitted.
            conversation_history: Reserved for multi-turn LLM context (not wired in graph yet).

        Returns:
            ``AgentResponse`` with answer, citations, tools used, and timing.
        """
        start = time.perf_counter()
        initial: AgentState = {
            "query": query,
            "region": region,
            "intent": "",
            "tool_outputs": {},
            "context": "",
            "answer": "",
            "citations": [],
            "tools_used": [],
            "model": "",
        }

        final = await self._graph.ainvoke(initial)

        latency_ms = (time.perf_counter() - start) * 1000
        workflow = final.get("intent", "general")
        self._metrics.record_request("/v1/agent/query", workflow, latency_ms / 1000)

        return AgentResponse(
            answer=final["answer"],
            citations=final.get("citations", []),
            tools_used=final.get("tools_used", []),
            model=final.get("model", ""),
            latency_ms=round(latency_ms, 2),
            workflow=workflow,
        )
