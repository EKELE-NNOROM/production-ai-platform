"""
Multi-provider LLM layer with prompt orchestration (BRD §6.2).

Builds a grounded prompt from RAG context and tool outputs. Uses OpenAI when
``OPENAI_API_KEY`` is set; otherwise returns a deterministic mock answer so the
platform runs end-to-end without API cost.
"""

from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from enterprise_ai_platform.config import get_settings
from enterprise_ai_platform.logging_setup import get_logger
from enterprise_ai_platform.monitoring.metrics import MetricsCollector

logger = get_logger(__name__)

# System instructions: force answers to stay within retrieved enterprise context.
SYSTEM_PROMPT = """You are the Enterprise AI Knowledge & Decision Assistant.
Answer using ONLY the provided context from enterprise documents, feature store metrics,
and tool outputs. Cite sources in brackets like [policy_enrollment.md].
If context is insufficient, say what additional data is needed.
Be concise, factual, and suitable for healthcare/retail operations teams."""


@dataclass
class LLMResponse:
    """
    Normalized LLM output for logging, metrics, and API responses.

    Attributes:
        content: Final natural-language answer text.
        model: Model id used for generation.
        prompt_tokens: Estimated input tokens (for cost metrics).
        completion_tokens: Estimated output tokens.
    """

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int


class LLMProvider:
    """
    Unified interface for OpenAI Chat Completions and local mock generation.

    Token counts use a simple char/4 heuristic when the API does not return usage metadata.
    """

    def __init__(self, metrics: MetricsCollector | None = None) -> None:
        """
        Args:
            metrics: Optional collector for ``ai_tokens_total`` counters.
        """
        self._settings = get_settings()
        self._metrics = metrics or MetricsCollector()

    def _estimate_tokens(self, text: str) -> int:
        """
        Rough token estimate for English prose (~4 characters per token).

        Args:
            text: String to measure.

        Returns:
            Integer token estimate (minimum 1).
        """
        return max(1, len(text) // 4)

    async def generate(
        self,
        user_query: str,
        context: str,
        *,
        conversation_history: list[tuple[str, str]] | None = None,
    ) -> LLMResponse:
        """
        Produce a grounded answer from context and the user's question.

        Message order: system prompt → optional history → context + question.

        Args:
            user_query: End-user natural language question.
            context: Retrieved RAG text and tool JSON merged by the orchestrator.
            conversation_history: Optional list of ``(role, content)`` prior turns.

        Returns:
            ``LLMResponse`` with answer text and token estimates.
        """
        if self._settings.use_openai:
            return await self._generate_openai(user_query, context, conversation_history)
        return self._generate_mock(user_query, context)

    async def _generate_openai(
        self,
        user_query: str,
        context: str,
        history: list[tuple[str, str]] | None,
    ) -> LLMResponse:
        """
        Call OpenAI via LangChain ``ChatOpenAI.ainvoke``.

        Args:
            user_query: User question.
            context: Grounding context block.
            history: Prior user/assistant messages.

        Returns:
            Parsed ``LLMResponse`` with metrics recorded.
        """
        llm = ChatOpenAI(
            model=self._settings.openai_model,
            temperature=self._settings.llm_temperature,
            api_key=self._settings.openai_api_key,
        )
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        if history:
            for role, content in history:
                if role == "user":
                    messages.append(HumanMessage(content=content))
                else:
                    messages.append(AIMessage(content=content))
        messages.append(
            HumanMessage(
                content=f"Context:\n{context}\n\nQuestion: {user_query}",
            )
        )
        result = await llm.ainvoke(messages)
        content = str(result.content)
        prompt_tok = self._estimate_tokens(SYSTEM_PROMPT + context + user_query)
        completion_tok = self._estimate_tokens(content)
        self._metrics.record_tokens(self._settings.openai_model, prompt_tok, completion_tok)
        return LLMResponse(
            content=content,
            model=self._settings.openai_model,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
        )

    def _generate_mock(self, user_query: str, context: str) -> LLMResponse:
        """
        Deterministic template answer for local demos without OpenAI.

        Still references citations parsed from context headers like ``[filename]``.

        Args:
            user_query: User question (echoed in the template).
            context: Retrieved context (truncated in summary).

        Returns:
            ``LLMResponse`` tagged with model ``mock-grounded-llm``.
        """
        citations = []
        for line in context.split("\n"):
            if line.startswith("[") and "]" in line:
                cite = line.split("]")[0] + "]"
                if cite not in citations:
                    citations.append(cite)

        cite_str = ", ".join(citations[:3]) if citations else "[enterprise data]"
        summary = context[:600] + ("..." if len(context) > 600 else "")

        answer = (
            f"**Analysis (mock LLM — set OPENAI_API_KEY for live generation)**\n\n"
            f"Based on retrieved enterprise context {cite_str}, here is a grounded summary "
            f"for your question: *{user_query}*\n\n"
            f"{summary}\n\n"
            f"**Recommended next steps:** Review cited policies, validate feature-store "
            f"metrics for the affected region, and check monitoring dashboards for anomalies."
        )

        model = "mock-grounded-llm"
        prompt_tok = self._estimate_tokens(context + user_query)
        completion_tok = self._estimate_tokens(answer)
        self._metrics.record_tokens(model, prompt_tok, completion_tok)

        return LLMResponse(
            content=answer,
            model=model,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
        )
