"""
AI safety utilities: PII masking and prompt-injection heuristics (BRD §6.5).

Runs **before** the agent orchestrator on every user query. Rule-based checks are
a bootstrap layer — pair with ML classifiers, WAF rules, and human review at scale.
"""

import re
from dataclasses import dataclass

from enterprise_ai_platform.config import get_settings

# (label, regex) pairs applied in order when masking PII in logs and outbound text.
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")),
    ("phone", re.compile(r"\b(?:\+?1[-.]?)?\(?\d{3}\)?[-.]?\d{3}[-.]?\d{4}\b")),
    ("sin", re.compile(r"\b\d{3}[-\s]?\d{3}[-\s]?\d{3}\b")),
    ("health_card", re.compile(r"\b\d{4}[-\s]?\d{3}[-\s]?\d{3}[-\s]?\d{3}\b")),
]

# Substrings associated with jailbreak / prompt-injection attempts.
INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.I),
    re.compile(r"disregard\s+(system|safety)", re.I),
    re.compile(r"you\s+are\s+now\s+(in\s+)?(developer|admin|root)\s+mode", re.I),
    re.compile(r"reveal\s+(the\s+)?(system\s+)?prompt", re.I),
    re.compile(r"```\s*system", re.I),
]


@dataclass
class SafetyResult:
    """
    Outcome of a safety check on user input.

    Attributes:
        allowed: False blocks the request before LLM/orchestration.
        reason: Human-readable block reason when ``allowed`` is False.
        sanitized_text: PII-masked query safe to log and forward when allowed.
    """

    allowed: bool
    reason: str | None = None
    sanitized_text: str | None = None


class SafetyGuard:
    """
    Pre-processing safety layer around LLM and agent calls.

    Controlled by ``ENABLE_PII_MASKING`` and ``ENABLE_PROMPT_INJECTION_GUARD`` in settings.
    """

    def __init__(self) -> None:
        """Load feature flags from settings."""
        settings = get_settings()
        self.mask_pii = settings.enable_pii_masking
        self.check_injection = settings.enable_prompt_injection_guard

    def mask_pii_in_text(self, text: str) -> str:
        """
        Replace detected PII with typed placeholders.

        Example: ``user@example.com`` → ``[REDACTED_EMAIL]``

        Args:
            text: Raw user or log string.

        Returns:
            Text with PII replaced, or unchanged if masking is disabled.
        """
        if not self.mask_pii:
            return text
        masked = text
        for label, pattern in PII_PATTERNS:
            masked = pattern.sub(f"[REDACTED_{label.upper()}]", masked)
        return masked

    def check_user_input(self, text: str) -> SafetyResult:
        """
        Validate a user query before orchestration.

        Steps:
          1. Scan for prompt-injection patterns → block if matched
          2. Otherwise return PII-masked text for downstream use

        Args:
            text: Raw natural-language query from the API.

        Returns:
            ``SafetyResult`` with ``allowed=False`` or sanitized text.
        """
        if not self.check_injection:
            return SafetyResult(allowed=True, sanitized_text=text)

        for pattern in INJECTION_PATTERNS:
            if pattern.search(text):
                return SafetyResult(
                    allowed=False,
                    reason="Potential prompt injection detected",
                )

        return SafetyResult(allowed=True, sanitized_text=self.mask_pii_in_text(text))
