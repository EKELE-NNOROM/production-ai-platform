"""
Structured logging via structlog.

Development uses a colored console renderer; production uses JSON lines suitable
for Datadog, Cloud Logging, or ELK. Call ``configure_logging()`` once during app
lifespan before any other module logs.
"""

import logging
import sys

import structlog

from enterprise_ai_platform.config import get_settings


def configure_logging() -> None:
    """
    Configure structlog and stdlib logging for the whole process.

    Log level comes from ``LOG_LEVEL`` in settings. Safe to call multiple times
    but typically invoked once in ``main.lifespan``.
    """
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer()
            if settings.app_env == "development"
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )

    logging.basicConfig(level=level, stream=sys.stdout)


def get_logger(name: str) -> structlog.BoundLogger:
    """
    Return a bound logger for a module.

    Args:
        name: Usually ``__name__`` so log lines include module path.

    Returns:
        Structlog logger supporting keyword arguments (``logger.info("evt", key=val)``).
    """
    return structlog.get_logger(name)
