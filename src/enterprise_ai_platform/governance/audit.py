"""
Immutable audit trail for AI interactions (BRD §6.5).

Every sensitive action (login, agent query, RAG search, inference) writes a row to
SQLite. Admins query ``GET /v1/audit/logs`` for compliance and incident review.
"""

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from enterprise_ai_platform.config import get_settings
from enterprise_ai_platform.logging_setup import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for audit tables."""

    pass


class AuditRecord(Base):
    """
    One row in the ``audit_logs`` table.

    ``details_json`` stores arbitrary structured context (query snippet, tools used, etc.).
    """

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    username: Mapped[str] = mapped_column(String(255), index=True)
    action: Mapped[str] = mapped_column(String(128), index=True)
    resource: Mapped[str] = mapped_column(String(128), default="")
    status: Mapped[str] = mapped_column(String(32), default="success")
    details_json: Mapped[str] = mapped_column(Text, default="{}")


class AuditLogger:
    """
    Async SQLAlchemy-backed audit logger.

    Uses the same ``SQLITE_URL`` as other platform persistence (``data/platform.db``).
    """

    def __init__(self) -> None:
        """Create async engine and session factory from settings."""
        settings = get_settings()
        self._engine = create_async_engine(settings.sqlite_url, echo=False)
        self._session_factory = async_sessionmaker(self._engine, expire_on_commit=False)

    async def init_db(self) -> None:
        """
        Create audit tables if they do not exist.

        Called once during FastAPI lifespan startup.
        """
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def log(
        self,
        username: str,
        action: str,
        *,
        resource: str = "",
        status: str = "success",
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Append an audit event and emit a structured log line.

        Args:
            username: Actor who performed the action.
            action: Event type (e.g. ``agent.query``, ``auth.login``).
            resource: Optional target (model name, ``agent``, etc.).
            status: ``success``, ``denied``, ``blocked``, or ``error``.
            details: JSON-serializable extra context (truncated at API layer if needed).
        """
        record = AuditRecord(
            timestamp=datetime.now(timezone.utc),
            username=username,
            action=action,
            resource=resource,
            status=status,
            details_json=json.dumps(details or {}, default=str),
        )
        async with self._session_factory() as session:
            session.add(record)
            await session.commit()
        logger.info(
            "audit_event",
            username=username,
            action=action,
            resource=resource,
            status=status,
        )

    async def list_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """
        Return the most recent audit events for the admin API.

        Args:
            limit: Maximum rows to return (newest first).

        Returns:
            List of dicts with id, timestamp, username, action, resource, status, details.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                select(AuditRecord).order_by(AuditRecord.timestamp.desc()).limit(limit)
            )
            rows = result.scalars().all()
        return [
            {
                "id": r.id,
                "timestamp": r.timestamp.isoformat(),
                "username": r.username,
                "action": r.action,
                "resource": r.resource,
                "status": r.status,
                "details": json.loads(r.details_json),
            }
            for r in rows
        ]
