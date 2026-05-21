"""
Role-based access control (RBAC) with JWT bearer tokens (BRD §6.5).

Flow:
  1. User posts credentials to ``/auth/login``
  2. ``AuthService`` validates and returns a signed JWT
  3. Protected routes use ``Depends(require_permission(...))`` to enforce scopes

Demo users live in ``DEMO_USERS``; production replaces this with IdP sync (Okta, Entra ID).
"""

from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

from enterprise_ai_platform.config import get_settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer_scheme = HTTPBearer(auto_error=False)


class Role(str, Enum):
    """
    Permission tiers mapped to BRD stakeholders.

    Higher roles inherit more granular permissions via ``ROLE_PERMISSIONS``.
    """

    VIEWER = "viewer"
    ANALYST = "analyst"
    OPERATOR = "operator"
    ADMIN = "admin"


class User(BaseModel):
    """
    Authenticated principal extracted from a JWT.

    Attributes:
        username: Email-style identifier (JWT ``sub`` claim).
        role: Assigned ``Role`` used for permission checks.
        disabled: When True, account should be rejected (not used in demo).
    """

    username: str
    role: Role
    disabled: bool = False


# Demo directory — replace with LDAP/IdP lookup in production.
DEMO_USERS: dict[str, dict] = {
    "analyst@enterprise.com": {"password": "analyst123", "role": Role.ANALYST},
    "operator@enterprise.com": {"password": "operator123", "role": Role.OPERATOR},
    "admin@enterprise.com": {"password": "admin123", "role": Role.ADMIN},
}

# Maps each role to fine-grained permission strings checked on routes.
ROLE_PERMISSIONS: dict[Role, set[str]] = {
    Role.VIEWER: {"query:read"},
    Role.ANALYST: {"query:read", "features:read", "rag:search"},
    Role.OPERATOR: {"query:read", "features:read", "rag:search", "agents:run", "ml:infer"},
    Role.ADMIN: {
        "query:read",
        "features:read",
        "rag:search",
        "agents:run",
        "ml:infer",
        "rag:ingest",
        "ml:deploy",
        "audit:read",
    },
}


class Token(BaseModel):
    """OAuth2-style bearer token returned from login."""

    access_token: str
    token_type: str = "bearer"


class AuthService:
    """
    Issues and validates JWT access tokens.

    Handles password verification, token encoding/decoding, and permission checks
    against ``ROLE_PERMISSIONS``.
    """

    def verify_password(self, plain: str, hashed: str) -> bool:
        """
        Compare plaintext password to a bcrypt hash.

        Args:
            plain: User-supplied password.
            hashed: Stored bcrypt digest.

        Returns:
            True if the password matches.
        """
        return pwd_context.verify(plain, hashed)

    def hash_password(self, password: str) -> str:
        """
        Hash a password for storage.

        Args:
            password: Plaintext password.

        Returns:
            Bcrypt hash string safe to persist in a user database.
        """
        return pwd_context.hash(password)

    def authenticate(self, username: str, password: str) -> User | None:
        """
        Validate demo credentials.

        Args:
            username: Login email.
            password: Plaintext password.

        Returns:
            ``User`` if credentials match, else ``None``.
        """
        record = DEMO_USERS.get(username)
        if not record:
            return None
        if password != record["password"]:
            return None
        return User(username=username, role=record["role"])

    def create_access_token(self, user: User) -> str:
        """
        Build a signed JWT for the authenticated user.

        Payload includes ``sub`` (username), ``role``, and ``exp`` (UTC expiry).

        Args:
            user: Authenticated user record.

        Returns:
            Encoded JWT string sent to the client as ``access_token``.
        """
        settings = get_settings()
        expire = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes)
        payload = {
            "sub": user.username,
            "role": user.role.value,
            "exp": expire,
        }
        return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)

    def decode_token(self, token: str) -> User:
        """
        Parse and validate a bearer JWT.

        Args:
            token: Raw JWT from the ``Authorization`` header.

        Returns:
            ``User`` reconstructed from claims.

        Raises:
            HTTPException: 401 if signature invalid or token expired.
        """
        settings = get_settings()
        try:
            payload = jwt.decode(
                token,
                settings.jwt_secret_key,
                algorithms=[settings.jwt_algorithm],
            )
            username: str = payload.get("sub", "")
            role_str: str = payload.get("role", Role.VIEWER.value)
            return User(username=username, role=Role(role_str))
        except JWTError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired token",
            ) from exc

    def has_permission(self, user: User, permission: str) -> bool:
        """
        Check whether the user's role grants a specific permission.

        Args:
            user: Authenticated user.
            permission: String like ``agents:run`` or ``audit:read``.

        Returns:
            True if the permission is allowed for the user's role.
        """
        return permission in ROLE_PERMISSIONS.get(user.role, set())


_auth_service = AuthService()


def get_auth_service() -> AuthService:
    """FastAPI dependency: shared ``AuthService`` singleton."""
    return _auth_service


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> User:
    """
    FastAPI dependency: require a valid Bearer token on protected routes.

    Args:
        credentials: Injected from the ``Authorization`` header.

    Returns:
        Decoded ``User``.

    Raises:
        HTTPException: 401 if header missing or not Bearer scheme.
    """
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _auth_service.decode_token(credentials.credentials)


def require_permission(permission: str):
    """
    Factory that returns a FastAPI dependency enforcing a permission.

    Usage on a route::

        user: Annotated[User, Depends(require_permission("agents:run"))]

    Args:
        permission: Required permission string.

    Returns:
        Async dependency function that raises 403 if permission denied.
    """

    async def _checker(user: Annotated[User, Depends(get_current_user)]) -> User:
        if not _auth_service.has_permission(user, permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Missing permission: {permission}",
            )
        return user

    return _checker
