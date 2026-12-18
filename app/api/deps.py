"""FastAPI dependencies: container access, DB sessions, authentication."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.errors import RateLimitedError, UnauthorizedError
from app.core.security import decode_token
from app.dependencies import Container
from app.models import User

bearer_scheme = HTTPBearer(auto_error=False, description="JWT access token from /api/auth/login")


def get_container(request: Request) -> Container:
    return request.app.state.container


ContainerDep = Annotated[Container, Depends(get_container)]


def get_session(container: ContainerDep) -> Iterator[Session]:
    session = container.db.session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


SessionDep = Annotated[Session, Depends(get_session)]


def get_current_user(
    container: ContainerDep,
    session: SessionDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise UnauthorizedError("Please sign in to continue.")
    payload = decode_token(credentials.credentials, container.settings.jwt_secret, "access")
    if payload is None:
        raise UnauthorizedError("Your session has expired. Please sign in again.", code="token_invalid")
    try:
        user_id = uuid.UUID(payload["sub"])
    except (KeyError, ValueError):
        raise UnauthorizedError("Invalid session token.", code="token_invalid") from None
    user = session.get(User, user_id)
    if user is None or user.token_version != payload.get("ver"):
        raise UnauthorizedError("Your session is no longer valid. Please sign in again.", code="token_invalid")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def enforce_rate_limit(container: Container, key: str) -> None:
    allowed, retry_after = container.auth_limiter.hit(key)
    if not allowed:
        raise RateLimitedError(f"Too many attempts. Please wait {int(retry_after) + 1} seconds and try again.",
                               details={"retry_after": int(retry_after) + 1})
