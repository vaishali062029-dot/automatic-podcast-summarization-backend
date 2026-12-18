from __future__ import annotations

from fastapi import APIRouter, Request, status
from sqlalchemy import select

from app.api.deps import ContainerDep, CurrentUser, SessionDep, client_ip, enforce_rate_limit
from app.core.errors import ConflictError, UnauthorizedError
from app.core.security import create_access_token, hash_password, needs_rehash, verify_password
from app.models import User, UserSettings
from app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserOut

router = APIRouter(prefix="/auth", tags=["Authentication"])

# Used to equalize timing when the email doesn't exist (prevents user enumeration by timing).
_DUMMY_HASH = hash_password("dummy-password-for-timing-1")


def _token_response(container, user: User) -> TokenResponse:
    token, expires_at = create_access_token(
        user_id=user.id, token_version=user.token_version,
        secret=container.settings.jwt_secret, expires_minutes=container.settings.jwt_expire_minutes,
    )
    return TokenResponse(access_token=token, expires_at=expires_at, user=UserOut.model_validate(user))


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED,
             summary="Create an account")
def register(body: RegisterRequest, request: Request, session: SessionDep, container: ContainerDep) -> TokenResponse:
    enforce_rate_limit(container, f"register:{client_ip(request)}")
    email = body.email.lower()
    if session.scalar(select(User.id).where(User.email == email)):
        raise ConflictError("An account with this email already exists.", code="email_taken")
    user = User(email=email, password_hash=hash_password(body.password), full_name=body.full_name)
    user.settings = UserSettings()
    session.add(user)
    session.flush()
    return _token_response(container, user)


@router.post("/login", response_model=TokenResponse, summary="Sign in with email and password")
def login(body: LoginRequest, request: Request, session: SessionDep, container: ContainerDep) -> TokenResponse:
    email = body.email.lower()
    enforce_rate_limit(container, f"login:{client_ip(request)}:{email}")
    user = session.scalar(select(User).where(User.email == email))
    if user is None:
        verify_password(body.password, _DUMMY_HASH)
        raise UnauthorizedError("Incorrect email or password.", code="invalid_credentials")
    if not verify_password(body.password, user.password_hash):
        raise UnauthorizedError("Incorrect email or password.", code="invalid_credentials")
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(body.password)
    return _token_response(container, user)


@router.get("/me", response_model=UserOut, summary="Current user")
def me(user: CurrentUser) -> User:
    return user


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="Sign out everywhere")
def logout_everywhere(user: CurrentUser, session: SessionDep) -> None:
    """Invalidates every token issued for this user (the client also discards its own token)."""
    user.token_version += 1
