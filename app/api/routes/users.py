from __future__ import annotations

from fastapi import APIRouter, status
from sqlalchemy import select

from app.api.deps import ContainerDep, CurrentUser, SessionDep
from app.core.errors import AppError
from app.core.security import hash_password, verify_password
from app.models import Podcast, UserSettings
from app.schemas.auth import (
    DeleteAccountRequest,
    PasswordChange,
    ProfileUpdate,
    SettingsOut,
    SettingsUpdate,
    TokenResponse,
    UserOut,
)

from .auth import _token_response

router = APIRouter(prefix="/users/me", tags=["Account"])


@router.patch("", response_model=UserOut, summary="Update profile")
def update_profile(body: ProfileUpdate, user: CurrentUser, session: SessionDep):
    user.full_name = " ".join(body.full_name.split())
    session.flush()
    return user


@router.post("/password", response_model=TokenResponse, summary="Change password (signs out other sessions)")
def change_password(body: PasswordChange, user: CurrentUser, session: SessionDep, container: ContainerDep):
    if not verify_password(body.current_password, user.password_hash):
        raise AppError("Your current password is incorrect.", code="invalid_password", status_code=400)
    user.password_hash = hash_password(body.new_password)
    user.token_version += 1
    session.flush()
    return _token_response(container, user)


@router.delete("", status_code=status.HTTP_204_NO_CONTENT, summary="Delete account and all data")
def delete_account(body: DeleteAccountRequest, user: CurrentUser, session: SessionDep, container: ContainerDep):
    if not verify_password(body.password, user.password_hash):
        raise AppError("Your password is incorrect.", code="invalid_password", status_code=400)
    keys = session.scalars(select(Podcast.storage_key).where(Podcast.user_id == user.id)).all()
    session.delete(user)
    session.flush()
    for key in keys:
        if key:
            try:
                container.storage.delete(key)
            except Exception:  # noqa: BLE001
                pass


def _settings_for(user, session) -> UserSettings:
    settings = session.get(UserSettings, user.id)
    if settings is None:
        settings = UserSettings(user_id=user.id)
        session.add(settings)
        session.flush()
    return settings


@router.get("/settings", response_model=SettingsOut, summary="Get preferences")
def get_settings(user: CurrentUser, session: SessionDep):
    return _settings_for(user, session)


@router.put("/settings", response_model=SettingsOut, summary="Update preferences")
def update_settings(body: SettingsUpdate, user: CurrentUser, session: SessionDep):
    settings = _settings_for(user, session)
    for field, value in body.model_dump(exclude_none=True).items():
        setattr(settings, field, value.strip() if isinstance(value, str) else value)
    session.flush()
    return settings
