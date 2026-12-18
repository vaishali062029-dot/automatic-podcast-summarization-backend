"""Sources (URL/RSS inspection), transcript search, media streaming, health and public metadata."""

from __future__ import annotations

import mimetypes
from typing import Annotated

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import func, select, text

from app.api.deps import ContainerDep, CurrentUser, SessionDep, enforce_rate_limit
from app.core.config import ALLOWED_AUDIO_EXTENSIONS
from app.core.errors import NotFoundError, UnauthorizedError
from app.core.security import decode_token
from app.models import Podcast, Transcript, TranscriptSegment
from app.schemas.podcast import MetaOut, SearchHit, SearchResults, SourceInspectOut, SourceInspectRequest
from app.services.ingestion import inspect_source
from app.services.storage import LocalStorage

router = APIRouter()


@router.post("/sources/inspect", response_model=SourceInspectOut, tags=["Sources"],
             summary="Inspect a link: direct audio file, RSS feed or Apple Podcasts show")
def inspect(body: SourceInspectRequest, user: CurrentUser, container: ContainerDep) -> SourceInspectOut:
    enforce_rate_limit(container, f"inspect:{user.id}")
    fetcher = container.new_fetcher()
    try:
        result = inspect_source(body.url, fetcher)
    finally:
        fetcher.close()
    return SourceInspectOut(
        kind=result.kind, url=result.url, title=result.title, file_size=result.file_size,
        mime_type=result.mime_type, feed=result.feed.to_dict() if result.feed else None,
    )


@router.get("/search", response_model=SearchResults, tags=["Search"], summary="Search inside all your transcripts")
def search(
    user: CurrentUser,
    session: SessionDep,
    q: Annotated[str, Query(min_length=2, max_length=200)],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> SearchResults:
    term = f"%{q.strip().lower()}%"
    rows = session.execute(
        select(Podcast.id, Podcast.title, TranscriptSegment.idx, TranscriptSegment.start, TranscriptSegment.speaker,
               TranscriptSegment.text)
        .join(Transcript, Transcript.podcast_id == Podcast.id)
        .join(TranscriptSegment, TranscriptSegment.transcript_id == Transcript.id)
        .where(Podcast.user_id == user.id, func.lower(TranscriptSegment.text).like(term))
        .order_by(Podcast.created_at.desc(), TranscriptSegment.idx)
        .limit(limit)
    ).all()
    return SearchResults(query=q, hits=[
        SearchHit(podcast_id=r[0], podcast_title=r[1], segment_idx=r[2], start=r[3], speaker=r[4], text=r[5])
        for r in rows
    ])


@router.get("/media/{token}", tags=["Media"], summary="Stream locally stored audio (signed, expiring link)",
            include_in_schema=True)
def media(token: str, container: ContainerDep):
    payload = decode_token(token, container.settings.jwt_secret, "media")
    if payload is None:
        raise UnauthorizedError("This audio link has expired. Reload the page.", code="media_link_expired")
    storage = container.storage
    if not isinstance(storage, LocalStorage):
        raise NotFoundError("Not found.")
    key = payload["sub"]
    try:
        path = storage.path_for(key)
    except ValueError:
        raise NotFoundError("Not found.") from None
    if not path.is_file():
        raise NotFoundError("Audio file not found.")
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    # FileResponse handles HTTP Range requests (seeking in the audio player).
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "private, max-age=3600"})


@router.get("/health", tags=["System"], summary="Health check (used by Render)")
def health(container: ContainerDep):
    db_ok = True
    try:
        with container.db.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:  # noqa: BLE001
        db_ok = False
    body = {
        "status": "ok" if db_ok else "degraded",
        "database": "ok" if db_ok else "unavailable",
        "version": container.settings.app_version,
        "worker": "in_process" if container.settings.run_worker_in_process else "external",
    }
    return JSONResponse(body, status_code=200 if db_ok else 503)


@router.get("/meta", response_model=MetaOut, tags=["System"], summary="Public configuration for the frontend")
def meta(container: ContainerDep) -> MetaOut:
    s = container.settings
    return MetaOut(
        app_name=s.app_name, version=s.app_version, max_upload_mb=s.max_upload_mb,
        max_duration_minutes=s.max_duration_minutes, allowed_extensions=list(ALLOWED_AUDIO_EXTENSIONS),
        transcription_provider=s.transcription_provider, supports_speakers=s.transcription_provider == "deepgram",
        llm_provider=s.llm_provider, transcription_configured=s.transcription_configured,
        llm_configured=s.llm_configured,
    )
