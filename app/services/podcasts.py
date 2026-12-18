"""Podcast business logic used by the API layer (creation, duplicate detection, status, deletion)."""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import os
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import ALLOWED_AUDIO_EXTENSIONS, Settings
from app.core.errors import AppError, ConflictError, NotFoundError, PayloadTooLargeError
from app.models import JobStatus, Podcast, PodcastStatus, ProcessingJob, SourceType, Summary, TitleSource, User
from app.schemas.podcast import PodcastOut, StageOut, StatusOut
from app.services.audio import sniff_audio_format
from app.services.ingestion import url_hash, validate_public_url
from app.services.storage import Storage
from app.utils.text import clean_title
from app.workers.pipeline import storage_key_for
from app.workers.queue import enqueue

logger = logging.getLogger(__name__)

STAGE_LABELS = [
    ("uploaded", "Podcast uploaded"),
    (PodcastStatus.DOWNLOADING, "Downloading audio"),
    (PodcastStatus.VALIDATING, "Audio validation"),
    (PodcastStatus.PREPROCESSING, "Audio processing"),
    (PodcastStatus.TRANSCRIBING, "Speech transcription"),
    (PodcastStatus.SUMMARIZING, "AI summarization"),
    (PodcastStatus.COMPLETED, "Summary generated"),
]


def get_owned_podcast(session: Session, user: User, podcast_id: uuid.UUID, *, load_jobs: bool = True) -> Podcast:
    stmt = select(Podcast).where(Podcast.id == podcast_id, Podcast.user_id == user.id)
    if load_jobs:
        stmt = stmt.options(selectinload(Podcast.jobs))
    podcast = session.scalar(stmt)
    if podcast is None:
        raise NotFoundError("Podcast not found.")
    return podcast


def find_duplicate(session: Session, user: User, content_hash: str) -> Podcast | None:
    return session.scalar(
        select(Podcast).where(
            Podcast.user_id == user.id, Podcast.content_hash == content_hash, Podcast.status != PodcastStatus.FAILED
        ).limit(1)
    )


def to_podcast_out(podcast: Podcast, summary: Summary | None = None) -> PodcastOut:
    out = PodcastOut.model_validate(podcast)
    job = podcast.latest_job
    out.progress = 1.0 if podcast.status == PodcastStatus.COMPLETED else (job.progress if job else 0.0)
    if summary is not None:
        out.short_summary = summary.short_summary
        out.keywords = list(summary.keywords or [])[:6]
    return out


def build_status(podcast: Podcast) -> StatusOut:
    job = podcast.latest_job
    history = {h["stage"]: h for h in (job.stage_history if job else []) or []}
    status = podcast.status
    failed = status == PodcastStatus.FAILED
    current = job.stage if job else status
    is_url = podcast.source_type != SourceType.UPLOAD

    order = [key for key, _ in STAGE_LABELS]
    current_pos = order.index(current) if current in order else 0
    stages: list[StageOut] = []
    for key, label in STAGE_LABELS:
        if key == PodcastStatus.DOWNLOADING and not is_url:
            continue
        h = history.get(key)
        if key == "uploaded":
            stages.append(StageOut(key=key, label=label if not is_url else "Podcast submitted", state="done",
                                   started_at=podcast.created_at, finished_at=podcast.created_at))
            continue
        if status == PodcastStatus.COMPLETED:
            state = "done" if h else "skipped"
        elif h and h.get("failed"):
            state = "failed"
        elif h and h.get("finished_at") is None and not failed:
            state = "active"
        elif h:
            state = "done"
        elif failed:
            state = "pending"
        else:
            state = "pending" if order.index(key) > current_pos else "skipped"
        stages.append(StageOut(
            key=key, label=label, state=state,
            started_at=_parse_dt(h.get("started_at")) if h else None,
            finished_at=_parse_dt(h.get("finished_at")) if h else None,
        ))
    retry_at = job.run_after if job and job.status == JobStatus.QUEUED and job.attempts > 0 else None
    return StatusOut(
        podcast_id=podcast.id,
        status=status,
        progress=1.0 if status == PodcastStatus.COMPLETED else (job.progress if job else 0.0),
        progress_detail=job.progress_detail if job else None,
        attempts=job.attempts if job else 0,
        max_attempts=job.max_attempts if job else 0,
        error_message=podcast.error_message,
        is_terminal=status in (PodcastStatus.COMPLETED, PodcastStatus.FAILED),
        retry_scheduled_at=retry_at,
        stages=stages,
        updated_at=max(podcast.updated_at, job.heartbeat_at or podcast.updated_at) if job else podcast.updated_at,
    )


def _parse_dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


# --- creation ---------------------------------------------------------------------------------

def _extension_of(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def create_from_upload(
    session: Session, *, user: User, settings: Settings, storage: Storage,
    fileobj: BinaryIO, filename: str, content_type: str | None, title: str | None,
) -> Podcast:
    filename = os.path.basename(filename or "audio")[:300]
    ext = _extension_of(filename)
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise AppError(
            f"Unsupported file type '.{ext or '?'}'. Supported formats: {', '.join(ALLOWED_AUDIO_EXTENSIONS)}.",
            code="unsupported_format", status_code=415,
        )

    digest = hashlib.sha256()
    size = 0
    header = b""
    fd, tmp_name = tempfile.mkstemp(prefix="upload-", suffix=f".{ext}")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := fileobj.read(1024 * 1024):
                if not header:
                    header = chunk[:16]
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise PayloadTooLargeError(f"The file is larger than the {settings.max_upload_mb} MB limit.")
                digest.update(chunk)
                out.write(chunk)
        if size == 0:
            raise AppError("The uploaded file is empty.", code="empty_file")
        if sniff_audio_format(header) is None:
            raise AppError("The file content is not a recognised audio format.", code="invalid_audio", status_code=415)

        content_hash = digest.hexdigest()
        duplicate = find_duplicate(session, user, content_hash)
        if duplicate:
            raise ConflictError("You have already uploaded this audio file.", code="duplicate_podcast",
                                details={"podcast_id": str(duplicate.id), "title": duplicate.title})

        mime = content_type if content_type and content_type.startswith(("audio/", "video/")) else (
            mimetypes.guess_type(filename)[0] or "application/octet-stream")
        podcast = Podcast(
            user_id=user.id,
            title=clean_title(title) if title and title.strip() else clean_title(Path(filename).stem),
            title_source=TitleSource.USER if title and title.strip() else TitleSource.FILE,
            source_type=SourceType.UPLOAD,
            original_filename=filename,
            mime_type=mime,
            file_size=size,
            content_hash=content_hash,
            status=PodcastStatus.QUEUED,
        )
        podcast.id = uuid.uuid4()
        key = storage_key_for(user.id, podcast.id, ext)
        storage.save_file(key, tmp_path, mime)
        podcast.storage_key = key
        session.add(podcast)
        enqueue(session, podcast, settings.job_max_attempts)
        session.flush()
        return podcast
    finally:
        tmp_path.unlink(missing_ok=True)


def create_from_url(
    session: Session, *, user: User, settings: Settings, url: str, title: str | None, source_type: str,
    feed_title: str | None, description: str | None, published_at: datetime | None, resolver=None,
) -> Podcast:
    url = validate_public_url(url, resolver) if resolver else validate_public_url(url)
    content_hash = url_hash(url)
    duplicate = find_duplicate(session, user, content_hash)
    if duplicate:
        raise ConflictError("You have already submitted this episode.", code="duplicate_podcast",
                            details={"podcast_id": str(duplicate.id), "title": duplicate.title})
    path_name = url.split("?")[0].rstrip("/").rsplit("/", 1)[-1]
    if title and title.strip():
        final_title, title_source = clean_title(title), (TitleSource.FEED if source_type == "rss" else TitleSource.USER)
    else:
        final_title, title_source = clean_title(Path(path_name).stem or "Podcast episode"), TitleSource.FILE
    podcast = Podcast(
        user_id=user.id, title=final_title, title_source=title_source,
        source_type=SourceType.RSS if source_type == "rss" else SourceType.URL,
        source_url=url, feed_title=feed_title, description=description, published_at=published_at,
        original_filename=path_name[:300] or None, content_hash=content_hash, status=PodcastStatus.QUEUED,
    )
    session.add(podcast)
    session.flush()
    enqueue(session, podcast, settings.job_max_attempts)
    session.flush()
    return podcast


def delete_podcast(session: Session, storage: Storage, podcast: Podcast) -> None:
    key = podcast.storage_key
    session.delete(podcast)
    session.flush()
    if key:
        try:
            storage.delete(key)
        except Exception:  # storage cleanup must not block deletion of the user's data
            logger.exception("Failed to delete audio object %s", key)


def running_job_exists(session: Session, podcast: Podcast) -> bool:
    return session.scalar(
        select(ProcessingJob.id).where(ProcessingJob.podcast_id == podcast.id,
                                       ProcessingJob.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]))
    ) is not None
