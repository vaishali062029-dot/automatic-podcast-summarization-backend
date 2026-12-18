from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, Query, Request, UploadFile, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import selectinload

from app.api.deps import ContainerDep, CurrentUser, SessionDep
from app.core.database import utcnow
from app.core.errors import AppError, ConflictError, NotFoundError
from app.models import Podcast, PodcastStatus, Summary, Transcript
from app.schemas.podcast import (
    ActivityPoint,
    AudioUrlOut,
    ChapterOut,
    InsightOut,
    PodcastList,
    PodcastOut,
    PodcastUpdate,
    ProcessUrlRequest,
    QuoteOut,
    SegmentOut,
    StatsOut,
    StatusOut,
    SummaryOut,
    TranscriptOut,
)
from app.services import podcasts as svc
from app.workers.queue import requeue_failed

router = APIRouter(prefix="/podcasts", tags=["Podcasts"])

StatusFilter = Literal["processing", "completed", "failed"]
SortOrder = Literal["newest", "oldest", "title", "duration"]


@router.get("", response_model=PodcastList, summary="List podcasts (search, filter, paginate)")
def list_podcasts(
    user: CurrentUser,
    session: SessionDep,
    q: Annotated[str | None, Query(max_length=200, description="Search in titles")] = None,
    status_filter: Annotated[StatusFilter | None, Query(alias="status")] = None,
    source: Annotated[Literal["upload", "url", "rss"] | None, Query()] = None,
    sort: SortOrder = "newest",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> PodcastList:
    conditions = [Podcast.user_id == user.id]
    if q and q.strip():
        term = f"%{q.strip().lower()}%"
        conditions.append(or_(func.lower(Podcast.title).like(term), func.lower(Podcast.feed_title).like(term)))
    if status_filter == "processing":
        conditions.append(Podcast.status.in_(PodcastStatus.in_progress()))
    elif status_filter:
        conditions.append(Podcast.status == status_filter)
    if source:
        conditions.append(Podcast.source_type == source)

    total = session.scalar(select(func.count()).select_from(Podcast).where(*conditions)) or 0
    order = {
        "newest": Podcast.created_at.desc(),
        "oldest": Podcast.created_at.asc(),
        "title": func.lower(Podcast.title).asc(),
        "duration": Podcast.duration_seconds.desc(),
    }[sort]
    rows = session.scalars(
        select(Podcast).where(*conditions).options(selectinload(Podcast.jobs), selectinload(Podcast.summary))
        .order_by(order, Podcast.id).offset((page - 1) * page_size).limit(page_size)
    ).all()
    return PodcastList(items=[svc.to_podcast_out(p, p.summary) for p in rows], total=total, page=page,
                       page_size=page_size)


@router.get("/stats", response_model=StatsOut, summary="Dashboard statistics")
def stats(user: CurrentUser, session: SessionDep) -> StatsOut:
    counts = dict(session.execute(
        select(Podcast.status, func.count()).where(Podcast.user_id == user.id).group_by(Podcast.status)
    ).all())
    total = sum(counts.values())
    duration = session.scalar(
        select(func.coalesce(func.sum(Podcast.duration_seconds), 0.0))
        .where(Podcast.user_id == user.id, Podcast.status == PodcastStatus.COMPLETED)
    ) or 0.0
    words = session.scalar(
        select(func.coalesce(func.sum(Transcript.word_count), 0)).join(Podcast, Podcast.id == Transcript.podcast_id)
        .where(Podcast.user_id == user.id)
    ) or 0
    today = utcnow().date()
    start = today - timedelta(days=13)
    recent = session.scalars(
        select(Podcast.created_at).where(Podcast.user_id == user.id, Podcast.created_at >= utcnow() - timedelta(days=14))
    ).all()
    per_day: dict[str, int] = {}
    for created in recent:
        key = created.date().isoformat()
        per_day[key] = per_day.get(key, 0) + 1
    activity = [ActivityPoint(date=(start + timedelta(days=i)).isoformat(),
                              count=per_day.get((start + timedelta(days=i)).isoformat(), 0)) for i in range(14)]
    return StatsOut(
        total=total,
        completed=counts.get(PodcastStatus.COMPLETED, 0),
        failed=counts.get(PodcastStatus.FAILED, 0),
        processing=sum(counts.get(s, 0) for s in PodcastStatus.in_progress()),
        total_duration_seconds=float(duration),
        total_words=int(words),
        activity=activity,
    )


@router.post("/upload", response_model=PodcastOut, status_code=status.HTTP_202_ACCEPTED,
             summary="Upload an audio file for processing")
def upload_podcast(
    request: Request,
    user: CurrentUser,
    session: SessionDep,
    container: ContainerDep,
    file: Annotated[UploadFile, File(description="Audio file (mp3, wav, m4a, ...)")],
    title: Annotated[str | None, Form(max_length=300)] = None,
) -> PodcastOut:
    podcast = svc.create_from_upload(
        session, user=user, settings=container.settings, storage=container.storage, fileobj=file.file,
        filename=file.filename or "audio", content_type=file.content_type, title=title,
    )
    session.refresh(podcast, ["jobs"])
    return svc.to_podcast_out(podcast)


@router.post("/process-url", response_model=PodcastOut, status_code=status.HTTP_202_ACCEPTED,
             summary="Process a public audio URL or an RSS episode")
def process_url(body: ProcessUrlRequest, user: CurrentUser, session: SessionDep, container: ContainerDep) -> PodcastOut:
    podcast = svc.create_from_url(
        session, user=user, settings=container.settings, url=body.url, title=body.title,
        source_type=body.source_type, feed_title=body.feed_title, description=body.description,
        published_at=body.published_at,
        resolver=container.resolver,
    )
    session.refresh(podcast, ["jobs"])
    return svc.to_podcast_out(podcast)


@router.get("/{podcast_id}", response_model=PodcastOut, summary="Podcast details")
def get_podcast(podcast_id: uuid.UUID, user: CurrentUser, session: SessionDep) -> PodcastOut:
    podcast = svc.get_owned_podcast(session, user, podcast_id)
    return svc.to_podcast_out(podcast, podcast.summary)


@router.patch("/{podcast_id}", response_model=PodcastOut, summary="Rename a podcast")
def update_podcast(podcast_id: uuid.UUID, body: PodcastUpdate, user: CurrentUser, session: SessionDep) -> PodcastOut:
    podcast = svc.get_owned_podcast(session, user, podcast_id)
    podcast.title = " ".join(body.title.split())
    podcast.title_source = "user"
    session.flush()
    return svc.to_podcast_out(podcast, podcast.summary)


@router.delete("/{podcast_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Delete a podcast with its transcript, summary and audio")
def delete_podcast(podcast_id: uuid.UUID, user: CurrentUser, session: SessionDep, container: ContainerDep) -> None:
    podcast = svc.get_owned_podcast(session, user, podcast_id)
    svc.delete_podcast(session, container.storage, podcast)


@router.get("/{podcast_id}/status", response_model=StatusOut, summary="Processing status (poll this)")
def get_status(podcast_id: uuid.UUID, user: CurrentUser, session: SessionDep) -> StatusOut:
    return svc.build_status(svc.get_owned_podcast(session, user, podcast_id))


@router.post("/{podcast_id}/retry", response_model=StatusOut, status_code=status.HTTP_202_ACCEPTED,
             summary="Retry a failed podcast (resumes from saved progress)")
def retry(podcast_id: uuid.UUID, user: CurrentUser, session: SessionDep, container: ContainerDep) -> StatusOut:
    podcast = svc.get_owned_podcast(session, user, podcast_id)
    if podcast.status != PodcastStatus.FAILED:
        raise ConflictError("Only failed podcasts can be retried.", code="not_failed")
    requeue_failed(session, podcast, container.settings.job_max_attempts)
    session.flush()
    session.refresh(podcast, ["jobs"])
    return svc.build_status(podcast)


@router.get("/{podcast_id}/transcript", response_model=TranscriptOut, summary="Transcript with timestamps")
def get_transcript(podcast_id: uuid.UUID, user: CurrentUser, session: SessionDep) -> TranscriptOut:
    podcast = svc.get_owned_podcast(session, user, podcast_id, load_jobs=False)
    transcript = session.scalar(
        select(Transcript).where(Transcript.podcast_id == podcast.id).options(selectinload(Transcript.segments))
    )
    if transcript is None:
        raise NotFoundError("The transcript is not available yet.", code="transcript_not_ready")
    return TranscriptOut(
        podcast_id=podcast.id, language=transcript.language, provider=transcript.provider, model=transcript.model,
        word_count=transcript.word_count, speaker_count=transcript.speaker_count,
        segments=[SegmentOut.model_validate(s) for s in transcript.segments],
    )


@router.get("/{podcast_id}/summary", response_model=SummaryOut, summary="Structured AI summary with chapters")
def get_summary(podcast_id: uuid.UUID, user: CurrentUser, session: SessionDep) -> SummaryOut:
    podcast = svc.get_owned_podcast(session, user, podcast_id, load_jobs=False)
    summary = session.scalar(select(Summary).where(Summary.podcast_id == podcast.id))
    if summary is None:
        raise NotFoundError("The summary is not available yet.", code="summary_not_ready")
    return SummaryOut(
        podcast_id=podcast.id,
        short_summary=summary.short_summary,
        detailed_summary=summary.detailed_summary,
        key_takeaways=summary.key_takeaways or [],
        bullet_points=summary.bullet_points or [],
        keywords=summary.keywords or [],
        topics=summary.topics or [],
        quotes=[QuoteOut(**q) for q in summary.quotes or []],
        actionable_insights=[InsightOut(**i) for i in summary.actionable_insights or []],
        chapters=[ChapterOut.model_validate(c) for c in podcast.chapters],
        language=summary.language,
        provider=summary.provider,
        model=summary.model,
        strategy=summary.strategy,
        meta=summary.meta or {},
        created_at=summary.created_at,
    )


@router.get("/{podcast_id}/audio-url", response_model=AudioUrlOut, summary="Short-lived audio playback URL")
def audio_url(podcast_id: uuid.UUID, user: CurrentUser, session: SessionDep, container: ContainerDep) -> AudioUrlOut:
    podcast = svc.get_owned_podcast(session, user, podcast_id, load_jobs=False)
    if not podcast.storage_key:
        raise AppError("The audio is not available yet.", code="audio_not_ready", status_code=409)
    return AudioUrlOut(url=container.storage.playback_url(podcast.storage_key),
                       expires_in=container.settings.media_url_ttl_seconds, mime_type=podcast.mime_type)
