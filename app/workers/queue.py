"""Database-backed job queue: enqueue, atomic claim, heartbeat, stale-job recovery, completion."""

from __future__ import annotations

import logging
import uuid
from datetime import timedelta

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.core.database import Database, utcnow
from app.models import JobStatus, Podcast, PodcastStatus, ProcessingJob

logger = logging.getLogger(__name__)


def enqueue(session: Session, podcast: Podcast, max_attempts: int) -> ProcessingJob:
    job = ProcessingJob(podcast_id=podcast.id, status=JobStatus.QUEUED, stage="queued", max_attempts=max_attempts,
                        checkpoint={}, stage_history=[], run_after=utcnow())
    session.add(job)
    return job


def claim_next(db: Database, worker_id: str) -> uuid.UUID | None:
    """Atomically claim the oldest runnable job. Safe with several workers (optimistic UPDATE ... WHERE status)."""
    now = utcnow()
    with db.session() as s:
        candidates = s.scalars(
            select(ProcessingJob.id)
            .where(ProcessingJob.status == JobStatus.QUEUED, ProcessingJob.run_after <= now)
            .order_by(ProcessingJob.run_after, ProcessingJob.created_at)
            .limit(5)
        ).all()
        for job_id in candidates:
            result = s.execute(
                update(ProcessingJob)
                .where(ProcessingJob.id == job_id, ProcessingJob.status == JobStatus.QUEUED)
                .values(status=JobStatus.RUNNING, locked_by=worker_id, heartbeat_at=now,
                        attempts=ProcessingJob.attempts + 1)
            )
            if result.rowcount == 1:
                job = s.get(ProcessingJob, job_id)
                if job and job.started_at is None:
                    job.started_at = now
                return job_id
    return None


def heartbeat(db: Database, job_id: uuid.UUID, worker_id: str) -> bool:
    with db.session() as s:
        result = s.execute(
            update(ProcessingJob)
            .where(ProcessingJob.id == job_id, ProcessingJob.locked_by == worker_id,
                   ProcessingJob.status == JobStatus.RUNNING)
            .values(heartbeat_at=utcnow())
        )
        return result.rowcount == 1


def recover_stale(db: Database, stale_seconds: int) -> int:
    """Requeue (or fail) running jobs whose worker stopped sending heartbeats (crash, restart, spin-down)."""
    cutoff = utcnow() - timedelta(seconds=stale_seconds)
    recovered = 0
    with db.session() as s:
        stale = s.scalars(
            select(ProcessingJob).where(ProcessingJob.status == JobStatus.RUNNING, ProcessingJob.heartbeat_at < cutoff)
        ).all()
        for job in stale:
            podcast = s.get(Podcast, job.podcast_id)
            if job.attempts >= job.max_attempts:
                job.status = JobStatus.FAILED
                job.finished_at = utcnow()
                job.last_error = "Processing was interrupted too many times."
                if podcast:
                    podcast.status = PodcastStatus.FAILED
                    podcast.error_message = "Processing was interrupted repeatedly. Please retry."
            else:
                job.status = JobStatus.QUEUED
                job.run_after = utcnow()
                job.progress_detail = "Resuming after an interruption"
            job.locked_by = None
            recovered += 1
            logger.warning("Recovered stale job %s (attempt %d/%d)", job.id, job.attempts, job.max_attempts)
    return recovered


def release_jobs_of(db: Database, worker_ids: list[str]) -> int:
    """On graceful shutdown: hand this worker's running jobs back to the queue (attempt not counted)."""
    if not worker_ids:
        return 0
    with db.session() as s:
        jobs = s.scalars(select(ProcessingJob).where(ProcessingJob.status == JobStatus.RUNNING,
                                                     ProcessingJob.locked_by.in_(worker_ids))).all()
        for job in jobs:
            job.status = JobStatus.QUEUED
            job.locked_by = None
            job.attempts = max(0, job.attempts - 1)
            job.run_after = utcnow()
            job.progress_detail = "Server restarting - processing will resume automatically"
        return len(jobs)


def requeue_failed(session: Session, podcast: Podcast, max_attempts: int) -> ProcessingJob:
    """User-initiated retry: reuse the latest job (keeping checkpoints so finished work is not repeated)."""
    job = podcast.latest_job
    if job is None:
        job = enqueue(session, podcast, max_attempts)
    else:
        job.status = JobStatus.QUEUED
        job.attempts = 0
        job.max_attempts = max_attempts
        job.last_error = None
        job.locked_by = None
        job.run_after = utcnow()
        job.finished_at = None
        job.progress_detail = "Retry requested"
        # Keep finished stages for the timeline, drop the failed attempt's entry.
        job.stage_history = [h for h in (job.stage_history or []) if not h.get("failed")]
        job.stage = "queued"
    podcast.status = PodcastStatus.QUEUED
    podcast.error_message = None
    return job
