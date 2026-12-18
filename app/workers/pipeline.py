"""The podcast processing pipeline executed by workers.

Stages: downloading (URL sources) -> validating -> preprocessing -> transcribing -> summarizing -> completed.
Each stage persists its result, so a job interrupted at any point resumes without repeating finished work.
"""

from __future__ import annotations

import logging
import mimetypes
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select

from app.core.config import Settings
from app.core.database import Database, utcnow
from app.models import (
    Chapter,
    JobStatus,
    Podcast,
    PodcastStatus,
    ProcessingJob,
    Summary,
    TitleSource,
    Transcript,
    TranscriptSegment,
    UserSettings,
)
from app.services import audio
from app.services.ingestion import SafeFetcher, SourceError
from app.services.llm.base import InvalidLLMOutput, LLMClient
from app.services.retry import DeferJobError, PermanentJobError, ProviderError
from app.services.storage import Storage
from app.services.summarization import SegmentRef, Summarizer
from app.services.transcription import Transcriber, TranscriptionJob
from app.utils.text import word_count

logger = logging.getLogger(__name__)

# Share of the overall progress bar for each stage: (start, end).
STAGE_RANGES: dict[str, tuple[float, float]] = {
    PodcastStatus.DOWNLOADING: (0.0, 0.1),
    PodcastStatus.VALIDATING: (0.1, 0.15),
    PodcastStatus.PREPROCESSING: (0.15, 0.22),
    PodcastStatus.TRANSCRIBING: (0.22, 0.6),
    PodcastStatus.SUMMARIZING: (0.6, 0.99),
}
MAX_DEFERRALS = 8


class PodcastGone(Exception):
    """The podcast was deleted while processing."""


class LostLock(Exception):
    """Another worker took over this job (e.g. after a restart)."""


@dataclass
class PipelineDeps:
    settings: Settings
    db: Database
    storage: Storage
    transcriber_factory: Callable[[], Transcriber]
    llm_factory: Callable[[], LLMClient]
    fetcher_factory: Callable[[], SafeFetcher]


def _ext_for(mime: str | None, fallback_name: str | None) -> str:
    if fallback_name and "." in fallback_name:
        ext = fallback_name.rsplit(".", 1)[-1].lower()
        if ext.isalnum() and len(ext) <= 5:
            return ext
    if mime:
        guessed = mimetypes.guess_extension(mime) or ""
        if guessed:
            return guessed.lstrip(".")
    return "audio"


def storage_key_for(user_id: uuid.UUID, podcast_id: uuid.UUID, ext: str) -> str:
    return f"podcasts/{user_id}/{podcast_id}/audio.{ext}"


class JobRunner:
    def __init__(self, deps: PipelineDeps, job_id: uuid.UUID, worker_id: str, work_dir: Path):
        self.deps = deps
        self.db = deps.db
        self.settings = deps.settings
        self.job_id = job_id
        self.worker_id = worker_id
        self.work_dir = work_dir
        self._stage: str | None = None
        self._last_progress_write = 0.0

    # --- persistence helpers -------------------------------------------------------------

    def _locked_job(self, s) -> tuple[ProcessingJob, Podcast]:
        job = s.get(ProcessingJob, self.job_id)
        if job is None:
            raise PodcastGone()
        if job.locked_by != self.worker_id or job.status != JobStatus.RUNNING:
            raise LostLock()
        podcast = s.get(Podcast, job.podcast_id)
        if podcast is None:
            raise PodcastGone()
        return job, podcast

    def set_stage(self, stage: str, detail: str | None = None) -> None:
        with self.db.session() as s:
            job, podcast = self._locked_job(s)
            now = utcnow().isoformat()
            history = [dict(h) for h in (job.stage_history or [])]
            for h in history:
                if h.get("finished_at") is None:
                    h["finished_at"] = now
            history.append({"stage": stage, "started_at": now, "finished_at": None})
            job.stage_history = history
            job.stage = stage
            job.progress = STAGE_RANGES.get(stage, (job.progress, job.progress))[0]
            job.progress_detail = detail
            podcast.status = stage
        self._stage = stage

    def report(self, fraction: float, detail: str) -> None:
        """Progress within the current stage (0..1). Writes are throttled."""
        now = time.monotonic()
        if now - self._last_progress_write < 1.0 and fraction < 1.0:
            return
        self._last_progress_write = now
        start, end = STAGE_RANGES.get(self._stage or "", (0.0, 0.0))
        with self.db.session() as s:
            job, _ = self._locked_job(s)
            job.progress = round(start + (end - start) * max(0.0, min(1.0, fraction)), 4)
            job.progress_detail = detail[:200]

    def checkpoint(self) -> dict[str, Any]:
        with self.db.session() as s:
            job, _ = self._locked_job(s)
            return dict(job.checkpoint or {})

    def save_checkpoint(self, key: str, value: Any) -> None:
        with self.db.session() as s:
            job, _ = self._locked_job(s)
            data = dict(job.checkpoint or {})
            data[key] = value
            job.checkpoint = data

    # --- stages -------------------------------------------------------------------------------

    def run(self) -> None:
        with self.db.session() as s:
            job, podcast = self._locked_job(s)
            snapshot = {
                "podcast_id": podcast.id, "user_id": podcast.user_id, "source_type": podcast.source_type,
                "source_url": podcast.source_url, "storage_key": podcast.storage_key,
                "mime_type": podcast.mime_type, "original_filename": podcast.original_filename,
                "duration": podcast.duration_seconds, "title": podcast.title,
                "has_transcript": s.scalar(select(Transcript.id).where(Transcript.podcast_id == podcast.id)) is not None,
            }
            user_settings = s.get(UserSettings, podcast.user_id)
            summary_language = user_settings.summary_language if user_settings else "auto"

        # Fail fast on missing configuration before doing any work.
        transcriber = None if snapshot["has_transcript"] else self.deps.transcriber_factory()
        llm = self.deps.llm_factory()

        local_audio = self.work_dir / "source"
        if snapshot["storage_key"] is None:
            self._download(snapshot, local_audio)
        elif not snapshot["has_transcript"] or snapshot["duration"] is None:
            self.deps.storage.download_to(snapshot["storage_key"], local_audio)

        if snapshot["duration"] is None or not snapshot["has_transcript"]:
            self.set_stage(PodcastStatus.VALIDATING, "Checking the audio stream")
            info = audio.probe(local_audio)
            max_seconds = self.settings.max_duration_minutes * 60
            if info.duration > max_seconds:
                raise PermanentJobError(
                    f"The podcast is {info.duration / 60:.0f} minutes long; the limit is "
                    f"{self.settings.max_duration_minutes} minutes."
                )
            if info.duration < 1:
                raise PermanentJobError("The audio is too short to summarize.")
            snapshot["duration"] = info.duration
            with self.db.session() as s:
                _, podcast = self._locked_job(s)
                podcast.duration_seconds = info.duration
            self.report(1.0, f"Valid {info.codec} audio, {info.duration / 60:.1f} minutes")

        if not snapshot["has_transcript"]:
            assert transcriber is not None
            self._transcribe(transcriber, snapshot, local_audio)

        self._summarize(llm, snapshot, summary_language)
        self._complete()

    def _download(self, snapshot: dict[str, Any], dest: Path) -> None:
        self.set_stage(PodcastStatus.DOWNLOADING, "Downloading audio from the source")
        fetcher = self.deps.fetcher_factory()
        try:
            def progress(done: int, total: int | None) -> None:
                if total:
                    self.report(done / total, f"Downloaded {done / 1_048_576:.1f} of {total / 1_048_576:.1f} MB")
                else:
                    self.report(0.5, f"Downloaded {done / 1_048_576:.1f} MB")

            size, digest, content_type = fetcher.download_to(
                snapshot["source_url"], dest, self.settings.max_upload_bytes, on_progress=progress
            )
        finally:
            fetcher.close()
        ext = _ext_for(content_type, snapshot["source_url"].split("?")[0].rsplit("/", 1)[-1])
        key = storage_key_for(snapshot["user_id"], snapshot["podcast_id"], ext)
        mime = content_type if content_type and content_type.startswith(("audio/", "video/")) else (
            mimetypes.guess_type(f"x.{ext}")[0] or "application/octet-stream")
        self.deps.storage.save_file(key, dest, mime)
        with self.db.session() as s:
            _, podcast = self._locked_job(s)
            podcast.storage_key = key
            podcast.file_size = size
            podcast.mime_type = mime
        snapshot.update({"storage_key": key, "mime_type": mime})

    def _transcribe(self, transcriber: Transcriber, snapshot: dict[str, Any], local_audio: Path) -> None:
        chunks = None
        self.set_stage(PodcastStatus.PREPROCESSING, "Preparing audio for transcription")
        if transcriber.needs_preprocessing:
            self.report(0.1, "Converting to 16 kHz mono and splitting into chunks")
            chunks = audio.normalize_and_split(local_audio, self.work_dir / "chunks", self.settings.groq_chunk_seconds)
            self.report(1.0, f"Prepared {len(chunks)} audio chunk(s)")
        remote_url = self.deps.storage.remote_url(snapshot["storage_key"]) if snapshot["storage_key"] else None

        self.set_stage(PodcastStatus.TRANSCRIBING, f"Transcribing with {transcriber.name} ({transcriber.model})")
        result = transcriber.transcribe(TranscriptionJob(
            audio_path=local_audio,
            work_dir=self.work_dir,
            duration=snapshot["duration"] or 0,
            mime_type=snapshot["mime_type"],
            remote_url=remote_url,
            chunks=chunks,
            checkpoint=self.checkpoint().get("transcription") or {},
            save_checkpoint=lambda cp: self.save_checkpoint("transcription", cp),
            report_progress=self.report,
        ))
        if not result.segments:
            raise PermanentJobError("No speech was detected in this audio, so there is nothing to summarize.")

        with self.db.session() as s:
            _, podcast = self._locked_job(s)
            if s.scalar(select(Transcript.id).where(Transcript.podcast_id == podcast.id)) is None:
                full_text = "\n".join(seg.text for seg in result.segments)
                speakers = {seg.speaker for seg in result.segments if seg.speaker}
                transcript = Transcript(
                    podcast_id=podcast.id, language=result.language, provider=result.provider, model=result.model,
                    word_count=word_count(full_text), speaker_count=len(speakers), full_text=full_text,
                )
                transcript.segments = [
                    TranscriptSegment(idx=i, start=round(seg.start, 3), end=round(seg.end, 3),
                                      speaker=seg.speaker, text=seg.text)
                    for i, seg in enumerate(result.segments)
                ]
                s.add(transcript)
                podcast.language = result.language
                if not podcast.duration_seconds and result.duration:
                    podcast.duration_seconds = result.duration
            job, _ = self._locked_job(s)
            data = dict(job.checkpoint or {})
            data.pop("transcription", None)  # transcript is persisted; chunk results no longer needed
            job.checkpoint = data
        self.report(1.0, f"Transcribed {len(result.segments)} segments")

    def _summarize(self, llm: LLMClient, snapshot: dict[str, Any], summary_language: str) -> None:
        with self.db.session() as s:
            _, podcast = self._locked_job(s)
            if s.scalar(select(Summary.id).where(Summary.podcast_id == podcast.id)) is not None:
                return
            transcript = s.scalar(select(Transcript).where(Transcript.podcast_id == podcast.id))
            assert transcript is not None
            segments = [SegmentRef(idx=seg.idx, start=seg.start, end=seg.end, text=seg.text, speaker=seg.speaker)
                        for seg in transcript.segments]
            language = transcript.language
            duration = podcast.duration_seconds
            title = podcast.title

        self.set_stage(PodcastStatus.SUMMARIZING, f"Generating summary with {llm.provider}")
        summarizer = Summarizer(llm, self.settings)
        result = summarizer.summarize(
            segments=segments, title=title, duration=duration, language=language,
            summary_language=summary_language,
            checkpoint=self.checkpoint().get("summary") or {},
            save_checkpoint=lambda cp: self.save_checkpoint("summary", cp),
            report_progress=self.report,
        )

        with self.db.session() as s:
            _, podcast = self._locked_job(s)
            s.add(Summary(
                podcast_id=podcast.id, short_summary=result.short_summary, detailed_summary=result.detailed_summary,
                key_takeaways=result.key_takeaways, bullet_points=result.bullet_points, keywords=result.keywords,
                topics=result.topics, quotes=result.quotes, actionable_insights=result.actionable_insights,
                language=summary_language if summary_language != "auto" else language,
                provider=result.provider, model=result.model, strategy=result.strategy, meta=result.meta,
            ))
            for i, ch in enumerate(result.chapters):
                s.add(Chapter(podcast_id=podcast.id, idx=i, title=ch["title"], summary=ch["summary"],
                              start_seconds=ch["start_seconds"], end_seconds=ch["end_seconds"]))
            if podcast.title_source == TitleSource.FILE and result.title:
                podcast.title = result.title
                podcast.title_source = TitleSource.AI

    def _complete(self) -> None:
        with self.db.session() as s:
            job, podcast = self._locked_job(s)
            now = utcnow()
            history = [dict(h) for h in (job.stage_history or [])]
            for h in history:
                if h.get("finished_at") is None:
                    h["finished_at"] = now.isoformat()
            history.append({"stage": PodcastStatus.COMPLETED, "started_at": now.isoformat(), "finished_at": now.isoformat()})
            job.stage_history = history
            job.status = JobStatus.COMPLETED
            job.stage = PodcastStatus.COMPLETED
            job.progress = 1.0
            job.progress_detail = "Summary ready"
            job.finished_at = now
            job.locked_by = None
            job.last_error = None
            job.checkpoint = {}
            podcast.status = PodcastStatus.COMPLETED
            podcast.completed_at = now
            podcast.error_message = None


# --- error handling -------------------------------------------------------------------------

def user_message_for(exc: Exception) -> str:
    if isinstance(exc, (audio.AudioError, PermanentJobError)):
        return str(exc)
    if isinstance(exc, SourceError):
        return exc.message
    if isinstance(exc, InvalidLLMOutput):
        return f"The AI model could not produce a valid summary. Please retry. ({exc})"[:400]
    if isinstance(exc, ProviderError):
        if exc.quota:
            return "The AI service's daily free quota is used up. Please retry later (quotas reset daily)."
        if exc.status in (401, 403):
            return str(exc)
        return f"An AI service returned an error{f' (HTTP {exc.status})' if exc.status else ''}. Please retry."
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
        return "A network error occurred while contacting an external service. Please retry."
    return "An unexpected error occurred during processing. Please retry."


def _is_permanent(exc: Exception) -> bool:
    if isinstance(exc, (audio.AudioError, PermanentJobError, SourceError, InvalidLLMOutput)):
        return True
    if isinstance(exc, ProviderError):
        return not exc.retryable or exc.quota
    return False


def _finish_with_error(deps: PipelineDeps, job_id: uuid.UUID, worker_id: str, exc: Exception) -> None:
    with deps.db.session() as s:
        job = s.get(ProcessingJob, job_id)
        if job is None or job.locked_by != worker_id:
            return
        podcast = s.get(Podcast, job.podcast_id)
        now = utcnow()
        job.locked_by = None
        if isinstance(exc, DeferJobError):
            deferrals = int((job.checkpoint or {}).get("deferrals", 0)) + 1
            if deferrals <= MAX_DEFERRALS:
                data = dict(job.checkpoint or {})
                data["deferrals"] = deferrals
                job.checkpoint = data
                job.status = JobStatus.QUEUED
                job.attempts = max(0, job.attempts - 1)  # waiting for a rate limit is not a failed attempt
                job.run_after = now + timedelta(seconds=exc.delay)
                job.progress_detail = f"Provider rate limit reached - resuming in about {max(1, round(exc.delay / 60))} min"
                logger.info("Job %s deferred for %.0fs", job_id, exc.delay)
                return
        permanent = _is_permanent(exc)
        message = user_message_for(exc)
        job.last_error = f"{type(exc).__name__}: {exc}"[:2000]
        if not permanent and job.attempts < job.max_attempts:
            delay = 30 * (2 ** (job.attempts - 1))
            job.status = JobStatus.QUEUED
            job.run_after = now + timedelta(seconds=delay)
            job.progress_detail = f"Temporary problem - retrying automatically in {delay}s (attempt {job.attempts + 1} of {job.max_attempts})"
            logger.warning("Job %s will retry in %ss: %s", job_id, delay, exc)
            return
        history = [dict(h) for h in (job.stage_history or [])]
        for h in history:
            if h.get("finished_at") is None:
                h["finished_at"] = now.isoformat()
                h["failed"] = True
        job.stage_history = history
        job.status = JobStatus.FAILED
        job.finished_at = now
        job.progress_detail = None
        if podcast:
            podcast.status = PodcastStatus.FAILED
            podcast.error_message = message
        logger.error("Job %s failed: %s", job_id, exc)


def process_job(deps: PipelineDeps, job_id: uuid.UUID, worker_id: str) -> None:
    work_dir = Path(tempfile.mkdtemp(prefix="podcast-job-"))
    try:
        JobRunner(deps, job_id, worker_id, work_dir).run()
        logger.info("Job %s completed", job_id)
    except (PodcastGone, LostLock) as exc:
        logger.info("Job %s stopped: %s", job_id, type(exc).__name__)
    except Exception as exc:  # noqa: BLE001 - every failure must be recorded on the job
        if not isinstance(exc, (audio.AudioError, PermanentJobError, SourceError, DeferJobError, ProviderError,
                                InvalidLLMOutput)):
            logger.exception("Unexpected error in job %s", job_id)
        try:
            _finish_with_error(deps, job_id, worker_id, exc)
        except Exception:  # pragma: no cover
            logger.exception("Could not record failure for job %s", job_id)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
