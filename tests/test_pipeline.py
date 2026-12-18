"""End-to-end processing through the worker with fake AI providers: stages, grounding, retries, resume."""

from datetime import timedelta

from sqlalchemy import select

from app.core.database import utcnow
from app.models import JobStatus, ProcessingJob
from app.services.audio import AudioError
from app.services.llm.base import InvalidLLMOutput
from app.services.retry import DeferJobError, ProviderError
from app.workers import queue
from tests.conftest import run_worker_once, upload


def _process(client, auth, container, sample_mp3, **kw):
    pid = upload(client, auth, sample_mp3, **kw).json()["id"]
    assert run_worker_once(container)
    return pid


def test_full_pipeline_produces_grounded_summary(client, auth, container, sample_mp3, fakes):
    pid = _process(client, auth, container, sample_mp3)

    status = client.get(f"/api/podcasts/{pid}/status", headers=auth).json()
    assert status["status"] == "completed" and status["is_terminal"] and status["progress"] == 1.0
    assert all(s["state"] == "done" for s in status["stages"]), status["stages"]

    podcast = client.get(f"/api/podcasts/{pid}", headers=auth).json()
    assert podcast["title"] == "Study Habits That Actually Work"  # filename title replaced by AI title
    assert podcast["duration_seconds"] > 3 and podcast["language"] == "en"

    transcript = client.get(f"/api/podcasts/{pid}/transcript", headers=auth).json()
    assert transcript["speaker_count"] == 2 and len(transcript["segments"]) == 7
    assert transcript["segments"][1]["speaker"] == "Speaker 2"

    summary = client.get(f"/api/podcasts/{pid}/summary", headers=auth).json()
    assert summary["strategy"] == "single_pass"
    assert summary["key_takeaways"] == ["Avoid cramming", "Use spaced repetition", "Protect your sleep"]  # deduped

    # Chapters: timestamps come from real segments; invalid segment ids are dropped.
    chapters = summary["chapters"]
    assert [c["title"] for c in chapters] == ["Introduction", "Spaced repetition", "Sleep and learning"]
    assert [c["start_seconds"] for c in chapters] == [0.0, 21.0, 48.0]
    assert chapters[0]["end_seconds"] == 21.0

    # Quotes: verbatim ones kept (with real timestamps), fabricated quote dropped.
    quotes = summary["quotes"]
    assert len(quotes) == 2
    assert quotes[0]["start_seconds"] == 60.0 and quotes[0]["speaker"] == "Speaker 2"
    assert all("Einstein" not in q["text"] for q in quotes)
    assert summary["meta"]["dropped_quotes"] == 1

    # Insights: a valid podcast citation keeps its origin; an invalid one is relabelled as AI.
    insights = summary["actionable_insights"]
    assert insights[0]["origin"] == "podcast" and insights[0]["start_seconds"] == 35.0
    assert {i["text"]: i["origin"] for i in insights}["Sleep at least eight hours."] == "ai"
    assert summary["meta"]["relabelled_insights"] == 1

    # Prompt is grounded: system prompt forbids outside knowledge, transcript is labelled with segment ids.
    call = fakes["llm"].calls[0]
    assert "ONLY information stated in the transcript" in call["system"]
    assert "[S0 | 00:00 | Speaker 1]" in call["prompt"]


def test_user_title_is_kept(client, auth, container, sample_mp3):
    pid = _process(client, auth, container, sample_mp3, title="Episode 12")
    assert client.get(f"/api/podcasts/{pid}", headers=auth).json()["title"] == "Episode 12"


def test_summary_language_setting_reaches_prompt(client, auth, container, sample_mp3, fakes):
    client.put("/api/users/me/settings", headers=auth, json={"summary_language": "Hindi"})
    _process(client, auth, container, sample_mp3)
    assert "Write every field in Hindi" in fakes["llm"].calls[0]["system"]


def test_stats_and_transcript_search(client, auth, container, sample_mp3):
    pid = _process(client, auth, container, sample_mp3)
    stats = client.get("/api/podcasts/stats", headers=auth).json()
    assert stats["total"] == 1 and stats["completed"] == 1 and stats["total_words"] > 50
    assert len(stats["activity"]) == 14 and stats["activity"][-1]["count"] == 1
    hits = client.get("/api/search", headers=auth, params={"q": "SPACED repetition"}).json()["hits"]
    assert len(hits) == 1 and hits[0]["podcast_id"] == pid and hits[0]["start"] == 21.0


def test_permanent_failure_then_retry_resumes(client, auth, container, sample_mp3, fakes):
    fakes["transcriber"].error = AudioError("No audio stream was found in the file.")
    pid = _process(client, auth, container, sample_mp3)
    status = client.get(f"/api/podcasts/{pid}/status", headers=auth).json()
    assert status["status"] == "failed"
    assert status["error_message"] == "No audio stream was found in the file."
    assert any(s["state"] == "failed" for s in status["stages"])
    assert client.get(f"/api/podcasts/{pid}/summary", headers=auth).status_code == 404

    fakes["transcriber"].error = None
    r = client.post(f"/api/podcasts/{pid}/retry", headers=auth)
    assert r.status_code == 202 and r.json()["status"] == "queued"
    assert client.post(f"/api/podcasts/{pid}/retry", headers=auth).status_code == 409  # not failed anymore
    assert run_worker_once(container)
    assert client.get(f"/api/podcasts/{pid}/status", headers=auth).json()["status"] == "completed"


def test_summary_failure_retry_does_not_repeat_transcription(client, auth, container, sample_mp3, fakes):
    fakes["llm"].fail_on_call = lambda n: InvalidLLMOutput("bad json") if n < 2 else None
    pid = _process(client, auth, container, sample_mp3)
    assert client.get(f"/api/podcasts/{pid}", headers=auth).json()["status"] == "failed"
    assert fakes["transcriber"].calls == 1
    client.post(f"/api/podcasts/{pid}/retry", headers=auth)
    assert run_worker_once(container)
    assert client.get(f"/api/podcasts/{pid}", headers=auth).json()["status"] == "completed"
    assert fakes["transcriber"].calls == 1  # transcript was persisted and reused


def test_transient_error_is_retried_automatically(client, auth, container, sample_mp3, fakes):
    fakes["transcriber"].error = ProviderError("Deepgram temporary error 503", retryable=True, status=503)
    pid = _process(client, auth, container, sample_mp3)
    with container.db.session() as s:
        job = s.scalar(select(ProcessingJob))
        assert job.status == JobStatus.QUEUED and job.attempts == 1 and job.run_after > utcnow()
        job.run_after = utcnow() - timedelta(seconds=1)
    assert client.get(f"/api/podcasts/{pid}", headers=auth).json()["status"] != "failed"
    fakes["transcriber"].error = None
    assert run_worker_once(container)
    assert client.get(f"/api/podcasts/{pid}", headers=auth).json()["status"] == "completed"


def test_job_fails_after_max_attempts(client, auth, container, sample_mp3, fakes):
    fakes["transcriber"].error = ProviderError("503", retryable=True, status=503)
    pid = upload(client, auth, sample_mp3).json()["id"]
    for _ in range(3):
        with container.db.session() as s:
            for job in s.scalars(select(ProcessingJob)):
                job.run_after = utcnow() - timedelta(seconds=1)
        run_worker_once(container)
    body = client.get(f"/api/podcasts/{pid}", headers=auth).json()
    assert body["status"] == "failed" and "Please retry" in body["error_message"]


def test_rate_limit_defers_job_without_consuming_attempt(client, auth, container, sample_mp3, fakes):
    fakes["transcriber"].error = DeferJobError("rate limited", delay=600)
    pid = _process(client, auth, container, sample_mp3)
    with container.db.session() as s:
        job = s.scalar(select(ProcessingJob))
        assert job.status == JobStatus.QUEUED and job.attempts == 0
        assert job.run_after > utcnow() + timedelta(seconds=500)
    status = client.get(f"/api/podcasts/{pid}/status", headers=auth).json()
    assert "rate limit" in status["progress_detail"].lower()
    assert queue.claim_next(container.db, "w") is None  # not runnable yet


def test_missing_api_key_fails_fast_with_clear_message(client, auth, container, sample_mp3):
    from app.services.retry import PermanentJobError

    def no_key():
        raise PermanentJobError("Transcription is not configured: DEEPGRAM_API_KEY is missing on the server.")

    container.pipeline_deps.transcriber_factory = no_key
    pid = _process(client, auth, container, sample_mp3)
    body = client.get(f"/api/podcasts/{pid}", headers=auth).json()
    assert body["status"] == "failed" and "DEEPGRAM_API_KEY" in body["error_message"]


def test_stale_running_job_is_recovered(client, auth, container, sample_mp3):
    upload(client, auth, sample_mp3)
    job_id = queue.claim_next(container.db, "crashed-worker")
    with container.db.session() as s:
        s.get(ProcessingJob, job_id).heartbeat_at = utcnow() - timedelta(minutes=10)
    assert queue.recover_stale(container.db, stale_seconds=90) == 1
    assert run_worker_once(container, "new-worker")
    with container.db.session() as s:
        assert s.get(ProcessingJob, job_id).status == JobStatus.COMPLETED


def test_concurrent_claim_is_exclusive(client, auth, container, sample_mp3):
    upload(client, auth, sample_mp3)
    assert queue.claim_next(container.db, "a") is not None
    assert queue.claim_next(container.db, "b") is None


def test_worker_that_lost_its_lock_stops_writing(client, auth, container, sample_mp3):
    from app.workers.pipeline import process_job

    pid = upload(client, auth, sample_mp3).json()["id"]
    job_id = queue.claim_next(container.db, "old-worker")
    with container.db.session() as s:
        s.get(ProcessingJob, job_id).locked_by = "new-worker"
    process_job(container.pipeline_deps, job_id, "old-worker")
    assert client.get(f"/api/podcasts/{pid}", headers=auth).json()["status"] == "queued"


def test_deleting_podcast_during_processing_is_safe(client, auth, container, sample_mp3, fakes):
    pid = upload(client, auth, sample_mp3).json()["id"]
    job_id = queue.claim_next(container.db, "w1")
    original = fakes["transcriber"].transcribe

    def delete_then_transcribe(job):
        client.delete(f"/api/podcasts/{pid}", headers=auth)
        return original(job)

    fakes["transcriber"].transcribe = delete_then_transcribe
    from app.workers.pipeline import process_job

    process_job(container.pipeline_deps, job_id, "w1")  # must not raise
    assert client.get(f"/api/podcasts/{pid}", headers=auth).status_code == 404


def test_long_transcript_uses_resumable_map_reduce(client, auth, container, sample_mp3, fakes):
    container.settings.summary_single_pass_max_tokens = 60
    container.settings.summary_chunk_tokens = 70
    # Fail on the 3rd LLM call (2nd chunk) twice -> job fails; retry must reuse chunk 1.
    fakes["llm"].fail_on_call = lambda n: InvalidLLMOutput("glitch") if n in (1, 2) else None
    pid = _process(client, auth, container, sample_mp3)
    assert client.get(f"/api/podcasts/{pid}", headers=auth).json()["status"] == "failed"
    first_chunk_calls = [c for c in fakes["llm"].calls if "part 1 of" in c["prompt"]]
    assert len(first_chunk_calls) == 1

    client.post(f"/api/podcasts/{pid}/retry", headers=auth)
    assert run_worker_once(container)
    summary = client.get(f"/api/podcasts/{pid}/summary", headers=auth).json()
    assert summary["strategy"] == "map_reduce" and summary["meta"]["chunks"] >= 3
    assert len([c for c in fakes["llm"].calls if "part 1 of" in c["prompt"]]) == 1  # resumed, not repeated
    reduce_call = fakes["llm"].calls[-1]
    assert "NOTES (JSON)" in reduce_call["prompt"]
    later_part = next(c for c in fakes["llm"].calls if "part 2 of" in c["prompt"])
    assert "Part covering segments" in later_part["prompt"]  # rolling context from the previous part
