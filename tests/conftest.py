"""Shared fixtures. External AI providers are replaced by deterministic fakes; nothing calls the network."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.dependencies import build_container
from app.main import create_app
from app.services import audio
from app.services.llm.base import LLMResponse
from app.services.retry import ProviderError
from app.services.transcription.base import Segment, TranscriptionJob, TranscriptionResult
from app.workers import queue
from app.workers.pipeline import process_job

PUBLIC_IP = "93.184.215.14"

SAMPLE_SEGMENTS = [
    Segment(0.0, 9.5, "Welcome to the Learning Lab podcast, today we talk about building better study habits.", "Speaker 1"),
    Segment(9.5, 21.0, "Thanks for having me. The biggest mistake students make is cramming everything the night before.", "Speaker 2"),
    Segment(21.0, 35.0, "Spaced repetition works because your brain strengthens memories each time you recall them.", "Speaker 2"),
    Segment(35.0, 48.0, "So my advice is simple: review your notes for twenty minutes every day instead of five hours once.", "Speaker 2"),
    Segment(48.0, 60.0, "Let's switch to sleep. How much does sleep matter for learning?", "Speaker 1"),
    Segment(60.0, 75.0, "Sleep is when memories are consolidated, so never trade sleep for extra study time.", "Speaker 2"),
    Segment(75.0, 90.0, "That is a great place to end. Thank you for listening to the Learning Lab.", "Speaker 1"),
]


class FakeTranscriber:
    name = "fake-stt"
    model = "fake-model"
    supports_speakers = True
    needs_preprocessing = False

    def __init__(self, segments: list[Segment] | None = None, error: Exception | None = None):
        self.segments = segments if segments is not None else SAMPLE_SEGMENTS
        self.error = error
        self.calls = 0

    def transcribe(self, job: TranscriptionJob) -> TranscriptionResult:
        self.calls += 1
        assert job.audio_path.exists(), "pipeline must provide a local audio file"
        if self.error:
            raise self.error
        job.report_progress(0.5, "fake transcribing")
        return TranscriptionResult(
            segments=[Segment(s.start, s.end, s.text, s.speaker) for s in self.segments],
            language="en", provider="fake", model=self.model, duration=90.0,
        )


class FakeLLM:
    """Returns schema-shaped answers built from the segment ids present in the prompt."""

    provider = "fake-llm"

    def __init__(self, fail_times: int = 0, fail_on_call: Callable[[int], Exception | None] | None = None):
        self.calls: list[dict[str, Any]] = []
        self.fail_on_call = fail_on_call

    def generate_json(self, *, system: str, prompt: str, schema: dict[str, Any], max_output_tokens: int) -> LLMResponse:
        n = len(self.calls)
        self.calls.append({"system": system, "prompt": prompt, "schema": schema})
        if self.fail_on_call:
            err = self.fail_on_call(n)
            if err:
                raise err
        seg_ids = [int(x) for x in re.findall(r"\[S(\d+) \|", prompt)]
        first = seg_ids[0] if seg_ids else 0
        if "chunk_summary" in schema["properties"]:
            return LLMResponse(data={
                "chunk_summary": f"Part covering segments {first}..{seg_ids[-1] if seg_ids else 0}.",
                "key_points": ["Point A", "Point B"],
                "chapters": [{"start_segment": first, "title": f"Section from S{first}", "summary": "A section."}],
                "topics": ["Learning"], "keywords": ["spaced repetition"],
                "quotes": [{"segment": first, "text": "made up words that nobody said"}],
                "insights": [],
            }, model="fake-1")
        return LLMResponse(data={
            "title": "Study Habits That Actually Work",
            "short_summary": "A conversation about effective study habits, spaced repetition and sleep.",
            "detailed_summary": "The host and guest discuss cramming.\n\nThey then discuss sleep.",
            "key_takeaways": ["Avoid cramming", "Use spaced repetition", "Protect your sleep", "avoid cramming"],
            "bullet_points": ["Cramming is a common mistake", "Daily review beats long sessions"],
            "chapters": [
                {"start_segment": 0, "title": "Introduction", "summary": "The host introduces the topic."},
                {"start_segment": 2, "title": "Spaced repetition", "summary": "Why recall strengthens memory."},
                {"start_segment": 4, "title": "Sleep and learning", "summary": "Sleep consolidates memories."},
                {"start_segment": 99, "title": "Invalid", "summary": "Points to a segment that does not exist."},
            ],
            "keywords": ["study habits", "spaced repetition", "sleep", "cramming"],
            "topics": ["Learning science", "Productivity"],
            "quotes": [
                {"segment": 5, "text": "Sleep is when memories are consolidated, so never trade sleep for extra study time."},
                {"segment": 1, "text": "The biggest mistake students make is cramming everything the night before"},
                {"segment": 2, "text": "Einstein said imagination is more important than knowledge."},
            ],
            "actionable_insights": [
                {"text": "Review notes for twenty minutes every day.", "origin": "podcast", "segment": 3},
                {"text": "Sleep at least eight hours.", "origin": "podcast", "segment": 999},
                {"text": "Try a flashcard app to schedule reviews.", "origin": "ai", "segment": None},
            ],
        }, model="fake-1", input_tokens=100, output_tokens=50)


@pytest.fixture(scope="session")
def sample_mp3(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("audio") / "sample.mp3"
    audio.make_test_tone(path, seconds=4)
    return path


TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")  # set to run the suite against PostgreSQL


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        environment="test",
        database_url=TEST_DATABASE_URL or f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        local_storage_dir=str(tmp_path / "storage"),
        run_worker_in_process=False,
        jwt_secret="test-secret-that-is-long-enough-for-hs256-signing",
        transcription_provider="deepgram",
        deepgram_api_key="test-key",
        gemini_api_key="test-key",
        auth_rate_limit_per_minute=1000,
        public_base_url="http://testserver",
    )


@pytest.fixture
def fakes() -> dict[str, Any]:
    return {"transcriber": FakeTranscriber(), "llm": FakeLLM()}


@pytest.fixture
def container(settings, fakes):
    c = build_container(
        settings,
        transcriber_factory=lambda: fakes["transcriber"],
        llm_factory=lambda: fakes["llm"],
        resolver=lambda host: [PUBLIC_IP],
    )
    if not settings.is_sqlite:  # fresh schema per test on PostgreSQL
        import app.models  # noqa: F401
        from app.core.database import Base

        Base.metadata.drop_all(c.db.engine)
        Base.metadata.create_all(c.db.engine)
    yield c
    c.db.dispose()


@pytest.fixture
def client(settings, container):
    app = create_app(settings, container)
    with TestClient(app) as c:
        yield c


def register(client: TestClient, email: str = "student@example.com", password: str = "s3cure-pass",
             name: str = "Test Student") -> dict[str, str]:
    r = client.post("/api/auth/register", json={"email": email, "password": password, "full_name": name})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture
def auth(client) -> dict[str, str]:
    return register(client)


def upload(client: TestClient, headers: dict[str, str], path: Path, title: str | None = None,
           filename: str | None = None):
    data = {"title": title} if title else {}
    with open(path, "rb") as fh:
        return client.post("/api/podcasts/upload", headers=headers, data=data,
                           files={"file": (filename or path.name, fh, "audio/mpeg")})


def run_worker_once(container, worker_id: str = "test-worker") -> bool:
    job_id = queue.claim_next(container.db, worker_id)
    if job_id is None:
        return False
    process_job(container.pipeline_deps, job_id, worker_id)
    return True


def quota_error() -> ProviderError:
    return ProviderError("quota", retryable=True, status=429, quota=True)
