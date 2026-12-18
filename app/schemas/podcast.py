from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StageOut(BaseModel):
    key: str
    label: str
    state: Literal["pending", "active", "done", "failed", "skipped"]
    started_at: datetime | None = None
    finished_at: datetime | None = None


class StatusOut(BaseModel):
    podcast_id: uuid.UUID
    status: str
    progress: float
    progress_detail: str | None
    attempts: int
    max_attempts: int
    error_message: str | None
    is_terminal: bool
    retry_scheduled_at: datetime | None = None
    stages: list[StageOut]
    updated_at: datetime


class PodcastOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    description: str | None
    source_type: str
    source_url: str | None
    feed_title: str | None
    published_at: datetime | None
    original_filename: str | None
    mime_type: str | None
    file_size: int | None
    duration_seconds: float | None
    status: str
    error_message: str | None
    language: str | None
    progress: float = 0.0
    short_summary: str | None = None
    keywords: list[str] = []
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None


class PodcastList(BaseModel):
    items: list[PodcastOut]
    total: int
    page: int
    page_size: int


class PodcastUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=300)


class SegmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    idx: int
    start: float
    end: float
    speaker: str | None
    text: str


class TranscriptOut(BaseModel):
    podcast_id: uuid.UUID
    language: str | None
    provider: str
    model: str
    word_count: int
    speaker_count: int
    segments: list[SegmentOut]


class ChapterOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    idx: int
    title: str
    summary: str
    start_seconds: float
    end_seconds: float | None


class QuoteOut(BaseModel):
    text: str
    segment: int
    start_seconds: float
    speaker: str | None = None


class InsightOut(BaseModel):
    text: str
    origin: Literal["podcast", "ai"]
    segment: int | None = None
    start_seconds: float | None = None
    speaker: str | None = None


class SummaryOut(BaseModel):
    podcast_id: uuid.UUID
    short_summary: str
    detailed_summary: str
    key_takeaways: list[str]
    bullet_points: list[str]
    keywords: list[str]
    topics: list[str]
    quotes: list[QuoteOut]
    actionable_insights: list[InsightOut]
    chapters: list[ChapterOut]
    language: str | None
    provider: str
    model: str
    strategy: str
    meta: dict
    created_at: datetime


class ActivityPoint(BaseModel):
    date: str
    count: int


class StatsOut(BaseModel):
    total: int
    completed: int
    processing: int
    failed: int
    total_duration_seconds: float
    total_words: int
    activity: list[ActivityPoint]


class SearchHit(BaseModel):
    podcast_id: uuid.UUID
    podcast_title: str
    segment_idx: int
    start: float
    speaker: str | None
    text: str


class SearchResults(BaseModel):
    query: str
    hits: list[SearchHit]


class AudioUrlOut(BaseModel):
    url: str
    expires_in: int
    mime_type: str | None


class SourceInspectRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)


class EpisodeOut(BaseModel):
    title: str
    audio_url: str
    published_at: str | None = None
    duration_seconds: float | None = None
    description: str | None = None
    image_url: str | None = None
    file_size: int | None = None
    mime_type: str | None = None


class FeedOut(BaseModel):
    title: str
    feed_url: str
    author: str | None = None
    description: str | None = None
    image_url: str | None = None
    episodes: list[EpisodeOut]


class SourceInspectOut(BaseModel):
    kind: Literal["audio", "feed"]
    url: str
    title: str | None = None
    file_size: int | None = None
    mime_type: str | None = None
    feed: FeedOut | None = None


class ProcessUrlRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)
    title: str | None = Field(default=None, max_length=300)
    source_type: Literal["url", "rss"] = "url"
    feed_title: str | None = Field(default=None, max_length=300)
    description: str | None = Field(default=None, max_length=5000)
    published_at: datetime | None = None


class MetaOut(BaseModel):
    app_name: str
    version: str
    max_upload_mb: int
    max_duration_minutes: int
    allowed_extensions: list[str]
    transcription_provider: str
    supports_speakers: bool
    llm_provider: str
    transcription_configured: bool
    llm_configured: bool
