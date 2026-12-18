from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, Float, ForeignKey, Index, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base, UTCDateTime, utcnow

if TYPE_CHECKING:
    from app.models.job import ProcessingJob
    from app.models.summary import Chapter, Summary
    from app.models.transcript import Transcript
    from app.models.user import User


class PodcastStatus(enum.StrEnum):
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    VALIDATING = "validating"
    PREPROCESSING = "preprocessing"
    TRANSCRIBING = "transcribing"
    SUMMARIZING = "summarizing"
    COMPLETED = "completed"
    FAILED = "failed"

    @classmethod
    def in_progress(cls) -> tuple[str, ...]:
        return (cls.QUEUED, cls.DOWNLOADING, cls.VALIDATING, cls.PREPROCESSING, cls.TRANSCRIBING, cls.SUMMARIZING)


class SourceType(enum.StrEnum):
    UPLOAD = "upload"
    URL = "url"
    RSS = "rss"


class TitleSource(enum.StrEnum):
    USER = "user"      # typed by the user: never overwritten
    FEED = "feed"      # from RSS metadata: never overwritten
    FILE = "file"      # derived from filename/URL: replaced by AI suggestion
    AI = "ai"


class Podcast(Base):
    __tablename__ = "podcasts"
    __table_args__ = (
        Index("ix_podcasts_user_created", "user_id", "created_at"),
        Index("ix_podcasts_user_hash", "user_id", "content_hash"),
        Index("ix_podcasts_user_status", "user_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id", ondelete="CASCADE"))
    title: Mapped[str] = mapped_column(String(300))
    title_source: Mapped[str] = mapped_column(String(10), default=TitleSource.FILE)
    description: Mapped[str | None] = mapped_column(Text, default=None)
    source_type: Mapped[str] = mapped_column(String(10))
    source_url: Mapped[str | None] = mapped_column(Text, default=None)
    feed_title: Mapped[str | None] = mapped_column(String(300), default=None)
    published_at: Mapped[datetime | None] = mapped_column(UTCDateTime, default=None)
    original_filename: Mapped[str | None] = mapped_column(String(300), default=None)
    mime_type: Mapped[str | None] = mapped_column(String(100), default=None)
    file_size: Mapped[int | None] = mapped_column(BigInteger, default=None)
    duration_seconds: Mapped[float | None] = mapped_column(Float, default=None)
    storage_key: Mapped[str | None] = mapped_column(String(500), default=None)
    content_hash: Mapped[str | None] = mapped_column(String(64), default=None)
    status: Mapped[str] = mapped_column(String(20), default=PodcastStatus.QUEUED)
    error_message: Mapped[str | None] = mapped_column(Text, default=None)
    language: Mapped[str | None] = mapped_column(String(20), default=None)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, default=None)

    user: Mapped[User] = relationship(back_populates="podcasts")
    jobs: Mapped[list[ProcessingJob]] = relationship(
        back_populates="podcast", cascade="all, delete-orphan", passive_deletes=True,
        order_by="ProcessingJob.created_at",
    )
    transcript: Mapped[Transcript | None] = relationship(
        back_populates="podcast", cascade="all, delete-orphan", uselist=False, passive_deletes=True
    )
    summary: Mapped[Summary | None] = relationship(
        back_populates="podcast", cascade="all, delete-orphan", uselist=False, passive_deletes=True
    )
    chapters: Mapped[list[Chapter]] = relationship(
        back_populates="podcast", cascade="all, delete-orphan", passive_deletes=True, order_by="Chapter.idx"
    )

    @property
    def latest_job(self) -> ProcessingJob | None:
        return self.jobs[-1] if self.jobs else None
