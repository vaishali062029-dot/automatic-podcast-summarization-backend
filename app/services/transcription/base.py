"""Speech-to-text provider interface."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "text": self.text, "speaker": self.speaker}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Segment:
        return cls(start=float(data["start"]), end=float(data["end"]), text=data["text"], speaker=data.get("speaker"))


@dataclass
class TranscriptionResult:
    segments: list[Segment]
    language: str | None
    provider: str
    model: str
    duration: float | None = None


@dataclass
class TranscriptionJob:
    """Everything a transcriber may need. Checkpoint helpers allow resuming chunked work."""

    audio_path: Path
    work_dir: Path
    duration: float
    mime_type: str | None = None
    remote_url: str | None = None
    language: str | None = None
    chunks: list[Any] | None = None  # preprocessed audio.AudioChunk list (providers that need it)
    checkpoint: dict[str, Any] = field(default_factory=dict)
    save_checkpoint: Callable[[dict[str, Any]], None] = lambda _cp: None
    report_progress: Callable[[float, str], None] = lambda _p, _msg: None


class Transcriber(Protocol):
    name: str
    model: str
    supports_speakers: bool
    needs_preprocessing: bool

    def transcribe(self, job: TranscriptionJob) -> TranscriptionResult: ...


def merge_short_segments(segments: list[Segment], max_seconds: float = 30.0, max_words: int = 90) -> list[Segment]:
    """Join consecutive short segments from the same speaker into readable paragraphs."""
    merged: list[Segment] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if merged:
            last = merged[-1]
            same_speaker = last.speaker == seg.speaker
            fits = (seg.end - last.start) <= max_seconds and len(last.text.split()) + len(text.split()) <= max_words
            if same_speaker and fits:
                last.text = f"{last.text} {text}"
                last.end = seg.end
                continue
        merged.append(Segment(start=seg.start, end=seg.end, text=text, speaker=seg.speaker))
    return merged
