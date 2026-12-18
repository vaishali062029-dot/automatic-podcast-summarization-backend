"""Groq-hosted Whisper transcription (OpenAI-compatible audio API).

Audio is preprocessed to 16 kHz mono FLAC and split into chunks (free tier: 25 MB per request).
Each chunk's result is checkpointed so an interrupted job resumes where it stopped.
Docs: https://console.groq.com/docs/speech-to-text
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.core.config import Settings
from app.services import audio
from app.services.retry import PermanentJobError, call_with_retries, error_from_response
from app.services.transcription.base import Segment, TranscriptionJob, TranscriptionResult, merge_short_segments

logger = logging.getLogger(__name__)

# Whisper reports full language names in verbose_json; map the common ones to ISO codes.
_LANG_CODES = {
    "english": "en", "hindi": "hi", "spanish": "es", "french": "fr", "german": "de", "italian": "it",
    "portuguese": "pt", "russian": "ru", "japanese": "ja", "chinese": "zh", "korean": "ko", "arabic": "ar",
    "bengali": "bn", "urdu": "ur", "tamil": "ta", "telugu": "te", "marathi": "mr", "dutch": "nl", "turkish": "tr",
}


class GroqWhisperTranscriber:
    name = "groq"
    supports_speakers = False
    needs_preprocessing = True

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        if not settings.groq_api_key:
            raise PermanentJobError("Transcription is not configured: GROQ_API_KEY is missing on the server.")
        self.settings = settings
        self.model = settings.groq_stt_model
        self._client = client or httpx.Client(timeout=httpx.Timeout(settings.http_timeout_seconds, connect=20))

    def _transcribe_chunk(self, chunk: audio.AudioChunk, language: str | None) -> dict[str, Any]:
        url = f"{self.settings.groq_base_url.rstrip('/')}/audio/transcriptions"
        data: dict[str, str | list[str]] = {
            "model": self.model,
            "response_format": "verbose_json",
            "timestamp_granularities[]": ["segment"],
            "temperature": "0",
        }
        if language:
            data["language"] = language
        with open(chunk.path, "rb") as fh:
            response = self._client.post(
                url,
                headers={"Authorization": f"Bearer {self.settings.groq_api_key}"},
                data=data,
                files={"file": (chunk.path.name, fh, "audio/flac")},
            )
        if response.status_code >= 400:
            raise error_from_response("Groq Whisper", response)
        return response.json()

    def transcribe(self, job: TranscriptionJob) -> TranscriptionResult:
        chunks = job.chunks
        if chunks is None:
            job.report_progress(0.02, "Converting audio to 16 kHz mono and splitting into chunks")
            chunks = audio.normalize_and_split(job.audio_path, job.work_dir / "chunks", self.settings.groq_chunk_seconds)
        done: dict[str, Any] = dict(job.checkpoint.get("groq_chunks") or {})
        language: str | None = job.checkpoint.get("groq_language")

        for i, chunk in enumerate(chunks):
            key = str(i)
            if key in done:
                continue  # resumed from checkpoint
            job.report_progress(0.1 + 0.85 * i / len(chunks), f"Transcribing chunk {i + 1} of {len(chunks)}")
            payload = call_with_retries(
                lambda c=chunk: self._transcribe_chunk(c, job.language),
                what=f"Groq Whisper chunk {i + 1}",
                max_attempts=self.settings.provider_max_retries,
                max_inline_wait=self.settings.provider_max_inline_wait_seconds,
            )
            language = language or payload.get("language")
            done[key] = [
                Segment(start=float(s["start"]) + chunk.offset, end=float(s["end"]) + chunk.offset,
                        text=(s.get("text") or "").strip()).to_dict()
                for s in payload.get("segments") or []
                # Skip empty text and Whisper's well-known "hallucinations" on silence.
                if (s.get("text") or "").strip() and float(s.get("no_speech_prob") or 0) < 0.9
            ]
            job.save_checkpoint({"groq_chunks": done, "groq_language": language})

        segments = [Segment.from_dict(s) for i in range(len(chunks)) for s in done.get(str(i), [])]
        lang_code = _LANG_CODES.get((language or "").lower(), language)
        return TranscriptionResult(
            segments=merge_short_segments(segments, max_seconds=30, max_words=90),
            language=lang_code,
            provider="groq",
            model=self.model,
            duration=sum(c.duration for c in chunks),
        )
