"""Deepgram pre-recorded transcription (Nova-3) with speaker diarization.

Docs: https://developers.deepgram.com/docs/pre-recorded-audio
      https://developers.deepgram.com/docs/diarization
      https://developers.deepgram.com/docs/utterances
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.core.config import Settings
from app.services.retry import PermanentJobError, ProviderError, call_with_retries, error_from_response
from app.services.transcription.base import Segment, TranscriptionJob, TranscriptionResult, merge_short_segments

logger = logging.getLogger(__name__)


class DeepgramTranscriber:
    name = "deepgram"
    supports_speakers = True
    needs_preprocessing = False

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        if not settings.deepgram_api_key:
            raise PermanentJobError("Transcription is not configured: DEEPGRAM_API_KEY is missing on the server.")
        self.settings = settings
        self.model = settings.deepgram_model
        self._client = client or httpx.Client(timeout=httpx.Timeout(settings.http_timeout_seconds, connect=20))
        self._diarize_params: dict[str, str] = {"diarize_model": "latest"}

    def _params(self, job: TranscriptionJob) -> dict[str, str]:
        params = {
            "model": self.model,
            "smart_format": "true",
            "punctuate": "true",
            "utterances": "true",
            **self._diarize_params,
        }
        language = job.language or self.settings.deepgram_language
        if language:
            params["language"] = language
        else:
            params["detect_language"] = "true"
        return params

    def _request(self, job: TranscriptionJob) -> dict[str, Any]:
        url = f"{self.settings.deepgram_base_url.rstrip('/')}/v1/listen"
        headers = {"Authorization": f"Token {self.settings.deepgram_api_key}"}
        if job.remote_url:
            response = self._client.post(url, params=self._params(job), headers=headers, json={"url": job.remote_url})
        else:
            headers["Content-Type"] = job.mime_type or "application/octet-stream"
            with open(job.audio_path, "rb") as fh:
                response = self._client.post(url, params=self._params(job), headers=headers, content=fh)
        if response.status_code >= 400:
            raise error_from_response("Deepgram", response)
        return response.json()

    def _request_with_diarize_fallback(self, job: TranscriptionJob) -> dict[str, Any]:
        try:
            return self._request(job)
        except ProviderError as exc:
            # Older API versions only know the (deprecated) boolean `diarize` flag.
            if exc.status == 400 and "diarize" in str(exc).lower() and "diarize_model" in self._diarize_params:
                logger.info("Deepgram rejected diarize_model; falling back to diarize=true")
                self._diarize_params = {"diarize": "true"}
                return self._request(job)
            raise

    def transcribe(self, job: TranscriptionJob) -> TranscriptionResult:
        job.report_progress(0.1, "Sending audio to Deepgram")
        data = call_with_retries(
            lambda: self._request_with_diarize_fallback(job),
            what="Deepgram transcription",
            max_attempts=self.settings.provider_max_retries,
            max_inline_wait=self.settings.provider_max_inline_wait_seconds,
        )
        job.report_progress(0.95, "Transcript received")
        return parse_deepgram_response(data, self.model)


def _speaker_label(raw: Any) -> str | None:
    if raw is None:
        return None
    try:
        return f"Speaker {int(raw) + 1}"
    except (TypeError, ValueError):
        return str(raw)


def parse_deepgram_response(data: dict[str, Any], model: str) -> TranscriptionResult:
    results = data.get("results") or {}
    channels = results.get("channels") or [{}]
    channel = channels[0] if channels else {}
    language = channel.get("detected_language")
    duration = (data.get("metadata") or {}).get("duration")

    segments: list[Segment] = []
    for utt in results.get("utterances") or []:
        text = (utt.get("transcript") or "").strip()
        if text:
            segments.append(Segment(start=float(utt["start"]), end=float(utt["end"]), text=text,
                                    speaker=_speaker_label(utt.get("speaker"))))

    if not segments:  # fallback: paragraphs -> sentences
        alt = (channel.get("alternatives") or [{}])[0]
        paragraphs = ((alt.get("paragraphs") or {}).get("paragraphs")) or []
        for para in paragraphs:
            speaker = _speaker_label(para.get("speaker"))
            for sent in para.get("sentences") or []:
                text = (sent.get("text") or "").strip()
                if text:
                    segments.append(Segment(start=float(sent["start"]), end=float(sent["end"]), text=text, speaker=speaker))
        if not segments and (alt.get("transcript") or "").strip():
            segments.append(Segment(start=0.0, end=float(duration or 0), text=alt["transcript"].strip()))

    segments.sort(key=lambda s: s.start)
    return TranscriptionResult(
        segments=merge_short_segments(segments),
        language=language,
        provider="deepgram",
        model=model,
        duration=float(duration) if duration else None,
    )
