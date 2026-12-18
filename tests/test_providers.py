"""Provider clients against mocked HTTP (httpx.MockTransport): request format, parsing, retries, fallbacks."""

import json
from pathlib import Path

import httpx
import pytest

from app.core.config import Settings
from app.services import audio
from app.services.llm.base import InvalidLLMOutput, extract_json_object
from app.services.llm.gemini import GeminiClient
from app.services.llm.openai_compat import OpenAICompatibleClient
from app.services.retry import DeferJobError, PermanentJobError, ProviderError, call_with_retries, parse_retry_after
from app.services.transcription.base import TranscriptionJob
from app.services.transcription.deepgram import DeepgramTranscriber, parse_deepgram_response
from app.services.transcription.groq import GroqWhisperTranscriber

FAST = dict(provider_max_retries=3, provider_max_inline_wait_seconds=5)


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _no_sleep(monkeypatch):
    monkeypatch.setattr("app.services.retry.time.sleep", lambda s: None)


# --- retry helper -----------------------------------------------------------------------------

def test_parse_retry_after():
    assert parse_retry_after("7") == 7.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("garbage") is None


def test_call_with_retries_recovers_from_transient_errors():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ProviderError("503", retryable=True, status=503)
        return "ok"

    assert call_with_retries(flaky, what="t", sleep=lambda s: None) == "ok" and calls["n"] == 3


def test_call_with_retries_does_not_retry_permanent_errors():
    calls = {"n": 0}

    def bad():
        calls["n"] += 1
        raise ProviderError("400", retryable=False, status=400)

    with pytest.raises(ProviderError):
        call_with_retries(bad, what="t", sleep=lambda s: None)
    assert calls["n"] == 1


def test_call_with_retries_defers_long_waits():
    def limited():
        raise ProviderError("429", retryable=True, status=429, retry_after=1800)

    with pytest.raises(DeferJobError) as exc:
        call_with_retries(limited, what="t", max_inline_wait=60, sleep=lambda s: None)
    assert exc.value.delay >= 1800


# --- Deepgram -----------------------------------------------------------------------------------

DG_RESPONSE = {
    "metadata": {"duration": 30.5},
    "results": {
        "channels": [{"detected_language": "en", "alternatives": [{"transcript": "hello there general"}]}],
        "utterances": [
            {"start": 0.0, "end": 2.0, "transcript": "Hello there.", "speaker": 0},
            {"start": 2.0, "end": 3.0, "transcript": "Hi!", "speaker": 1},
            {"start": 3.1, "end": 6.0, "transcript": "How are you?", "speaker": 1},
            {"start": 6.5, "end": 9.0, "transcript": "Great.", "speaker": 0},
        ],
    },
}


def test_parse_deepgram_utterances_with_speakers():
    result = parse_deepgram_response(DG_RESPONSE, "nova-3")
    assert result.language == "en" and result.duration == 30.5
    assert [(s.speaker, s.text) for s in result.segments] == [
        ("Speaker 1", "Hello there."), ("Speaker 2", "Hi! How are you?"), ("Speaker 1", "Great.")]


def test_parse_deepgram_fallback_to_paragraphs():
    data = {"results": {"channels": [{"alternatives": [{"transcript": "x", "paragraphs": {"paragraphs": [
        {"speaker": 0, "sentences": [{"text": "First sentence.", "start": 0, "end": 1}]}]}}]}]}}
    result = parse_deepgram_response(data, "nova-3")
    assert result.segments[0].text == "First sentence." and result.segments[0].speaker == "Speaker 1"


def test_deepgram_request_format_and_diarize_fallback(tmp_path, sample_mp3):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if "diarize_model" in request.url.params:
            return httpx.Response(400, json={"err_msg": "Unknown parameter diarize_model"})
        return httpx.Response(200, json=DG_RESPONSE)

    settings = Settings(deepgram_api_key="dg-key", **FAST)
    t = DeepgramTranscriber(settings, client=_client(handler))
    result = t.transcribe(TranscriptionJob(audio_path=sample_mp3, work_dir=tmp_path, duration=4, mime_type="audio/mpeg"))
    assert len(result.segments) == 3
    last = seen[-1]
    assert last.headers["authorization"] == "Token dg-key"
    assert last.url.params["model"] == "nova-3" and last.url.params["diarize"] == "true"
    assert last.url.params["utterances"] == "true" and last.url.params["detect_language"] == "true"
    assert last.content == sample_mp3.read_bytes()


def test_deepgram_uses_remote_url_when_available(tmp_path, sample_mp3):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=DG_RESPONSE)

    t = DeepgramTranscriber(Settings(deepgram_api_key="k", **FAST), client=_client(handler))
    t.transcribe(TranscriptionJob(audio_path=sample_mp3, work_dir=tmp_path, duration=4,
                                  remote_url="https://r2.example/presigned"))
    assert bodies == [{"url": "https://r2.example/presigned"}]


def test_deepgram_bad_key_is_permanent(tmp_path, sample_mp3):
    t = DeepgramTranscriber(Settings(deepgram_api_key="k", **FAST),
                            client=_client(lambda r: httpx.Response(401, json={"err": "bad key"})))
    with pytest.raises(ProviderError) as exc:
        t.transcribe(TranscriptionJob(audio_path=sample_mp3, work_dir=tmp_path, duration=4))
    assert not exc.value.retryable


def test_missing_keys_raise_permanent_errors():
    with pytest.raises(PermanentJobError):
        DeepgramTranscriber(Settings(deepgram_api_key=None))
    with pytest.raises(PermanentJobError):
        GeminiClient(Settings(gemini_api_key=None))


# --- Groq Whisper ---------------------------------------------------------------------------------

def test_groq_chunks_audio_and_offsets_timestamps(tmp_path, monkeypatch):
    src = tmp_path / "long.mp3"
    audio.make_test_tone(src, seconds=5)
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"language": "english", "segments": [
            {"start": 0.0, "end": 1.5, "text": " Chunk speech.", "no_speech_prob": 0.01},
            {"start": 1.5, "end": 1.9, "text": " Thank you.", "no_speech_prob": 0.97},  # hallucination on silence
        ]})

    settings = Settings(groq_api_key="g", groq_chunk_seconds=2, **FAST)
    saved = {}
    job = TranscriptionJob(audio_path=src, work_dir=tmp_path, duration=5,
                           save_checkpoint=lambda cp: saved.update(cp))
    result = GroqWhisperTranscriber(settings, client=_client(handler)).transcribe(job)
    assert len(requests) == 3
    assert b'name="model"' in requests[0].content and b"whisper-large-v3-turbo" in requests[0].content
    assert b"verbose_json" in requests[0].content
    # Raw per-chunk segments are offset by each chunk's real start time.
    starts = [saved["groq_chunks"][k][0]["start"] for k in ("0", "1", "2")]
    assert starts[0] == 0.0 and 1.9 < starts[1] < 2.2 and 3.9 < starts[2] < 4.2
    # Short unlabelled segments are merged into readable paragraphs; hallucinations on silence are dropped.
    assert [s.text for s in result.segments] == ["Chunk speech. Chunk speech. Chunk speech."]
    assert result.segments[0].start == 0.0 and result.segments[0].end > 5.0
    assert result.language == "en"


def test_groq_resumes_from_checkpoint(tmp_path):
    src = tmp_path / "long.mp3"
    audio.make_test_tone(src, seconds=5)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"segments": [{"start": 0, "end": 1, "text": "new"}]})

    checkpoint = {"groq_chunks": {"0": [{"start": 0, "end": 1, "text": "cached", "speaker": None}],
                                  "1": [{"start": 2, "end": 3, "text": "cached2", "speaker": None}]}}
    job = TranscriptionJob(audio_path=src, work_dir=tmp_path, duration=5, checkpoint=checkpoint)
    result = GroqWhisperTranscriber(Settings(groq_api_key="g", groq_chunk_seconds=2, **FAST),
                                    client=_client(handler)).transcribe(job)
    assert len(calls) == 1  # only the missing third chunk
    assert [s.text for s in result.segments] == ["cached cached2 new"]


# --- Gemini -------------------------------------------------------------------------------------

def _gemini_ok(data: dict, model: str = "gemini-x") -> httpx.Response:
    return httpx.Response(200, json={
        "candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True},
                                               {"text": json.dumps(data)}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        "modelVersion": model,
    })


def test_gemini_request_and_response(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        return _gemini_ok({"answer": 42})

    client = GeminiClient(Settings(gemini_api_key="gk", gemini_model="m1", gemini_fallback_models="", **FAST),
                          client=_client(handler))
    res = client.generate_json(system="sys", prompt="p", schema={"type": "object"}, max_output_tokens=100)
    assert res.data == {"answer": 42} and res.input_tokens == 10
    req = seen[0]
    assert req.url.path.endswith("/models/m1:generateContent") and req.headers["x-goog-api-key"] == "gk"
    body = json.loads(req.content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["responseJsonSchema"] == {"type": "object"}
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"


def test_gemini_falls_back_to_next_model_on_daily_quota(monkeypatch):
    _no_sleep(monkeypatch)

    def handler(request):
        if "/models/m1:" in request.url.path:
            return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED", "details": [
                {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}})
        return _gemini_ok({"ok": True}, model="m2")

    client = GeminiClient(Settings(gemini_api_key="k", gemini_model="m1", gemini_fallback_models="m2", **FAST),
                          client=_client(handler))
    assert client.generate_json(system="s", prompt="p", schema={}, max_output_tokens=10).model == "m2"


def test_gemini_retries_per_minute_rate_limit(monkeypatch):
    _no_sleep(monkeypatch)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "1"}, json={"error": {"message": "per minute"}})
        return _gemini_ok({"ok": 1})

    client = GeminiClient(Settings(gemini_api_key="k", gemini_fallback_models="", **FAST), client=_client(handler))
    assert client.generate_json(system="s", prompt="p", schema={}, max_output_tokens=10).data == {"ok": 1}
    assert calls["n"] == 2


def test_gemini_schema_rejection_falls_back_to_prompt_schema():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "responseJsonSchema" in body["generationConfig"]:
            return httpx.Response(400, json={"error": {"message": "Invalid JSON payload: unknown field responseJsonSchema"}})
        return _gemini_ok({"ok": 1})

    client = GeminiClient(Settings(gemini_api_key="k", gemini_fallback_models="", **FAST), client=_client(handler))
    client.generate_json(system="s", prompt="p", schema={"type": "object"}, max_output_tokens=10)
    assert "JSON Schema" in bodies[-1]["contents"][0]["parts"][0]["text"]


def test_gemini_truncated_output_is_reported():
    def handler(request):
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"a": '}]},
                                                         "finishReason": "MAX_TOKENS"}]})

    client = GeminiClient(Settings(gemini_api_key="k", gemini_fallback_models="", **FAST), client=_client(handler))
    with pytest.raises(InvalidLLMOutput):
        client.generate_json(system="s", prompt="p", schema={}, max_output_tokens=10)


def test_openai_compatible_client():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "gpt-oss", "choices": [
            {"message": {"content": '```json\n{"x": 1}\n```'}, "finish_reason": "stop"}]})

    client = OpenAICompatibleClient(Settings(openai_api_key="k", **FAST), client=_client(handler))
    assert client.generate_json(system="s", prompt="p", schema={}, max_output_tokens=10).data == {"x": 1}
    assert seen[0]["response_format"] == {"type": "json_object"}


def test_extract_json_object_variants():
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('Sure! Here it is: {"a": {"b": 2}} Hope it helps') == {"a": {"b": 2}}
    with pytest.raises(InvalidLLMOutput):
        extract_json_object("no json here")
    with pytest.raises(InvalidLLMOutput):
        extract_json_object("[1, 2]")


def test_audio_probe_and_sniff(tmp_path, sample_mp3):
    info = audio.probe(sample_mp3)
    assert 3.5 < info.duration < 4.5
    assert audio.sniff_audio_format(Path(sample_mp3).read_bytes()[:16]) == "mp3"
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all, just text" * 5)
    with pytest.raises(audio.AudioError):
        audio.probe(bad)
