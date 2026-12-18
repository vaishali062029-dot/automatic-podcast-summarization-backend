"""Audio validation and preprocessing with FFmpeg (bundled via imageio-ffmpeg)."""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_TIME_RE = re.compile(r"time=\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_AUDIO_STREAM_RE = re.compile(r"Stream #\d+:\d+.*?: Audio: ([^,\s]+)(?:.*?, (\d+) Hz)?(?:, ([^,]+))?")


class AudioError(Exception):
    """The file is not usable audio (permanent error)."""


@dataclass
class AudioInfo:
    duration: float
    codec: str
    sample_rate: int | None
    channels: str | None


@dataclass
class AudioChunk:
    path: Path
    offset: float
    duration: float


@lru_cache
def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


# --- Magic bytes ---------------------------------------------------------------------------

def sniff_audio_format(header: bytes) -> str | None:
    """Identify common audio containers from their first bytes. Returns a short format name or None."""
    if len(header) < 12:
        return None
    if header.startswith(b"ID3"):
        return "mp3"
    if header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        # MPEG audio frame sync (MP3) or ADTS AAC (layer bits == 00)
        return "aac" if (header[1] & 0x06) == 0 else "mp3"
    if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return "wav"
    if header[:4] == b"fLaC":
        return "flac"
    if header[:4] == b"OggS":
        return "ogg"
    if header[4:8] == b"ftyp":
        return "mp4"
    if header[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if header[:4] == b"ADIF":
        return "aac"
    return None


# --- FFmpeg helpers ------------------------------------------------------------------------

def _run(args: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-nostdin", *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
    )


def _parse_hms(match: re.Match) -> float:
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def probe(path: str | Path, timeout: float = 120) -> AudioInfo:
    """Return audio stream information. Raises AudioError if there is no decodable audio stream."""
    proc = _run(["-i", str(path)], timeout=timeout)  # ffmpeg exits 1 without an output file; that's expected
    stderr = proc.stderr
    stream = _AUDIO_STREAM_RE.search(stderr)
    if not stream:
        if "Invalid data found" in stderr or "could not find codec" in stderr.lower():
            raise AudioError("The file is not a valid audio file.")
        raise AudioError("No audio stream was found in the file.")
    codec, rate, channels = stream.groups()
    duration_match = _DURATION_RE.search(stderr)
    duration = _parse_hms(duration_match) if duration_match else 0.0
    if duration <= 0:
        duration = _decode_duration(path, timeout=max(timeout, 600))
    if duration <= 0:
        raise AudioError("Could not determine the audio duration; the file may be corrupt.")
    return AudioInfo(duration=duration, codec=codec, sample_rate=int(rate) if rate else None,
                     channels=channels.strip() if channels else None)


def _decode_duration(path: str | Path, timeout: float) -> float:
    """Fallback: fully decode to measure duration (for streams without a Duration header)."""
    proc = _run(["-i", str(path), "-vn", "-f", "null", "-"], timeout=timeout)
    times = list(_TIME_RE.finditer(proc.stderr))
    return _parse_hms(times[-1]) if times else 0.0


def normalize_and_split(src: str | Path, out_dir: str | Path, chunk_seconds: int, timeout: float = 1800) -> list[AudioChunk]:
    """Convert to 16 kHz mono FLAC (the sample rate Whisper uses) and split into fixed-length chunks."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / "chunk_%04d.flac"
    proc = _run(
        ["-y", "-i", str(src), "-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "flac",
         "-f", "segment", "-segment_time", str(chunk_seconds), "-reset_timestamps", "1", str(pattern)],
        timeout=timeout,
    )
    files = sorted(out_dir.glob("chunk_*.flac"))
    if proc.returncode != 0 or not files:
        logger.error("ffmpeg split failed: %s", proc.stderr[-2000:])
        raise AudioError("Audio preprocessing failed: the file could not be decoded.")
    chunks: list[AudioChunk] = []
    offset = 0.0
    for f in files:
        # Segment headers can carry a stale duration; decoding gives the exact length,
        # which matters because every later chunk's timestamp offset depends on it.
        duration = _decode_duration(f, timeout=600)
        chunks.append(AudioChunk(path=f, offset=offset, duration=duration))
        offset += duration
    return chunks


def make_test_tone(path: str | Path, seconds: float = 3.0, fmt_args: list[str] | None = None) -> None:
    """Generate a sine-wave test file (used by tests and local smoke checks)."""
    args = ["-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", *(fmt_args or []), str(path)]
    proc = _run(args, timeout=60)
    if proc.returncode != 0:
        raise AudioError(proc.stderr[-500:])
