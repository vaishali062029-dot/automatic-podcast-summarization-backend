"""Validate LLM output against the transcript so the summary never cites things that weren't said.

- Chapter start times come from real segment timestamps.
- Quotes must match transcript text (fuzzy, punctuation/case-insensitive), or they are dropped.
- "podcast"-origin insights must cite a real segment, or they are relabelled as AI suggestions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.utils.text import best_window_similarity, normalize_for_match

QUOTE_MATCH_THRESHOLD = 0.85
QUOTE_GLOBAL_THRESHOLD = 0.9
MIN_CHAPTER_GAP_SECONDS = 20.0
MAX_AI_INSIGHTS = 3


@dataclass
class SegmentRef:
    idx: int
    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass
class GroundingStats:
    dropped_quotes: int = 0
    relabelled_insights: int = 0
    dropped_chapters: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def _as_int(value: Any) -> int | None:
    try:
        if value is None or isinstance(value, bool):
            return None
        return int(str(value).lstrip("Ss"))
    except (TypeError, ValueError):
        return None


def clean_str_list(values: Any, *, limit: int, max_len: int = 500) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for v in values or []:
        if not isinstance(v, str):
            continue
        s = " ".join(v.split()).strip(" -•*")
        key = s.lower()
        if s and key not in seen:
            seen.add(key)
            out.append(s[:max_len])
        if len(out) >= limit:
            break
    return out


def ground_chapters(raw: Any, segments: list[SegmentRef], duration: float | None, stats: GroundingStats) -> list[dict[str, Any]]:
    if not segments:
        return []
    by_idx = {s.idx: s for s in segments}
    candidates: list[dict[str, Any]] = []
    for ch in raw or []:
        if not isinstance(ch, dict):
            continue
        idx = _as_int(ch.get("start_segment"))
        title = " ".join(str(ch.get("title") or "").split())
        if idx is None or idx not in by_idx or not title:
            stats.dropped_chapters += 1
            continue
        candidates.append({"title": title[:300], "summary": " ".join(str(ch.get("summary") or "").split()),
                           "start_seconds": by_idx[idx].start, "start_segment": idx})
    candidates.sort(key=lambda c: c["start_seconds"])
    chapters: list[dict[str, Any]] = []
    for c in candidates:
        if chapters and c["start_seconds"] - chapters[-1]["start_seconds"] < MIN_CHAPTER_GAP_SECONDS:
            stats.dropped_chapters += 1
            continue
        chapters.append(c)
    if chapters:
        chapters[0]["start_seconds"] = 0.0
    end_of_audio = duration or (segments[-1].end if segments else None)
    for i, c in enumerate(chapters):
        c["end_seconds"] = chapters[i + 1]["start_seconds"] if i + 1 < len(chapters) else end_of_audio
    return chapters


def _find_quote(text: str, cited: int | None, segments: list[SegmentRef], norm_cache: dict[int, str]) -> SegmentRef | None:
    needle = normalize_for_match(text)
    if len(needle.split()) < 3:
        return None

    def norm(i: int) -> str:
        if i not in norm_cache:
            norm_cache[i] = normalize_for_match(segments[i].text)
        return norm_cache[i]

    positions = {s.idx: pos for pos, s in enumerate(segments)}
    if cited is not None and cited in positions:
        center = positions[cited]
        window = range(max(0, center - 2), min(len(segments), center + 3))
        # Pass 1: single segments, cited segment first. Pass 2: quotes straddling two neighbours.
        for joined in (False, True):
            best_pos, best_score = None, 0.0
            for pos in sorted(window, key=lambda p: abs(p - center)):
                hay = norm(pos)
                if joined:
                    if pos + 1 >= len(segments):
                        continue
                    hay = f"{hay} {norm(pos + 1)}"
                score = best_window_similarity(needle, hay)
                if score > best_score:
                    best_pos, best_score = pos, score
            if best_pos is not None and best_score >= QUOTE_MATCH_THRESHOLD:
                return segments[best_pos]
    # Global search with a stricter threshold (model cited the wrong segment).
    # Cheap prefilter: most of the quote's words must occur in the segment before fuzzy matching.
    needle_words = {w for w in needle.split() if len(w) > 2}
    for pos in range(len(segments)):
        hay = norm(pos)
        if needle_words:
            hay_words = set(hay.split())
            if len(needle_words & hay_words) < 0.7 * len(needle_words):
                continue
        if best_window_similarity(needle, hay) >= QUOTE_GLOBAL_THRESHOLD:
            return segments[pos]
    return None


def ground_quotes(raw: Any, segments: list[SegmentRef], stats: GroundingStats, limit: int = 8) -> list[dict[str, Any]]:
    quotes: list[dict[str, Any]] = []
    seen: set[str] = set()
    cache: dict[int, str] = {}
    for q in raw or []:
        if not isinstance(q, dict):
            continue
        text = " ".join(str(q.get("text") or "").split()).strip().strip('"“”')
        if not text:
            continue
        match = _find_quote(text, _as_int(q.get("segment")), segments, cache)
        key = normalize_for_match(text)
        if match is None:
            stats.dropped_quotes += 1
            continue
        if key in seen:
            continue
        seen.add(key)
        quotes.append({"text": text, "segment": match.idx, "start_seconds": match.start, "speaker": match.speaker})
        if len(quotes) >= limit:
            break
    return quotes


def ground_insights(raw: Any, segments: list[SegmentRef], stats: GroundingStats, limit: int = 12) -> list[dict[str, Any]]:
    by_idx = {s.idx: s for s in segments}
    podcast_items: list[dict[str, Any]] = []
    ai_items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        text = " ".join(str(item.get("text") or "").split())
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        origin = str(item.get("origin") or "ai").lower()
        idx = _as_int(item.get("segment"))
        if origin == "podcast":
            if idx is not None and idx in by_idx:
                seg = by_idx[idx]
                podcast_items.append({"text": text, "origin": "podcast", "segment": idx,
                                      "start_seconds": seg.start, "speaker": seg.speaker})
                continue
            stats.relabelled_insights += 1
        ai_items.append({"text": text, "origin": "ai", "segment": None, "start_seconds": None, "speaker": None})
    return (podcast_items + ai_items[:MAX_AI_INSIGHTS])[:limit]
