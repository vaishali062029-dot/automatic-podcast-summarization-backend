"""Text helpers: time formatting, normalization, fuzzy matching, token estimation."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

_WS = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)


def format_timestamp(seconds: float | None) -> str:
    """12.3 -> '00:12', 3725 -> '1:02:05'."""
    if seconds is None or seconds < 0:
        seconds = 0
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def normalize_for_match(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = _NON_WORD.sub(" ", text)
    return _WS.sub(" ", text).strip()


def best_window_similarity(needle: str, haystack: str) -> float:
    """Similarity (0..1) of `needle` to its best-matching word window inside `haystack`.

    Both strings should already be normalized. Exact substring = 1.0.
    """
    if not needle:
        return 0.0
    if needle in haystack:
        return 1.0
    n_words = needle.split()
    h_words = haystack.split()
    if not h_words:
        return 0.0
    size = len(n_words)
    if len(h_words) <= size:
        return SequenceMatcher(None, needle, haystack).ratio()
    best = 0.0
    for start in range(0, len(h_words) - size + 1):
        window = " ".join(h_words[start:start + size])
        ratio = SequenceMatcher(None, needle, window).ratio()
        if ratio > best:
            best = ratio
            if best >= 0.99:
                break
    return best


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token for English)."""
    return max(1, len(text) // 4)


def word_count(text: str) -> int:
    return len(text.split())


def clean_title(raw: str, max_len: int = 300) -> str:
    title = _WS.sub(" ", raw.replace("_", " ")).strip()
    return title[:max_len] or "Untitled podcast"
