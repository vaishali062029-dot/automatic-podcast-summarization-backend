"""Prompts and JSON schemas for podcast summarization."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """You are an expert podcast analyst who writes faithful, well-structured summaries of podcast transcripts.

Strict rules:
1. Use ONLY information stated in the transcript. Never add facts, names, numbers, opinions or claims that are not in it. Do not use outside knowledge.
2. The transcript is divided into segments labelled [S<number> | <time> | <speaker>]. When a field asks for a segment, answer with the number only (12 for S12).
3. Quotes must be copied word-for-word from ONE segment, be short (one or two sentences, under 40 words) and must never be paraphrased.
4. Speaker labels such as "Speaker 1" are automatic. Use real names only if the speakers say them in the transcript.
5. Actionable insights: origin "podcast" means advice or a recommendation explicitly given in the podcast (cite its segment). Origin "ai" means a practical suggestion you derive from the discussion (segment null). Give at most 3 "ai" insights.
6. If the transcript lacks material for a section, return fewer items instead of inventing content.
7. {language_instruction}"""

_STR_LIST = {"type": "array", "items": {"type": "string"}}
_CHAPTER = {
    "type": "object",
    "properties": {
        "start_segment": {"type": "integer", "description": "Number of the first segment of this section"},
        "title": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["start_segment", "title", "summary"],
}
_QUOTE = {
    "type": "object",
    "properties": {
        "segment": {"type": "integer"},
        "text": {"type": "string", "description": "Verbatim words from that segment"},
    },
    "required": ["segment", "text"],
}
_INSIGHT = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "origin": {"type": "string", "enum": ["podcast", "ai"]},
        "segment": {"type": ["integer", "null"]},
    },
    "required": ["text", "origin", "segment"],
}

FINAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "short_summary": {"type": "string"},
        "detailed_summary": {"type": "string"},
        "key_takeaways": _STR_LIST,
        "bullet_points": _STR_LIST,
        "chapters": {"type": "array", "items": _CHAPTER},
        "keywords": _STR_LIST,
        "topics": _STR_LIST,
        "quotes": {"type": "array", "items": _QUOTE},
        "actionable_insights": {"type": "array", "items": _INSIGHT},
    },
    "required": ["title", "short_summary", "detailed_summary", "key_takeaways", "bullet_points", "chapters",
                 "keywords", "topics", "quotes", "actionable_insights"],
}

MAP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "chunk_summary": {"type": "string"},
        "key_points": _STR_LIST,
        "chapters": {"type": "array", "items": _CHAPTER},
        "topics": _STR_LIST,
        "keywords": _STR_LIST,
        "quotes": {"type": "array", "items": _QUOTE},
        "insights": {"type": "array", "items": _INSIGHT},
    },
    "required": ["chunk_summary", "key_points", "chapters", "topics", "keywords", "quotes", "insights"],
}

_OUTPUT_SPEC = """- title: a concise, descriptive episode title (at most 12 words) based on the content.
- short_summary: 2-4 sentences: what the podcast is about, the main discussion, and its most important message.
- detailed_summary: 3-6 paragraphs separated by blank lines, covering the major topics, important arguments and conclusions in the order they were discussed.
- key_takeaways: 4-8 of the most valuable insights or lessons.
- bullet_points: 6-15 organized discussion points in chronological order.
- chapters: {chapter_hint} logical sections in chronological order. start_segment is the first segment of the section; the first chapter starts at segment 0. Give each a title (at most 8 words) and a 1-2 sentence summary.
- keywords: 8-15 important terms. topics: 3-8 main topics or related concepts.
- quotes: 3-6 notable verbatim quotes with their segment number.
- actionable_insights: recommendations made in the podcast (origin "podcast", with segment) plus at most 3 origin "ai" suggestions."""


def language_instruction(summary_language: str, detected: str | None) -> str:
    if summary_language and summary_language.lower() != "auto":
        return f"Write every field in {summary_language}. Keep quotes in their original language."
    if detected:
        return f"Write every field in the same language as the transcript (detected language code: {detected})."
    return "Write every field in the same language as the transcript."


def chapter_hint(duration_seconds: float | None) -> str:
    minutes = (duration_seconds or 0) / 60
    if minutes < 4:
        return "1-2"
    if minutes < 15:
        return "2-4"
    if minutes < 40:
        return "4-7"
    if minutes < 90:
        return "6-10"
    return "8-14"


def single_pass_prompt(*, title: str, duration: str, language: str | None, chapter_hint_text: str, transcript: str) -> str:
    return (
        f"Podcast title (may be a file name): {title}\nDuration: {duration}\n"
        f"Detected spoken language: {language or 'unknown'}\n\n"
        f"Analyse the complete transcript below and produce:\n{_OUTPUT_SPEC.format(chapter_hint=chapter_hint_text)}\n\n"
        f"TRANSCRIPT:\n{transcript}"
    )


def map_prompt(*, part: int, total: int, first_seg: int, last_seg: int, previous_context: str | None, transcript: str) -> str:
    context = previous_context or "(this is the first part)"
    return (
        f"This is part {part} of {total} of a long podcast transcript (segments S{first_seg} to S{last_seg}).\n"
        f"Summary of the previous part, for context only: {context}\n\n"
        "Extract notes for THIS part only:\n"
        "- chunk_summary: 1-2 paragraphs describing what is discussed in this part.\n"
        "- key_points: 3-8 important points.\n"
        "- chapters: 1-4 logical sections that START within this part (start_segment, title of at most 8 words, 1-2 sentence summary).\n"
        "- topics and keywords discussed in this part.\n"
        "- quotes: up to 4 notable verbatim quotes with their segment number.\n"
        "- insights: advice or recommendations explicitly given in this part (origin \"podcast\", with segment).\n\n"
        f"TRANSCRIPT PART:\n{transcript}"
    )


def reduce_prompt(*, title: str, duration: str, language: str | None, chapter_hint_text: str, notes_json: str) -> str:
    return (
        f"Podcast title (may be a file name): {title}\nDuration: {duration}\n"
        f"Detected spoken language: {language or 'unknown'}\n\n"
        "Below are notes extracted in order from every part of one podcast. Combine them into one coherent result.\n"
        "Choose chapters from the candidate chapters (merge neighbouring candidates about the same topic and keep the "
        "earliest start_segment). Choose quotes ONLY from the candidate quotes, copied exactly with their segment. "
        "Podcast-origin insights must come from the candidate insights with their segment.\n\n"
        f"Produce:\n{_OUTPUT_SPEC.format(chapter_hint=chapter_hint_text)}\n\n"
        f"NOTES (JSON):\n{notes_json}"
    )
