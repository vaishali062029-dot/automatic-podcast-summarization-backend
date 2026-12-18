"""Summarization orchestrator: single-pass for typical podcasts, resumable map-reduce for very long ones."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.services.llm.base import InvalidLLMOutput, LLMClient
from app.services.summarization import prompts
from app.services.summarization.grounding import (
    GroundingStats,
    SegmentRef,
    clean_str_list,
    ground_chapters,
    ground_insights,
    ground_quotes,
)
from app.utils.text import estimate_tokens, format_timestamp

logger = logging.getLogger(__name__)


# Lenient validation models: required core fields, tolerant defaults elsewhere.
class _FinalOut(BaseModel):
    title: str = ""
    short_summary: str
    detailed_summary: str
    key_takeaways: list[Any] = []
    bullet_points: list[Any] = []
    chapters: list[Any] = []
    keywords: list[Any] = []
    topics: list[Any] = []
    quotes: list[Any] = []
    actionable_insights: list[Any] = []


class _MapOut(BaseModel):
    chunk_summary: str
    key_points: list[Any] = []
    chapters: list[Any] = []
    topics: list[Any] = []
    keywords: list[Any] = []
    quotes: list[Any] = []
    insights: list[Any] = []


@dataclass
class SummaryResult:
    title: str
    short_summary: str
    detailed_summary: str
    key_takeaways: list[str]
    bullet_points: list[str]
    keywords: list[str]
    topics: list[str]
    quotes: list[dict[str, Any]]
    actionable_insights: list[dict[str, Any]]
    chapters: list[dict[str, Any]]
    provider: str
    model: str
    strategy: str
    meta: dict[str, Any] = field(default_factory=dict)


def render_segments(segments: list[SegmentRef]) -> str:
    lines = []
    for s in segments:
        speaker = f" | {s.speaker}" if s.speaker else ""
        lines.append(f"[S{s.idx} | {format_timestamp(s.start)}{speaker}] {s.text}")
    return "\n".join(lines)


def chunk_segments(segments: list[SegmentRef], max_tokens: int, overlap: int = 2) -> list[list[SegmentRef]]:
    """Split on segment boundaries into ~max_tokens chunks, repeating `overlap` segments for continuity."""
    chunks: list[list[SegmentRef]] = []
    start = 0
    n = len(segments)
    while start < n:
        tokens = 0
        end = start
        while end < n:
            cost = estimate_tokens(segments[end].text) + 8
            if end > start and tokens + cost > max_tokens:
                break
            tokens += cost
            end += 1
        chunks.append(segments[start:end])
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


class Summarizer:
    def __init__(self, llm: LLMClient, settings: Settings):
        self.llm = llm
        self.settings = settings
        self.calls = 0
        self.models_used: set[str] = set()
        self.tokens_in = 0
        self.tokens_out = 0

    def _generate(self, model_cls: type[BaseModel], *, system: str, prompt: str, schema: dict[str, Any],
                  max_output_tokens: int) -> dict[str, Any]:
        last: Exception | None = None
        for attempt in range(2):  # one repair attempt for malformed/incomplete JSON
            extra = "" if attempt == 0 else "\n\nIMPORTANT: your previous answer was invalid. Return ONLY one complete JSON object with every required field."
            try:
                response = self.llm.generate_json(system=system, prompt=prompt + extra, schema=schema,
                                                  max_output_tokens=max_output_tokens)
                self.calls += 1
                self.models_used.add(response.model)
                self.tokens_in += response.input_tokens or 0
                self.tokens_out += response.output_tokens or 0
                return model_cls.model_validate(response.data).model_dump()
            except (InvalidLLMOutput, ValidationError) as exc:
                logger.warning("LLM output invalid (attempt %d): %s", attempt + 1, exc)
                last = exc
        raise InvalidLLMOutput(f"The AI model returned an invalid summary twice: {last}")

    def summarize(
        self,
        *,
        segments: list[SegmentRef],
        title: str,
        duration: float | None,
        language: str | None,
        summary_language: str = "auto",
        checkpoint: dict[str, Any] | None = None,
        save_checkpoint: Callable[[dict[str, Any]], None] = lambda _cp: None,
        report_progress: Callable[[float, str], None] = lambda _p, _m: None,
    ) -> SummaryResult:
        if not segments:
            raise InvalidLLMOutput("The transcript is empty: no speech was detected in this audio.")
        checkpoint = dict(checkpoint or {})
        system = prompts.SYSTEM_PROMPT.format(
            language_instruction=prompts.language_instruction(summary_language, language)
        )
        transcript = render_segments(segments)
        total_tokens = estimate_tokens(transcript)
        hint = prompts.chapter_hint(duration)
        duration_text = format_timestamp(duration or segments[-1].end)

        if total_tokens <= self.settings.summary_single_pass_max_tokens:
            strategy = "single_pass"
            report_progress(0.1, "Analysing the full transcript")
            raw = self._generate(
                _FinalOut, system=system, schema=prompts.FINAL_SCHEMA,
                prompt=prompts.single_pass_prompt(title=title, duration=duration_text, language=language,
                                                  chapter_hint_text=hint, transcript=transcript),
                max_output_tokens=self.settings.llm_max_output_tokens,
            )
            n_chunks = 1
        else:
            strategy = "map_reduce"
            chunks = chunk_segments(segments, self.settings.summary_chunk_tokens)
            n_chunks = len(chunks)
            saved = checkpoint.get("map_results") or {}
            if checkpoint.get("map_chunk_count") != n_chunks:
                saved = {}  # chunking changed (e.g. settings) -> cannot reuse partial results
            previous_context: str | None = None
            for i, chunk in enumerate(chunks):
                key = str(i)
                if key not in saved:
                    report_progress(0.05 + 0.75 * i / n_chunks, f"Analysing part {i + 1} of {n_chunks}")
                    saved[key] = self._generate(
                        _MapOut, system=system, schema=prompts.MAP_SCHEMA,
                        prompt=prompts.map_prompt(part=i + 1, total=n_chunks, first_seg=chunk[0].idx,
                                                  last_seg=chunk[-1].idx, previous_context=previous_context,
                                                  transcript=render_segments(chunk)),
                        max_output_tokens=4096,
                    )
                    checkpoint.update({"map_results": saved, "map_chunk_count": n_chunks})
                    save_checkpoint(checkpoint)
                previous_context = saved[key].get("chunk_summary")
            report_progress(0.85, "Combining all parts into the final summary")
            notes = [{"part": int(k) + 1, **v} for k, v in sorted(saved.items(), key=lambda kv: int(kv[0]))]
            raw = self._generate(
                _FinalOut, system=system, schema=prompts.FINAL_SCHEMA,
                prompt=prompts.reduce_prompt(title=title, duration=duration_text, language=language,
                                             chapter_hint_text=hint, notes_json=json.dumps(notes, ensure_ascii=False)),
                max_output_tokens=self.settings.llm_max_output_tokens,
            )

        report_progress(0.95, "Verifying quotes and timestamps against the transcript")
        stats = GroundingStats()
        result = SummaryResult(
            title=" ".join(str(raw.get("title") or "").split())[:300],
            short_summary=raw["short_summary"].strip(),
            detailed_summary=raw["detailed_summary"].strip(),
            key_takeaways=clean_str_list(raw.get("key_takeaways"), limit=12),
            bullet_points=clean_str_list(raw.get("bullet_points"), limit=25),
            keywords=clean_str_list(raw.get("keywords"), limit=20, max_len=60),
            topics=clean_str_list(raw.get("topics"), limit=12, max_len=80),
            quotes=ground_quotes(raw.get("quotes"), segments, stats),
            actionable_insights=ground_insights(raw.get("actionable_insights"), segments, stats),
            chapters=ground_chapters(raw.get("chapters"), segments, duration, stats),
            provider=self.llm.provider,
            model=", ".join(sorted(self.models_used)) or "unknown",
            strategy=strategy,
        )
        result.meta = {
            "llm_calls": self.calls,
            "chunks": n_chunks,
            "estimated_transcript_tokens": total_tokens,
            "input_tokens": self.tokens_in or None,
            "output_tokens": self.tokens_out or None,
            "dropped_quotes": stats.dropped_quotes,
            "relabelled_insights": stats.relabelled_insights,
            "dropped_chapters": stats.dropped_chapters,
        }
        return result
