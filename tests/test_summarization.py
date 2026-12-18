"""Unit tests for chunking and grounding (anti-hallucination) logic."""

from app.services.summarization.grounding import (
    GroundingStats,
    SegmentRef,
    clean_str_list,
    ground_chapters,
    ground_insights,
    ground_quotes,
)
from app.services.summarization.summarizer import chunk_segments, render_segments
from app.utils.text import best_window_similarity, format_timestamp, normalize_for_match

SEGS = [
    SegmentRef(0, 0.0, 30.0, "Welcome everyone. Today we're talking about climate policy and carbon taxes.", "Speaker 1"),
    SegmentRef(1, 30.0, 70.0, "I think a carbon tax is the most efficient tool we have, honestly.", "Speaker 2"),
    SegmentRef(2, 70.0, 120.0, "But it has to be paired with rebates so that poorer households aren't hurt.", "Speaker 2"),
    SegmentRef(3, 120.0, 200.0, "Let's move on to renewable energy and the grid.", "Speaker 1"),
]


def test_format_timestamp():
    assert format_timestamp(5) == "00:05"
    assert format_timestamp(3725) == "1:02:05"
    assert format_timestamp(None) == "00:00"


def test_similarity_tolerates_punctuation_and_case():
    hay = normalize_for_match(SEGS[1].text)
    assert best_window_similarity(normalize_for_match("A carbon tax is the most efficient tool we have"), hay) == 1.0
    assert best_window_similarity(normalize_for_match("solar panels are cheaper than coal"), hay) < 0.6


def test_quotes_are_verified_against_transcript():
    stats = GroundingStats()
    quotes = ground_quotes([
        {"segment": 1, "text": "\"I think a carbon tax is the most efficient tool we have, honestly.\""},
        {"segment": 0, "text": "But it has to be paired with rebates"},  # wrong citation, exists in S2
        {"segment": 2, "text": "Nuclear power is the only realistic solution for the future."},  # fabricated
        {"segment": 1, "text": "ok"},  # too short to verify
        {"segment": 1, "text": "I think a carbon tax is the most efficient tool we have, honestly."},  # duplicate
    ], SEGS, stats)
    assert [(q["segment"], q["start_seconds"]) for q in quotes] == [(1, 30.0), (2, 70.0)]
    assert quotes[0]["speaker"] == "Speaker 2"
    assert stats.dropped_quotes == 2


def test_chapters_use_real_timestamps_and_are_cleaned():
    stats = GroundingStats()
    chapters = ground_chapters([
        {"start_segment": 3, "title": "Renewables", "summary": "Grid."},
        {"start_segment": 1, "title": "Carbon tax", "summary": "Tax."},
        {"start_segment": "S0", "title": "Intro", "summary": "Hi."},
        {"start_segment": 42, "title": "Ghost", "summary": "No such segment."},
        {"start_segment": 3, "title": "", "summary": "No title."},
    ], SEGS, 200.0, stats)
    assert [(c["title"], c["start_seconds"], c["end_seconds"]) for c in chapters] == [
        ("Intro", 0.0, 30.0), ("Carbon tax", 30.0, 120.0), ("Renewables", 120.0, 200.0)]
    assert stats.dropped_chapters == 2


def test_first_chapter_forced_to_start_and_close_chapters_merged():
    stats = GroundingStats()
    segs = [SegmentRef(i, i * 10.0, i * 10.0 + 10, f"text {i}") for i in range(10)]
    chapters = ground_chapters([{"start_segment": 2, "title": "A", "summary": ""},
                                {"start_segment": 3, "title": "B", "summary": ""},  # 10 s after A -> merged
                                {"start_segment": 8, "title": "C", "summary": ""}], segs, 100.0, stats)
    assert [(c["title"], c["start_seconds"]) for c in chapters] == [("A", 0.0), ("C", 80.0)]


def test_insights_origin_is_verified():
    stats = GroundingStats()
    items = ground_insights([
        {"text": "Pair carbon taxes with rebates.", "origin": "podcast", "segment": 2},
        {"text": "Invest in batteries.", "origin": "podcast", "segment": None},
        {"text": "Read more about policy.", "origin": "ai", "segment": None},
        {"text": "AI 2", "origin": "ai"}, {"text": "AI 3", "origin": "ai"}, {"text": "AI 4", "origin": "ai"},
    ], SEGS, stats)
    assert items[0] == {"text": "Pair carbon taxes with rebates.", "origin": "podcast", "segment": 2,
                        "start_seconds": 70.0, "speaker": "Speaker 2"}
    assert [i["origin"] for i in items] == ["podcast", "ai", "ai", "ai"]  # max 3 AI suggestions
    assert stats.relabelled_insights == 1


def test_clean_str_list():
    assert clean_str_list([" - Alpha ", "alpha", "", None, 5, "Beta"], limit=10) == ["Alpha", "Beta"]


def test_chunking_respects_budget_and_overlaps():
    segs = [SegmentRef(i, i * 5.0, i * 5.0 + 5, "word " * 40) for i in range(20)]  # ~50 tokens each
    chunks = chunk_segments(segs, max_tokens=200, overlap=2)
    assert len(chunks) > 1
    assert chunks[0][0].idx == 0 and chunks[-1][-1].idx == 19
    for a, b in zip(chunks, chunks[1:]):
        assert b[0].idx == a[-1].idx - 1  # two-segment overlap
    covered = {s.idx for c in chunks for s in c}
    assert covered == set(range(20))


def test_chunking_handles_single_huge_segment():
    segs = [SegmentRef(0, 0, 10, "word " * 5000), SegmentRef(1, 10, 20, "short")]
    chunks = chunk_segments(segs, max_tokens=100)
    assert [len(c) for c in chunks][0] == 1 and chunks[-1][-1].idx == 1


def test_render_segments_labels():
    text = render_segments(SEGS[:2])
    assert text.splitlines()[1].startswith("[S1 | 00:30 | Speaker 2] I think")
