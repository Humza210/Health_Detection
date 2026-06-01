"""Tests for the streaming risk scanner.

Streaming surveillance is a safety-critical path — the clinician relies on
mid-session alerts. These tests pin down four invariants:

  1. A phrase that straddles two segments is still detected exactly once.
  2. Identical text fed in one big chunk vs. character-by-character produces
     the same canonical scan.
  3. C-SSRS escalation (active + plan/intent -> imminent) fires whenever
     the qualifying hits have arrived, mid-stream.
  4. Per-hit Whisper timestamps are propagated so the UI can jump to audio.
"""
from __future__ import annotations

from app.services.risk_scanner import (
    StreamingRiskScan,
    scan,
)


def test_single_chunk_matches_batch_scan():
    text = "i want to kill myself tonight"
    s = StreamingRiskScan()
    s.feed(text)
    streamed = s.current_scan()
    batch = scan(text)
    assert [h.phrase for h in streamed.hits] == [h.phrase for h in batch.hits]
    assert streamed.overall_severity == batch.overall_severity
    assert streamed.overall_label == batch.overall_label


def test_phrase_straddling_two_chunks_detected_once():
    s = StreamingRiskScan()
    # Split "kill myself" across two segments.
    a = s.feed("i want to kill")
    b = s.feed(" myself tonight")
    phrases = [h.phrase for h in a + b]
    # The straddling phrase must appear exactly once across the two feeds.
    assert phrases.count("kill myself") == 1
    # Final state matches a batch scan over the joined transcript.
    assert s.transcript == "i want to kill myself tonight"
    assert s.current_scan().overall_severity == scan(s.transcript).overall_severity


def test_no_duplicate_emission_on_overlapping_chunks():
    """Even if the streaming buffer rescans a window, hits aren't emitted twice."""
    s = StreamingRiskScan()
    first = s.feed("i wish i was dead.")  # 'wish i was dead' -> passive
    second = s.feed(" the day is fine.")  # rescan window covers part of first
    phrases_first = [h.phrase for h in first]
    phrases_second = [h.phrase for h in second]
    assert "wish i was dead" in phrases_first
    assert "wish i was dead" not in phrases_second
    # Canonical scan still reports it.
    assert any(h.phrase == "wish i was dead" for h in s.current_scan().hits)


def test_cssrs_escalation_fires_mid_stream():
    """active ideation + plan/means in different segments must still bump
    overall severity to 4 (imminent)."""
    s = StreamingRiskScan()
    s.feed("i want to kill myself.")               # suicide_active, sev 3
    pre = s.current_scan()
    assert pre.overall_severity == 3
    s.feed(" i'm going to take all the pills tonight.")   # plan_means, sev 4
    post = s.current_scan()
    assert post.overall_severity == 4
    assert post.overall_label == "imminent"


def test_segment_timestamps_propagate_to_hits():
    s = StreamingRiskScan()
    new = s.feed("i want to kill myself.", segment_start_sec=12.5, segment_end_sec=14.0)
    assert new, "expected at least one hit"
    h = next(h for h in new if h.phrase == "kill myself")
    assert h.segment_start_sec == 12.5
    assert h.segment_end_sec == 14.0


def test_empty_chunk_returns_no_hits():
    s = StreamingRiskScan()
    assert s.feed("") == []
    assert s.feed("   ") == []
    assert s.current_scan().overall_severity == 0


def test_word_boundary_check_holds_across_chunks():
    """'kill' inside 'killing' must not match even when the boundary
    character arrives in the next chunk."""
    s = StreamingRiskScan()
    s.feed("the meeting was killing")
    s.feed(" me a little bit")
    assert not any(h.phrase == "kill" for h in s.current_scan().hits)


def test_streaming_matches_batch_on_long_transcript():
    """Feeding a long realistic transcript chunk-by-chunk produces the same
    canonical scan as a single batch scan() — same hits, same overall."""
    full = (
        "patient says they are tired. they mention that "
        "sometimes they wish i was dead but they would never act on it. "
        "later they say i can't do this anymore, i feel hopeless. "
        "near the end they say i want to kill myself and i'll take all the pills."
    )
    # Split into ~20-char chunks (mimics Whisper segment cadence).
    chunks = [full[i:i + 20] for i in range(0, len(full), 20)]
    s = StreamingRiskScan()
    for c in chunks:
        s.feed(c)
    streamed = s.current_scan()
    batch = scan(full)
    assert {(h.phrase, h.start, h.end) for h in streamed.hits} == \
           {(h.phrase, h.start, h.end) for h in batch.hits}
    assert streamed.overall_severity == batch.overall_severity == 4
