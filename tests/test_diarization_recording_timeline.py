"""Tests for the recording-local anonymous speaker timeline preview.

Most scenarios go through the real evaluation entry (``evaluate_windows`` / ``run_child``) with
a fake sherpa-shaped engine that decodes authored constant-amplitude PCM (voice v = amplitude
1000 * (v + 1)) and renumbers clusters differently on every call. Geometry: 10 s windows,
2 s overlap -> windows [0,10) [8,18) [16,26) [24,30) s for a 30 s input; first-new
boundaries 0, 10, 18, 26 s. No model, network or real audio.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentch import diarization_recording_timeline as tl
from agentch.diarization_recording_timeline import (
    RecordingTimelineBuilder,
    TimelineError,
    build_recording_timeline,
)
from agentch.diarization_window_eval import build_parser, evaluate_windows, run_child
from agentch.diarization_window_links import AdjacentWindowLinks, ClusterLink, WindowDiarization, WindowTurn
from agentch.pcm_windows import PcmWindowConfig
from agentch.streaming_pcm import PcmBlock

SR = 16_000
CFG = PcmWindowConfig(window_samples=10 * SR, overlap_samples=2 * SR, max_source_samples=180 * SR,
                      max_block_samples=SR, max_windows=180)
OLD_KEYS = {"sample_rate", "total_samples", "window_samples", "overlap_samples", "engine_calls", "windows", "adjacencies"}


def render(seconds: float, turns: list[tuple[float, float, int]]) -> np.ndarray:
    pcm = np.zeros(round(seconds * SR), dtype=np.int16)
    for start, end, voice in turns:
        pcm[round(start * SR):round(end * SR)] = 1000 * (voice + 1)
    return pcm


def blocks(pcm: np.ndarray, size: int = 7_919) -> list[PcmBlock]:
    return [PcmBlock(i, pcm[i:i + size].copy()) for i in range(0, len(pcm), size)]


class RenumberingEngine:
    """Constant runs -> turns; cluster numbers change on every call. ``hook(call, turns)`` may edit turns."""

    def __init__(self, hook=None) -> None:  # noqa: ANN001
        self.calls = 0
        self.hook = hook

    def process(self, audio: np.ndarray) -> SimpleNamespace:
        self.calls += 1
        ints = np.round(audio * 32768).astype(np.int32)
        edges = np.flatnonzero(np.diff(ints)) + 1
        turns = []
        for s, e in zip(np.r_[0, edges], np.r_[edges, len(ints)]):
            if ints[s]:
                voice = int(ints[s]) // 1000 - 1
                turns.append((s / SR, e / SR, (voice + 5 * self.calls) % 11))
        if self.hook is not None:
            turns = self.hook(self.calls, turns)
        items = [SimpleNamespace(start=s, end=e, speaker=k) for s, e, k in sorted(turns)]
        return SimpleNamespace(sort_by_start_time=lambda: items)


def run(turns, seconds=30, hook=None):  # noqa: ANN001, ANN201
    return evaluate_windows(blocks(render(seconds, turns)), RenumberingEngine(hook), CFG,
                            expected_total_samples=seconds * SR)


def assert_exact_cover(preview, total):  # noqa: ANN001, ANN201
    assert preview.covered_samples == total
    assert (preview.silence_samples + preview.candidate_samples + preview.unknown_unlinked_samples
            + preview.unknown_overlap_samples + preview.unknown_disagreement_samples) == total


# --- behaviour through the evaluation entry ---------------------------------------------------


def test_one_voice_renumbered_every_window_is_one_continuous_candidate():
    report = run([(0, 30, 0)])
    assert [a.status for a in report.adjacencies] == ["linked"] * 3
    p = report.speaker_preview
    assert (p.candidate_count, p.linked_nodes, p.unlinked_nodes) == (1, 4, 0)
    assert p.candidate_samples == 30 * SR and p.segment_count == 1
    assert_exact_cover(p, 30 * SR)


def test_silent_overlap_breaks_chain_into_separate_candidates():
    report = run([(0, 9, 0), (19, 30, 0)])  # same authored voice, silent overlap [16,18)
    assert [a.status for a in report.adjacencies] == ["linked", "no_active_overlap", "linked"]
    p = report.speaker_preview
    assert p.candidate_count == 2  # two anonymous candidates, not a claim of two people
    assert (p.candidate_samples, p.silence_samples) == (20 * SR, 10 * SR)
    assert p.unknown_unlinked_samples == p.unknown_overlap_samples == p.unknown_disagreement_samples == 0
    assert_exact_cover(p, 30 * SR)


def test_cluster_without_confirmed_link_is_unknown_not_identified():
    report = run([(0, 7, 0), (11, 30, 0)])  # window 0's cluster never reaches an overlap
    p = report.speaker_preview
    assert (p.candidate_count, p.unlinked_nodes) == (1, 1)
    assert p.unknown_unlinked_samples == 7 * SR and p.candidate_samples == 19 * SR
    assert_exact_cover(p, 30 * SR)


def test_turn_overlap_within_owned_interval_is_unknown():
    extra = lambda call, turns: turns + [(2.0, 4.0, 30)] if call == 1 else turns  # noqa: E731
    p = run([(0, 30, 0)], hook=extra).speaker_preview
    assert p.unknown_overlap_samples == 2 * SR and p.candidate_samples == 28 * SR
    assert (p.candidate_count, p.unlinked_nodes) == (1, 1)
    assert_exact_cover(p, 30 * SR)


def test_ambiguous_shared_overlap_is_unknown_and_never_joined():
    extra = lambda call, turns: turns + [(0.0, 2.0, 30)] if call == 2 else turns  # noqa: E731
    report = run([(0, 30, 0)], hook=extra)
    assert report.adjacencies[0].status == "unknown"
    p = report.speaker_preview
    assert p.unknown_unlinked_samples == 8 * SR  # window 0 alone owns [0,8): unlinked
    assert p.unknown_disagreement_samples == 2 * SR  # contested shared interval
    assert p.candidate_samples == 20 * SR and p.candidate_count == 1
    assert_exact_cover(p, 30 * SR)


def test_disagreement_in_shared_geometry_is_not_masked_by_left_label():
    # Window 1 hears the voice only from 8.2 s: still linked (90 %), but [8, 8.2) is one-sided.
    late = lambda call, turns: [(max(s, 0.2), e, k) for s, e, k in turns] if call == 2 else turns  # noqa: E731
    report = run([(0, 30, 0)], hook=late)
    assert report.adjacencies[0].status == "linked"
    p = report.speaker_preview
    assert p.unknown_disagreement_samples == 3_200  # sample exact
    assert p.candidate_samples == 30 * SR - 3_200 and p.candidate_count == 1
    assert_exact_cover(p, 30 * SR)


def test_separate_recordings_get_independent_scopes_and_previews(monkeypatch):
    seen: list[str] = []
    real = tl.link_adjacent_windows

    def spy(left, right):  # noqa: ANN001, ANN202
        seen.append(left.scope)
        return real(left, right)

    monkeypatch.setattr(tl, "link_adjacent_windows", spy)
    a, b = run([(0, 30, 0)]), run([(0, 30, 1)])
    assert len(set(seen[:3])) == len(set(seen[3:])) == 1 and seen[0] != seen[3]
    assert a.speaker_preview.candidate_count == b.speaker_preview.candidate_count == 1
    # A builder never accepts a second recording's window.
    builder = RecordingTimelineBuilder()
    builder.add(w(0, 0, 100_000, [(0, 100_000, 0)], scope="rec-a"))
    with pytest.raises(TimelineError, match="different recordings"):
        builder.add(w(1, 90_000, 190_000, [(90_000, 190_000, 0)], scope="rec-b"))


def test_contradicting_association_fails_closed_through_entry(monkeypatch, tmp_path):
    def bad(left, right):  # noqa: ANN001, ANN202
        cl =sorted({t.cluster for t in left.turns})[0]
        cr = sorted({t.cluster for t in right.turns})[0]
        links = (ClusterLink(cl, cr, 6400, 6400, 6400), ClusterLink(cl, cr, 6400, 6400, 6400))
        return AdjacentWindowLinks(left.index, right.index, right.start_sample, left.end_sample, links)

    monkeypatch.setattr(tl, "link_adjacent_windows", bad)
    with pytest.raises(TimelineError, match="contradicting"):
        run([(0, 30, 0)])
    wav = tmp_path / "v.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(render(30, [(0, 30, 0)]).astype("<i2").tobytes())
    args = build_parser().parse_args(["--wav", str(wav), "--segmentation-model", "/m/s.onnx", "--embedding-model",
                                      "/m/e.onnx", "--window-seconds", "10", "--overlap-seconds", "2"])
    out = run_child(args, engine_factory=lambda _a: RenumberingEngine())
    assert out["result"] == "fail" and "TimelineError" in out["reason"]


def test_report_json_preserves_fields_and_holds_no_labels(tmp_path):
    report = run([(0, 9, 0), (19, 30, 0)])
    data = report.to_json_dict()
    assert OLD_KEYS <= set(data) and set(data) - OLD_KEYS == {"speaker_preview"}
    assert all(isinstance(v, int) for v in data["speaker_preview"].values())
    text = json.dumps(data)
    assert "candidate-" not in text and "scope" not in text and "eval-" not in text
    wav = tmp_path / "v.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(render(30, [(0, 30, 0)]).astype("<i2").tobytes())
    args = build_parser().parse_args(["--wav", str(wav), "--segmentation-model", "/m/s.onnx", "--embedding-model",
                                      "/m/e.onnx", "--window-seconds", "10", "--overlap-seconds", "2"])
    out = run_child(args, engine_factory=lambda _a: RenumberingEngine())
    assert out["result"] == "ok" and out["speaker_preview"]["candidate_count"] == 1
    assert "candidate-" not in json.dumps(out)


def test_single_window_recording_is_all_unknown():
    p = run([(1, 5, 0)], seconds=6).speaker_preview
    assert (p.candidate_count, p.unknown_unlinked_samples, p.silence_samples) == (0, 4 * SR, 2 * SR)


# --- pure builder: geometry, scope and bounds -------------------------------------------------


def w(index, start, end, turns=(), scope="rec"):  # noqa: ANN001, ANN201
    return WindowDiarization(index, start, end, tuple(WindowTurn(s, e, c) for s, e, c in turns), scope)


def test_segments_are_contiguous_and_deduplicated_sample_exact():
    windows = [w(0, 0, 100_000, [(0, 100_000, 3)]), w(1, 90_000, 190_000, [(90_000, 190_000, 8)]),
               w(2, 180_000, 200_001, [(180_000, 200_001, 1)])]
    timeline = build_recording_timeline(windows)
    assert [(s.start_sample, s.end_sample, s.kind, s.candidate) for s in timeline.segments] == [
        (0, 200_001, "candidate", "candidate-1")]
    assert timeline.candidate_samples == 200_001 == timeline.end_sample


def test_mixed_recordings_gaps_skips_and_bad_geometry_fail_closed():
    base = w(0, 0, 100_000)
    for second in (w(1, 90_000, 190_000, scope="other"), w(2, 90_000, 190_000), w(1, 100_001, 190_000),
                   w(1, 0, 190_000), w(1, 90_000, 100_000)):
        builder = RecordingTimelineBuilder()
        builder.add(base)
        with pytest.raises(TimelineError):
            builder.add(second)
    with pytest.raises(TimelineError):
        RecordingTimelineBuilder().add(w(1, 0, 100_000))
    with pytest.raises(TimelineError):
        RecordingTimelineBuilder().add(w(0, 5, 100_000))
    # A sample covered by three windows.
    builder = RecordingTimelineBuilder()
    builder.add(w(0, 0, 100_000))
    builder.add(w(1, 60_000, 160_000))
    with pytest.raises(TimelineError):
        builder.add(w(2, 90_000, 190_000))
    with pytest.raises(TimelineError):
        RecordingTimelineBuilder().finish()


def test_bounds(monkeypatch):
    windows = [w(i, i * 1_000, i * 1_000 + 1_500) for i in range(tl.MAX_TIMELINE_WINDOWS + 1)]
    with pytest.raises(TimelineError, match="windows"):
        build_recording_timeline(windows)
    monkeypatch.setattr(tl, "MAX_TIMELINE_SEGMENTS", 2)
    alternating = [(i * 10_000, i * 10_000 + 5_000, 0) for i in range(5)]
    with pytest.raises(TimelineError, match="segments"):
        build_recording_timeline([w(0, 0, 60_000, alternating)])


def test_failed_add_invalidates_the_whole_provisional_preview(monkeypatch):
    import agentch.diarization_recording_timeline as module

    builder = module.RecordingTimelineBuilder()
    left = WindowDiarization(0, 0, 32000, (WindowTurn(8000, 32000, 1),), "one")
    right = WindowDiarization(1, 16000, 48000, (WindowTurn(16000, 40000, 2),), "one")
    builder.add(left)
    monkeypatch.setattr(module, "MAX_TIMELINE_SEGMENTS", 1)
    with pytest.raises(module.TimelineError, match="timeline segments"):
        builder.add(right)
    with pytest.raises(module.TimelineError, match="discard the entire preview"):
        builder.finish()
    with pytest.raises(module.TimelineError, match="discard the entire preview"):
        builder.add(right)


def test_coverage_cross_check_detects_dropped_output_even_when_counts_agree(monkeypatch):
    builder = RecordingTimelineBuilder()
    builder.add(WindowDiarization(0, 0, 32000, (WindowTurn(10000, 20000, 1),), "one"))
    append = builder._append

    def drop_middle(start, end, kind, candidate):
        if kind != tl.UNKNOWN:
            append(start, end, kind, candidate)

    monkeypatch.setattr(builder, "_append", drop_middle)
    with pytest.raises(TimelineError, match="not contiguous"):
        builder.finish()
