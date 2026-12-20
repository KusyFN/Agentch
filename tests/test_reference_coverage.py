"""Repeatable enrollment comparisons without a system synthesizer, ONNX or real audio."""

from collections import Counter
import json
from types import SimpleNamespace

import pytest
from conftest import SOFT, synth_samples
from test_voice_embedding import DummyBackend

from agentch.voice_match_preview import Confirmation, SpanQuality
from scripts import evaluate_speaker_screen as screening


def test_reference_texts_are_unique_and_never_used_as_probes():
    from scripts.evaluate_reference_coverage import REFERENCE_COUNTS, REFERENCE_LINES, _EXTRA_VOICES, _NEW_PROBES

    references = [text for text, _ in REFERENCE_LINES]
    probes = [*screening._PROBES, *screening._EXTRA_PHRASES, *(text for text, _ in _NEW_PROBES)]
    assert REFERENCE_COUNTS == (2, 3, 4, 5)
    assert len(references) == len(set(references)) == max(REFERENCE_COUNTS)
    assert len(set(probes)) == len(probes) == 16
    assert set(references).isdisjoint(probes)
    assert len(set(screening._VOICES + _EXTRA_VOICES)) == 9


def test_same_queries_and_distinct_confirmed_recordings_for_each_size(tmp_path, monkeypatch):
    from scripts import evaluate_reference_coverage as coverage

    audio = synth_samples([(4000, SOFT)])
    monkeypatch.setattr(coverage, "_render", lambda *_: audio)
    monkeypatch.setattr(coverage, "screen_span", lambda *_: SimpleNamespace(quality=SpanQuality(4000, False, False)))
    calls = Counter()

    def refuse(query, templates):
        people = Counter(t.person_id for t in templates)
        size, = set(people.values())
        calls[(size, len(people))] += 1
        assert len({t.recording_id for t in templates}) == len({t.sample_id for t in templates}) == len(templates)
        assert all(t.confirmation is Confirmation.HUMAN_LINK and t.recording_id != query.recording_id for t in templates)
        return SimpleNamespace(candidate_person_id=None, excluded=())

    monkeypatch.setattr(coverage, "preview_recording_match", refuse)
    result = coverage.compare_sizes(tmp_path, DummyBackend(), None)
    for size in (2, 3, 4, 5):
        assert calls[size, 4] == 114 and calls[size, 3] == 24
        row = result["by_reference_count"][str(size)]
        assert row["distinct"]["misses"] == row["close"]["misses"] == 12
        assert row["unregistered"]["correct_unknown"] == 30
        assert row["noise"]["correct_unknown"] == 24
        assert row["overlap"]["correct_unknown"] == 36
        assert row["withheld_close"]["correct_unknown"] == row["withheld_distinct"]["correct_unknown"] == 12
        for counts in row.values():
            assert set(counts) == {"trials", "misses", "correct_unknown", "false_ids", "correct"}
    assert set(result) == {"fixture", "by_reference_count", "calibrated"}
    assert not result["calibrated"] and "per_" not in json.dumps(result)


def test_incomplete_gallery_does_not_masquerade_as_a_zero_error_result(tmp_path, monkeypatch):
    from scripts import evaluate_reference_coverage as coverage

    audio = synth_samples([(4000, SOFT)])
    monkeypatch.setattr(coverage, "_render", lambda *_: audio)
    monkeypatch.setattr(coverage, "screen_span", lambda *_: SimpleNamespace(quality=SpanQuality(4000, False, False)))
    excluded = SimpleNamespace(candidate_person_id=None, excluded=(("duplicate_sample", 1),))
    monkeypatch.setattr(coverage, "preview_recording_match", lambda *_: excluded)
    with pytest.raises(ValueError, match="incomplete"):
        coverage.compare_sizes(tmp_path, DummyBackend(), None)


def test_screened_out_queries_never_create_embeddings_or_automatic_examples(tmp_path, monkeypatch):
    from scripts import evaluate_reference_coverage as coverage

    audio = synth_samples([(4000, SOFT)])
    monkeypatch.setattr(coverage, "_render", lambda *_: audio)
    monkeypatch.setattr(coverage, "screen_span", lambda *_: SimpleNamespace(quality=None))
    backend = DummyBackend()
    result = coverage.compare_sizes(tmp_path, backend, None)
    assert len(backend.seen) == 4 * len(coverage.REFERENCE_LINES)
    for groups in result["by_reference_count"].values():
        assert groups["distinct"]["misses"] + groups["close"]["misses"] == 24
        assert all(group["correct"] == group["false_ids"] == 0 for group in groups.values())
