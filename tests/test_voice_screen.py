"""Local speech screening only. A refusal must never modify the source used by ASR."""

from dataclasses import dataclass

import numpy as np
import pytest
from conftest import SILENCE, SOFT, synth_samples

from agentch.audio import PcmAudio
from agentch.diarization import DiarizationError, DiarizationTurn
from agentch.voice_screen import screen_span


@dataclass
class Detector:
    turns: list[DiarizationTurn]
    calls: int = 0

    def detect(self, pcm):
        self.calls += 1
        return self.turns


def utterance():
    return PcmAudio(synth_samples([(500, SILENCE), (4000, SOFT), (500, SILENCE)]), 16000)


def test_single_local_cluster_preserves_quiet_waveform_and_only_counts_speech_once():
    audio = utterance()
    original = audio.samples.copy()
    detector = Detector([DiarizationTurn(500, 2400, 1), DiarizationTurn(2400, 4500, 1)])
    decision = screen_span(audio, detector)
    assert decision.code == "eligible" and decision.quality.speech_ms == 4000
    assert not decision.quality.noisy and not decision.quality.overlap
    assert np.array_equal(audio.samples, original)


@pytest.mark.parametrize(("turns", "expected"), [
    ([], "insufficient_speech"),
    ([(500, 3499, 1)], "insufficient_speech"),
    ([(500, 4000, 1), (3999, 4600, 2)], "overlap"),
    ([(500, 2000, 1), (2050, 4450, 2)], "multiple_speakers"),
    ([(500, 4000, 1), (1100, 1200, 1)], "overlap"),
    ([(500, 5500, 1)], "invalid_turns"),
    ([(500, 1000, 1), (0, 500, 1)], "invalid_turns"),
    ([(500, 1000, True)], "invalid_turns"),
    ([(500, 500, 1)], "invalid_turns"),
])
def test_unusable_turns_cannot_authorize_embedding(turns, expected):
    result = screen_span(utterance(), Detector([DiarizationTurn(*t) for t in turns]))
    assert result.quality is None and result.code == expected


def test_noisy_stationary_clipped_and_inactive_spans_are_withheld_before_model_inference():
    detector = Detector([DiarizationTurn(0, 5000, 1)])
    for samples in (
        np.zeros(80000, dtype=np.int16),
        np.full(80000, 32767, dtype=np.int16),
        np.random.default_rng(311).normal(0, 3300, 80000).astype(np.int16),
        synth_samples([(500, 0.0), (4000, 0.001), (500, 0.0)]),
        synth_samples([(500, 0.0), (4000, 1.5), (500, 0.0)]),
    ):
        assert screen_span(PcmAudio(samples, 16000), detector).quality is None
    assert detector.calls == 0


@pytest.mark.parametrize("samples", [47999, 240001])
def test_reject_lengths_outside_three_to_fifteen_seconds(samples):
    result = screen_span(PcmAudio(np.zeros(samples, dtype=np.int16), 16000), Detector([]))
    assert result.code == "invalid_audio" and result.quality is None


def test_detector_failure_cannot_turn_into_a_clean_span_or_leak_a_path():
    class Unavailable:
        def detect(self, pcm):
            raise DiarizationError("sensitive/path/to/model")

    result = screen_span(utterance(), Unavailable())
    assert result.code == "detector_failed" and result.quality is None
    assert "sensitive" not in repr(result)


def test_counts_keep_a_wrong_identity_separate_from_a_miss_or_a_correct_abstention():
    from scripts.evaluate_speaker_screen import Counts

    counts = Counts()
    for expected, actual in (("a", "a"), ("a", "b"), ("a", None), (None, "a"), (None, None)):
        counts.add(expected, actual)
    assert counts == Counts(trials=5, correct=1, misses=1, false_ids=2, correct_unknown=1)


def test_generated_only_corpus_has_separate_known_close_unknown_noise_and_overlapping_probes():
    from collections import Counter
    from scripts.evaluate_speaker_screen import _cases

    probes = [[synth_samples([(60, SOFT)], seed=turn * 10 + i) for i in range(5)] for turn in range(4)]
    cases = list(_cases(probes))
    assert Counter(group for group, _, _ in cases) == {
        "distinct": 8, "close": 8, "unregistered": 4, "noise": 16, "overlap": 24,
    }
    for group, expected, samples in cases:
        assert (expected is None) == (group in {"unregistered", "noise", "overlap"})
        assert samples.dtype == np.int16 and np.max(np.abs(samples)) <= 26000
