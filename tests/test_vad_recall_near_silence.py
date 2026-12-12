"""near_silence_only comparator for the offline VAD recall benchmark (synthetic audio only)."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from agentch.audio import PcmAudio
from agentch.vad_recall_eval import EvalInputError, evaluate, load_manifest, near_silence_kept

RATE = 16_000


def _write(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as h:
        h.setnchannels(1)
        h.setsampwidth(2)
        h.setframerate(RATE)
        h.writeframes(samples.astype(np.int16).tobytes())


def manifest(tmp_path: Path, clips: list[dict]) -> Path:
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"clips": clips}))
    return p


def pcm(segments: list[tuple[int, int, int]], total_ms: int, extra_samples: int = 0) -> PcmAudio:
    """segments: (start_ms, end_ms, amplitude); amplitude is a +/- square wave so RMS == amplitude."""
    s = np.zeros(total_ms * RATE // 1000 + extra_samples, dtype=np.int16)
    for a, b, amp in segments:
        n = (b - a) * RATE // 1000
        s[a * RATE // 1000: b * RATE // 1000] = np.where(np.arange(n) % 2 == 0, amp, -amp)
    return PcmAudio(samples=s, sample_rate=RATE)


def test_sustained_exact_silence_removed_with_guards_in_source_time():
    audio = pcm([(0, 990, 8000), (4020, 6000, 8000)], 6000)
    assert near_silence_kept(audio) == [(0, 990 + 450), (4020 - 450, 6000)]


def test_sub_second_gap_is_kept():
    audio = pcm([(0, 990, 8000), (1890, 3000, 8000)], 3000)
    assert near_silence_kept(audio) == [(0, 3000)]


def test_audible_low_noise_is_kept():
    # amplitude 30 ~= -60.8 dBFS: quiet ambient noise, above the -65 dBFS default.
    audio = pcm([(0, 5000, 30)], 5000)
    assert near_silence_kept(audio) == [(0, 5000)]
    # but amplitude 10 (~ -70 dBFS) with the same layout counts as near-silence.
    assert near_silence_kept(pcm([(0, 4980, 10)], 4980)) == []  # 4980 ms = 166 whole frames


def test_leading_silence_needs_no_guard_and_positions_stay_source_relative():
    audio = pcm([(3000, 4500, 8000)], 6000)
    assert near_silence_kept(audio) == [(3000 - 450, 4500 + 450)]


def test_trailing_partial_frame_is_kept_and_guarded():
    audio = pcm([(0, 990, 8000)], 3000, extra_samples=100)  # 100-sample tail, all zeros
    kept = near_silence_kept(audio)
    assert kept[0] == (0, 990 + 450)
    assert kept[-1][1] == audio.duration_ms and kept[-1][0] == 3000 - 450


@pytest.mark.parametrize("kw", [{"threshold_dbfs": -40.0}, {"threshold_dbfs": float("nan")},
                                {"min_run_ms": 500}, {"guard_ms": 100}])
def test_bounds(kw):
    with pytest.raises(EvalInputError):
        near_silence_kept(pcm([], 2000), **kw)


def test_evaluate_reports_near_silence_even_when_silero_says_no_speech(tmp_path):
    # Noise floor (amp 30) everywhere, with exact digital silence 2010..4020 and loud speech 0..990.
    samples = np.where(np.arange(6000 * RATE // 1000) % 2 == 0, 30, -30).astype(np.int16)
    samples[: 990 * 16] = 8000
    samples[2010 * 16: 4020 * 16] = 0
    _write(tmp_path / "n.wav", samples)
    _write(tmp_path / "d.wav", pcm([(0, 990, 8000)], 2000).samples)
    clips, durs = load_manifest(manifest(tmp_path, [
        {"id": "n", "wav": "n.wav", "split": "holdout", "speech": [[0, 990]], "noise": [[990, 2010]]},
        {"id": "d", "wav": "d.wav", "speech": [[0, 990]]},
    ]))
    res = evaluate(clips, durs, lambda *a: [], thresholds=[0.5], pads_ms=[350])
    ns = res["near_silence_only"]
    assert ns["method"] == "near_silence_only" and ns["threshold_dbfs"] == -65.0
    n = ns["per_clip"]["n"]
    assert n["noise_retained_ms"] == 1020  # audible noise kept although the Silero stub kept nothing
    assert n["retained_ms"] == 6000 - (4020 - 450 - (2010 + 450))
    assert ns["by_split"]["holdout"]["speech_recall"] == 1.0 and ns["by_split"]["dev"] is not None
    assert res["candidates"][0]["per_clip"]["n"]["retained_ms"] == 0
    assert "gate" in ns
