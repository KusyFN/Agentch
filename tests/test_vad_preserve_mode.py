"""Opt-in AGENTCH_VAD_MODE=preserve (recall-first, near-silence-only removal). Synthetic audio, fake provider only."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from conftest import Harness, wav_bytes
from test_streaming_checkpoint import FingerprintedSource, _checkpoint, _fail_at, _retry_delay
from test_streaming_worker import ArrayStream, CountingProvider, _chunks, _streaming_worker

from agentch.analysis_checkpoint import analysis_fingerprint
from agentch.audio import TARGET_SAMPLE_RATE, PcmAudio, detect_speech_regions, plan_chunks
from agentch.config import PRESERVE_MAX_CHUNK_MS, ConfigError, Settings, VadSettings
from agentch.providers import TranscriptionError
from agentch.streaming_chunks import analyze_pcm_stream

SR = TARGET_SAMPLE_RATE
# Existing end-to-end assertions keep the PR #59 behaviour via an explicit 60000 ms opt-in.
PRESERVE = VadSettings(mode="preserve", max_chunk_ms=60_000)
PRESERVE_5MIN = VadSettings(mode="preserve", max_chunk_ms=PRESERVE_MAX_CHUNK_MS)


def _audio(parts: list[tuple[int, int, float]], total_ms: int, seed: int = 1, tail_samples: int = 0) -> np.ndarray:
    """parts: (start_ms, end_ms, amplitude). Amplitude < 0 => white noise of |amplitude|; else a 220 Hz tone."""
    rng = np.random.default_rng(seed)
    out = np.zeros(total_ms * SR // 1000 + tail_samples, dtype=np.float64)
    for start, end, amp in parts:
        a, b = start * SR // 1000, end * SR // 1000
        if amp < 0:
            out[a:b] = rng.normal(0.0, -amp, b - a)
        else:
            out[a:b] = amp * np.sin(2 * np.pi * 220 * np.arange(b - a) / SR)
    return np.clip(np.round(out), -32768, 32767).astype(np.int16)


def _regions(samples: np.ndarray, vad: VadSettings = PRESERVE) -> list[tuple[int, int]]:
    return [(r.start_ms, r.end_ms) for r in detect_speech_regions(PcmAudio(samples, SR), vad).regions]


# --- detection ---------------------------------------------------------------------------


def test_weak_and_noisy_sound_is_retained_while_long_silence_is_skipped() -> None:
    # weak far speech (~-50 dBFS tone, well below what a speech VAD must trust), steady noise, digital silence
    samples = _audio([(0, 2010, 100.0), (5010, 8010, -60.0)], 9990)
    assert _regions(samples) == [(0, 2010 + 450), (5010 - 450, 8010 + 450)]


def test_short_silence_and_noise_floor_audio_keep_everything() -> None:
    assert _regions(_audio([(0, 2000, 80.0), (2900, 5000, 80.0)], 5000)) == [(0, 5000)]  # 900 ms gap < 1 s
    assert _regions(_audio([(0, 6000, -30.0)], 6000)) == [(0, 6000)]  # constant noise: nothing removed


def test_partial_trailing_frame_is_never_judged_silent() -> None:
    samples = _audio([(0, 990, 100.0)], 3000, tail_samples=100)  # silence up to a partial last frame
    duration = len(samples) * 1000 // SR
    regions = _regions(samples)
    assert regions[-1][1] == duration and regions[-1][0] < duration
    assert regions[0] == (0, 990 + 450)


def test_both_frame_paths_agree_and_cover_every_sample_outside_removed_interiors() -> None:
    samples = _audio([(0, 1500, 60.0), (4000, 4100, 300.0), (7000, 20_000, -40.0)], 24_000, tail_samples=37)
    memory = detect_speech_regions(PcmAudio(samples, SR), PRESERVE)
    streamed = analyze_pcm_stream(ArrayStream(samples, 7_919), PRESERVE, max_samples=len(samples), sample_rate=SR)
    assert streamed.vad == memory
    # every removed interval is near-silent in the source and at least min_run - guards long
    levels_ok = True
    prev = 0
    for r in memory.regions:
        gap = samples[prev * SR // 1000 : r.start_ms * SR // 1000]
        if gap.size:
            levels_ok &= int(np.abs(gap.astype(np.int32)).max()) <= 20
        prev = r.end_ms
    assert levels_ok


def test_chunks_are_contiguous_bounded_and_never_overlap() -> None:
    samples = _audio([(0, 150_000, -50.0), (152_000, 200_000, 70.0)], 200_000)
    regions = detect_speech_regions(PcmAudio(samples, SR), PRESERVE).regions
    plans = plan_chunks(regions, PRESERVE.max_chunk_ms)
    assert all(0 < p.duration_ms <= 60_000 for p in plans)
    assert all(a.end_ms <= b.start_ms for a, b in zip(plans, plans[1:], strict=False))
    covered = sum(p.duration_ms for p in plans)
    assert covered == sum(r.end_ms - r.start_ms for r in regions)
    for r in regions:  # each retained region is tiled exactly by its own chunks
        inside = [p for p in plans if r.start_ms <= p.start_ms < r.end_ms]
        assert inside[0].start_ms == r.start_ms and inside[-1].end_ms == r.end_ms
        assert all(a.end_ms == b.start_ms for a, b in zip(inside, inside[1:], strict=False))


def test_default_energy_mode_is_unchanged() -> None:
    samples = _audio([(0, 2000, 3000.0), (5000, 8000, -60.0)], 10_000)
    assert VadSettings().mode == "energy"
    assert _regions(samples, VadSettings()) == _regions(samples, replace(VadSettings(), near_silence_dbfs=-80.0))
    assert _regions(samples, VadSettings()) != _regions(samples)


# --- configuration ------------------------------------------------------------------------


def test_env_opt_in_and_chunk_cap(tmp_path) -> None:  # type: ignore[no-untyped-def]
    base = {"AGENTCH_DATA_DIR": str(tmp_path)}
    default = Settings.from_env(base)
    assert default.vad == VadSettings() and default.vad.max_chunk_ms == 600_000
    preserve = Settings.from_env({**base, "AGENTCH_VAD_MODE": "preserve"})
    assert PRESERVE_MAX_CHUNK_MS == 300_000
    assert preserve.vad.mode == "preserve" and preserve.vad.max_chunk_ms == 300_000
    for explicit in ("30000", "60000", "300000"):
        chosen = Settings.from_env({**base, "AGENTCH_VAD_MODE": "preserve", "AGENTCH_VAD_MAX_CHUNK_MS": explicit})
        assert chosen.vad.max_chunk_ms == int(explicit)
    for too_long in ("300001", "600000"):
        with pytest.raises(ConfigError):
            Settings.from_env({**base, "AGENTCH_VAD_MODE": "preserve", "AGENTCH_VAD_MAX_CHUNK_MS": too_long})
    with pytest.raises(ConfigError):
        Settings.from_env({**base, "AGENTCH_VAD_MODE": "silero"})
    # energy mode defaults and explicit values are untouched by the preserve cap
    energy = Settings.from_env({**base, "AGENTCH_VAD_MODE": "energy"})
    assert energy.vad == VadSettings() and energy.vad.max_chunk_ms == 600_000
    assert Settings.from_env({**base, "AGENTCH_VAD_MAX_CHUNK_MS": "600000"}).vad.max_chunk_ms == 600_000


# --- checkpoint fingerprint ---------------------------------------------------------------


def test_fingerprint_default_unchanged_and_mode_sensitive() -> None:
    fp = lambda vad: analysis_fingerprint(vad, sample_rate=SR, max_samples=1000)  # noqa: E731
    base = fp(VadSettings())
    # preserve-only knobs do not touch the default fingerprint (no needless pass-1 reruns after upgrade)
    assert fp(replace(VadSettings(), near_silence_dbfs=-70.0)) == base
    energy_60s = replace(VadSettings(), max_chunk_ms=60_000)
    assert fp(replace(energy_60s, mode="preserve")) != fp(energy_60s)
    assert fp(replace(PRESERVE, near_silence_dbfs=-70.0)) != fp(PRESERVE)
    assert fp(replace(PRESERVE, near_silence_guard_ms=500)) != fp(PRESERVE)
    assert fp(replace(PRESERVE, near_silence_min_run_ms=2000)) != fp(PRESERVE)
    # an old 60 s preserve fingerprint is stable but differs from the new 5 min default, so a
    # leftover 60 s checkpoint is rejected rather than reused under the new cap
    assert fp(VadSettings(mode="preserve", max_chunk_ms=60_000)) == fp(PRESERVE)
    assert fp(PRESERVE_5MIN) != fp(PRESERVE)


def test_five_minute_default_sends_one_chunk_where_60s_opt_in_sends_five() -> None:
    samples = _audio([(0, 300_000, -50.0)], 300_000)  # steady noise: nothing is removed
    regions = detect_speech_regions(PcmAudio(samples, SR), PRESERVE_5MIN).regions
    assert [(r.start_ms, r.end_ms) for r in regions] == [(0, 300_000)]
    five_min = plan_chunks(regions, PRESERVE_5MIN.max_chunk_ms)
    assert [(p.start_ms, p.end_ms) for p in five_min] == [(0, 300_000)]
    sixty = plan_chunks(regions, PRESERVE.max_chunk_ms)
    assert [(p.start_ms, p.end_ms) for p in sixty] == [(i * 60_000, (i + 1) * 60_000) for i in range(5)]


# --- worker end to end (fake provider) ------------------------------------------------------


def _samples() -> np.ndarray:
    return _audio([(0, 3000, 90.0), (3000, 9000, -45.0), (14_000, 70_000, 120.0)], 75_000, seed=7)


def test_streaming_worker_in_preserve_mode_sends_bounded_non_overlapping_chunks(harness: Harness) -> None:
    calls: list[tuple[str, int]] = []
    samples = _samples()
    recording_id = harness.upload_ok(wav_bytes(samples))
    settings = replace(harness.settings, vad=PRESERVE)
    worker = _streaming_worker(harness, FingerprintedSource(), settings=settings)
    worker._provider = CountingProvider(calls)  # noqa: SLF001
    assert worker.run_once() is True
    assert harness.job_for(recording_id)["status"] == "succeeded"
    chunks = _chunks(harness, recording_id)
    expected = plan_chunks(detect_speech_regions(PcmAudio(samples, SR), PRESERVE).regions, 60_000)
    assert [(s, e) for s, e, _ in chunks] == [(p.start_ms, p.end_ms) for p in expected]
    assert [(s, e) for s, e, _ in chunks][0][0] == 0  # weak start retained
    assert all(e - s <= 60_000 for s, e, _ in chunks)
    assert sorted(calls) == [(recording_id, i) for i in range(len(chunks))]  # one call per chunk, no duplicates


def test_mode_switch_discards_checkpoint_but_never_retranscribes_registered_chunks(harness: Harness) -> None:
    samples = _samples()
    recording_id = harness.upload_ok(wav_bytes(samples))
    # attempt 1 (default energy) completes pass 1, fails in pass 2 -> checkpoint left behind
    first = FingerprintedSource(on_block=_fail_at(1, 3, RuntimeError("synthetic pass-2 failure")))
    _streaming_worker(harness, first).run_once()
    assert _checkpoint(harness, recording_id) is not None
    _retry_delay(harness)
    settings = replace(harness.settings, vad=PRESERVE)
    source = FingerprintedSource()
    calls: list[tuple[str, int]] = []
    worker = _streaming_worker(harness, source, settings=settings)
    worker._provider = CountingProvider(calls)  # noqa: SLF001
    assert worker.run_once() is True
    assert len(source.opened) == 2  # stale energy checkpoint rejected, pass 1 reran in preserve mode
    registered = _chunks(harness, recording_id)
    assert [(s, e) for s, e, _ in registered] == [
        (p.start_ms, p.end_ms)
        for p in plan_chunks(detect_speech_regions(PcmAudio(samples, SR), PRESERVE).regions, 60_000)
    ]
    # switching back afterwards does nothing to the finished recording
    again = FingerprintedSource()
    worker2 = _streaming_worker(harness, again)
    worker2._provider = CountingProvider(calls)  # noqa: SLF001
    worker2.run_once()
    assert again.opened == [] and _chunks(harness, recording_id) == registered
    assert len(calls) == len(registered)


def test_new_five_minute_default_never_rewrites_chunks_registered_at_60s(harness: Harness) -> None:
    samples = _samples()  # 75 s: 60 s opt-in yields >= 2 chunks, 5 min default would yield fewer
    recording_id = harness.upload_ok(wav_bytes(samples))
    calls: list[tuple[str, int]] = []
    first = _streaming_worker(harness, FingerprintedSource(), settings=replace(harness.settings, vad=PRESERVE))
    first._provider = CountingProvider(calls)  # noqa: SLF001
    assert first.run_once() is True
    registered = _chunks(harness, recording_id)
    assert len(registered) >= 2 and all(e - s <= 60_000 for s, e, _ in registered)
    again = FingerprintedSource()
    later = _streaming_worker(harness, again, settings=replace(harness.settings, vad=PRESERVE_5MIN))
    later._provider = CountingProvider(calls)  # noqa: SLF001
    later.run_once()
    assert again.opened == [] and _chunks(harness, recording_id) == registered
    assert sorted(calls) == [(recording_id, i) for i in range(len(registered))]  # no duplicates


def test_streaming_worker_with_five_minute_default_sends_one_chunk_per_region(harness: Harness) -> None:
    samples = _samples()
    recording_id = harness.upload_ok(wav_bytes(samples))
    calls: list[tuple[str, int]] = []
    worker = _streaming_worker(harness, FingerprintedSource(), settings=replace(harness.settings, vad=PRESERVE_5MIN))
    worker._provider = CountingProvider(calls)  # noqa: SLF001
    assert worker.run_once() is True
    regions = detect_speech_regions(PcmAudio(samples, SR), PRESERVE_5MIN).regions
    chunks = _chunks(harness, recording_id)
    assert [(s, e) for s, e, _ in chunks] == [(r.start_ms, r.end_ms) for r in regions]
    assert sorted(calls) == [(recording_id, i) for i in range(len(chunks))]


@pytest.mark.parametrize("new_vad", [VadSettings(), PRESERVE_5MIN], ids=["energy", "preserve-5min"])
def test_resume_with_new_settings_keeps_completed_provider_chunks(harness: Harness, new_vad: VadSettings) -> None:
    recording_id = harness.upload_ok(wav_bytes(_samples()))
    calls: list[tuple[str, int]] = []

    class InterruptedProvider(CountingProvider):
        def transcribe(self, path, context, language):
            if context.chunk_index == 1:
                calls.append((context.recording_id, context.chunk_index))
                raise TranscriptionError("synthetic pre-send connection refusal", retryable=True)
            return super().transcribe(path, context, language)

    first = _streaming_worker(harness, FingerprintedSource(), settings=replace(harness.settings, vad=PRESERVE))
    first._provider = InterruptedProvider(calls)
    assert first.run_once()
    assert harness.job_for(recording_id)["status"] == "queued"
    registered_ranges = [(start, end) for start, end, _ in _chunks(harness, recording_id)]
    assert len(registered_ranges) >= 2

    _retry_delay(harness)
    reopened = FingerprintedSource()
    resumed = _streaming_worker(harness, reopened, settings=replace(harness.settings, vad=new_vad))
    resumed._provider = CountingProvider(calls)
    assert resumed.run_once()
    assert harness.job_for(recording_id)["status"] == "succeeded"
    assert reopened.opened == []
    assert [(start, end) for start, end, _ in _chunks(harness, recording_id)] == registered_ranges
    assert calls.count((recording_id, 0)) == 1
    assert calls.count((recording_id, 1)) == 2  # only the known pre-send failure is retried
