"""Worker integration of the two-pass bounded-memory chunker (agentch.streaming_chunks, Issue #18).

Most tests use a WAV-backed block source (no ffmpeg needed) with odd block sizes so
frame and chunk boundaries fall inside blocks. One test runs the real ffmpeg stream.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import replace
import wave
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
from conftest import STANDARD_PARTS, Harness, WaveDecoder, standard_wav, synth_samples, wav_bytes

from agentch.audio import (
    TARGET_SAMPLE_RATE,
    FfmpegDecoder,
    PcmAudio,
    detect_speech_regions,
    frame_levels_dbfs,
    max_samples_for_duration,
    plan_chunks,
    write_wav_slice,
)
from agentch.config import VadSettings
from agentch.providers import FakeTranscriptionProvider
from agentch.storage import AudioStore
from agentch.streaming_chunks import (
    ChunkBudgetExceededError,
    DecodeMismatchError,
    FfmpegBlockSource,
    FrameLevelAccumulator,
    analyze_pcm_stream,
    plan_files,
)
from agentch.streaming_pcm import PcmBlock, PcmStreamSummary
from agentch.worker import Worker

FFMPEG = shutil.which("ffmpeg")


class ArrayStream:
    """In-process BlockStream over an int16 array; blocks are copies, summary set only at clean end."""

    def __init__(self, samples: np.ndarray, block_samples: int, on_block: Callable[[int], None] | None = None) -> None:
        self._samples = samples
        self._block = block_samples
        self._on_block = on_block
        self.summary: PcmStreamSummary | None = None
        self.entered = self.exited = False

    def __enter__(self) -> ArrayStream:
        self.entered = True
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.exited = True

    def blocks(self) -> Iterator[PcmBlock]:
        count = 0
        for start in range(0, len(self._samples), self._block):
            if self._on_block is not None:
                self._on_block(count)
            count += 1
            chunk = self._samples[start : start + self._block].copy()
            if start + self._block >= len(self._samples):
                self.summary = PcmStreamSummary(total_samples=len(self._samples), block_count=count)
            yield PcmBlock(start_sample=start, samples=chunk)


class WaveBlockSource:
    """Opens the stored WAV for each pass. `mutate(pass_index, samples)` can alter what a pass sees."""

    def __init__(
        self,
        block_samples: int = 7_919,  # prime: blocks never align with 480-sample frames or chunk edges
        mutate: Callable[[int, np.ndarray], np.ndarray] | None = None,
        on_block: Callable[[int, int], None] | None = None,
    ) -> None:
        self._block = block_samples
        self._mutate = mutate
        self._on_block = on_block
        self.opened: list[ArrayStream] = []

    def open(self, path: Path) -> ArrayStream:
        samples = WaveDecoder().decode(path).samples
        pass_index = len(self.opened)
        if self._mutate is not None:
            samples = self._mutate(pass_index, samples)
        hook = None if self._on_block is None else (lambda block: self._on_block(pass_index, block))
        stream = ArrayStream(samples, self._block, hook)
        self.opened.append(stream)
        return stream


class NoDecode(WaveDecoder):
    def decode(self, path: Path) -> PcmAudio:  # pragma: no cover - must not be reached
        raise AssertionError("streaming worker must not decode the whole recording into memory")


def _streaming_worker(harness: Harness, source: WaveBlockSource, **kwargs: object) -> Worker:
    worker = Worker(
        settings=kwargs.pop("settings", harness.settings),  # type: ignore[arg-type]
        store=AudioStore(harness.settings.audio_dir),
        decoder=NoDecode(),
        provider=FakeTranscriptionProvider(),
        clock=harness.clock,
        random_fraction=lambda: 1.0,
        block_source=source,
        **kwargs,  # type: ignore[arg-type]
    )
    harness.workers.append(worker)
    return worker


def _chunks(harness: Harness, recording_id: str) -> list[tuple[int, int, bytes]]:
    from agentch.db import connect

    conn = connect(harness.settings.db_path)
    try:
        rows = conn.execute(
            """SELECT c.start_ms, c.end_ms, a.relative_path FROM chunks c JOIN audio_files a ON a.id = c.audio_file_id
               WHERE c.recording_id = ? ORDER BY c.chunk_index""",
            (recording_id,),
        ).fetchall()
    finally:
        conn.close()
    store = AudioStore(harness.settings.audio_dir)
    return [(row["start_ms"], row["end_ms"], store.resolve(row["relative_path"]).read_bytes()) for row in rows]


# --- pure pipeline equivalence ----------------------------------------------------------


@pytest.mark.parametrize("block_samples", [7, 479, 480, 7_919, 16_000, 10**6])
def test_streamed_levels_and_vad_equal_in_memory(block_samples: int) -> None:
    samples = synth_samples(STANDARD_PARTS, seed=3)
    pcm = PcmAudio(samples, TARGET_SAMPLE_RATE)
    settings = VadSettings()
    accumulator = FrameLevelAccumulator(TARGET_SAMPLE_RATE, settings.frame_ms, len(samples))
    for start in range(0, len(samples), block_samples):
        accumulator.add(samples[start : start + block_samples])
    assert np.array_equal(accumulator.finish(), frame_levels_dbfs(pcm, settings.frame_ms))

    analysis = analyze_pcm_stream(
        ArrayStream(samples, block_samples), settings, max_samples=len(samples), sample_rate=TARGET_SAMPLE_RATE
    )
    assert analysis.vad == detect_speech_regions(pcm, settings)
    assert analysis.duration_ms == pcm.duration_ms


@pytest.mark.parametrize("parts", [[(150, 0.3)], [(40, 0.3)], [(25, 0.0)], [(10, 0.3), (5, 0.0)]])
def test_short_inputs_keep_vad_behaviour(parts: list[tuple[int, float]]) -> None:
    samples = synth_samples(parts)
    pcm = PcmAudio(samples, TARGET_SAMPLE_RATE)
    analysis = analyze_pcm_stream(
        ArrayStream(samples, 7), VadSettings(), max_samples=len(samples), sample_rate=TARGET_SAMPLE_RATE
    )
    assert analysis.vad == detect_speech_regions(pcm, VadSettings())


def test_silence_spanning_blocks_still_merges_and_splits_like_in_memory() -> None:
    # 1.0 s gap (< min_silence 1.5 s) must merge; 2.5 s gap must split, with blocks of 0.25 s.
    parts = [(500, 0.0), (800, 0.3), (1000, 0.0), (800, 0.01), (2500, 0.0), (800, 0.3), (500, 0.0)]
    samples = synth_samples(parts)
    analysis = analyze_pcm_stream(
        ArrayStream(samples, 4_000), VadSettings(), max_samples=len(samples), sample_rate=TARGET_SAMPLE_RATE
    )
    assert analysis.vad == detect_speech_regions(PcmAudio(samples, TARGET_SAMPLE_RATE), VadSettings())
    assert len(analysis.vad.regions) == 2


def test_accumulator_enforces_sample_cap() -> None:
    from agentch.audio import AudioTooLongError

    accumulator = FrameLevelAccumulator(TARGET_SAMPLE_RATE, 30, max_samples=1000)
    accumulator.add(np.zeros(1000, dtype=np.int16))
    with pytest.raises(AudioTooLongError):
        accumulator.add(np.zeros(1, dtype=np.int16))


def test_max_samples_matches_integer_ms_duration_rule() -> None:
    limit = max_samples_for_duration(2)
    assert limit * 1000 // TARGET_SAMPLE_RATE == 2000
    assert (limit + 1) * 1000 // TARGET_SAMPLE_RATE == 2001


def test_plan_files_enforces_chunk_and_byte_budgets() -> None:
    from agentch.audio import SpeechRegion

    plans = plan_chunks([SpeechRegion(0, 1000), SpeechRegion(3000, 4000)], max_chunk_ms=600)
    files = plan_files(plans, sample_rate=16_000, total_samples=64_000, max_chunks=4, max_derived_bytes=10**9)
    assert [(f.first_sample, f.last_sample) for f in files] == [(0, 8000), (8000, 16000), (48000, 56000), (56000, 64000)]
    with pytest.raises(ChunkBudgetExceededError):
        plan_files(plans, sample_rate=16_000, total_samples=64_000, max_chunks=3, max_derived_bytes=10**9)
    total = sum(f.expected_bytes for f in files)
    with pytest.raises(ChunkBudgetExceededError):
        plan_files(plans, sample_rate=16_000, total_samples=64_000, max_chunks=4, max_derived_bytes=total - 1)


# --- worker integration -----------------------------------------------------------------


def test_streaming_worker_produces_the_same_chunks_as_the_in_memory_path(harness: Harness) -> None:
    samples = synth_samples(STANDARD_PARTS, seed=50)
    streamed_id = harness.upload_ok(wav_bytes(samples))
    source = WaveBlockSource()
    assert harness.drain(_streaming_worker(harness, source)) == 1
    assert len(source.opened) == 2 and all(s.entered and s.exited for s in source.opened)

    pcm = PcmAudio(samples, TARGET_SAMPLE_RATE)
    expected_plans = plan_chunks(detect_speech_regions(pcm, harness.settings.vad).regions, harness.settings.vad.max_chunk_ms)
    reference = harness.settings.data_dir / "reference.wav"
    expected = []
    for plan in expected_plans:
        write_wav_slice(reference, pcm, plan.start_ms, plan.end_ms)
        expected.append((plan.start_ms, plan.end_ms, reference.read_bytes()))
    assert len(expected) == 2
    assert _chunks(harness, streamed_id) == expected  # byte-identical files, same original offsets
    assert harness.job_for(streamed_id)["status"] == "succeeded"
    assert harness.get(f"/v1/recordings/{streamed_id}").json()["status"] == "transcribed"


def test_chunk_payload_is_the_exact_original_sample_range(harness: Harness) -> None:
    samples = synth_samples(STANDARD_PARTS, seed=51)
    recording_id = harness.upload_ok(wav_bytes(samples))
    harness.drain(_streaming_worker(harness, WaveBlockSource(block_samples=333)))
    for start_ms, end_ms, data in _chunks(harness, recording_id):
        path = harness.settings.data_dir / "check.wav"
        path.write_bytes(data)
        with wave.open(str(path), "rb") as wav_file:
            payload = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
        assert np.array_equal(payload, samples[start_ms * 16 : end_ms * 16])


def test_second_pass_mismatch_is_retried_and_leaves_no_chunk_files(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=52))

    def flip_one_sample(pass_index: int, samples: np.ndarray) -> np.ndarray:
        if pass_index == 1:
            samples = samples.copy()
            samples[-1] ^= 1
        return samples

    worker = _streaming_worker(harness, WaveBlockSource(mutate=flip_one_sample))
    assert worker.run_once() is True
    job = harness.job_for(recording_id)
    assert job["status"] == "queued" and "DecodeMismatchError" in job["last_error"]
    assert not (harness.settings.audio_dir / "chunks" / recording_id).exists()
    assert _chunks(harness, recording_id) == []
    assert issubclass(DecodeMismatchError, Exception)


def test_chunk_count_budget_fails_before_any_chunk_is_written(harness: Harness) -> None:
    settings = replace(harness.settings, max_chunks_per_recording=1)
    recording_id = harness.upload_ok(standard_wav(seed=53))
    source = WaveBlockSource()
    worker = _streaming_worker(harness, source, settings=settings)
    worker.run_once()
    job = harness.job_for(recording_id)
    assert job["status"] == "failed" and "limit is 1" in job["last_error"]
    assert len(source.opened) == 1  # pass 2 never started
    assert not (harness.settings.audio_dir / "chunks" / recording_id).exists()


def test_insufficient_disk_space_is_retryable_and_writes_nothing(harness: Harness) -> None:
    settings = replace(harness.settings, min_free_disk_bytes=1 << 62)
    recording_id = harness.upload_ok(standard_wav(seed=54))
    source = WaveBlockSource()
    _streaming_worker(harness, source, settings=settings).run_once()
    job = harness.job_for(recording_id)
    assert job["status"] == "queued" and "headroom" in job["last_error"]
    assert len(source.opened) == 1
    assert not (harness.settings.audio_dir / "chunks" / recording_id).exists()


def test_over_long_audio_fails_permanently_in_pass_one(harness: Harness) -> None:
    settings = replace(harness.settings, max_audio_duration_seconds=5)
    recording_id = harness.upload_ok(standard_wav(seed=55))  # 9 s
    source = WaveBlockSource()
    _streaming_worker(harness, source, settings=settings).run_once()
    job = harness.job_for(recording_id)
    assert job["status"] == "failed" and "longer than" in job["last_error"]
    assert len(source.opened) == 1


def test_lease_is_renewed_during_progress_and_loss_stops_the_stream(harness: Harness) -> None:
    from agentch.db import connect

    recording_id = harness.upload_ok(standard_wav(seed=56))
    ticks = iter(range(0, 10**6, 400))  # every monotonic read advances 400 s > lease/4 (300 s)
    expiries: list[int] = []

    def observe(pass_index: int, block: int) -> None:
        conn = connect(harness.settings.db_path)
        try:
            expiries.append(conn.execute("SELECT lease_expires_at_ms FROM jobs").fetchone()[0])
        finally:
            conn.close()
        harness.clock.advance(seconds=1)

    worker = _streaming_worker(harness, WaveBlockSource(on_block=observe), monotonic=lambda: float(next(ticks)))
    assert worker.run_once() is True
    assert harness.job_for(recording_id)["status"] == "succeeded"
    assert len(set(expiries)) > 2  # renewed repeatedly while blocks arrived, not only before each pass

    # A replaced worker stops inside the stream and writes nothing.
    stale_id = harness.upload_ok(standard_wav(seed=57))

    def steal(pass_index: int, block: int) -> None:
        if pass_index == 0 and block == 3:
            conn = connect(harness.settings.db_path)
            try:
                with conn:
                    conn.execute("UPDATE jobs SET lease_generation = lease_generation + 100 WHERE recording_id = ?",
                                 (stale_id,))
            finally:
                conn.close()

    ticks2 = iter(range(0, 10**6, 400))
    source = WaveBlockSource(on_block=steal)
    stale = _streaming_worker(harness, source, monotonic=lambda: float(next(ticks2)))
    assert stale.run_once() is True
    assert len(source.opened) == 1 and source.opened[0].exited
    assert _chunks(harness, stale_id) == []
    assert harness.job_for(stale_id)["status"] == "running"  # untouched by the stale worker


# --- generation-isolated publishing ------------------------------------------------------


class CountingProvider(FakeTranscriptionProvider):
    def __init__(self, calls: list[tuple[str, int]]) -> None:
        super().__init__()
        self._calls = calls

    def transcribe(self, path, context, language):  # type: ignore[no-untyped-def]
        self._calls.append((context.recording_id, context.chunk_index))
        return super().transcribe(path, context, language)


def _db_rows(harness: Harness, sql: str, params: tuple = ()) -> list[dict]:
    from agentch.db import connect

    conn = connect(harness.settings.db_path)
    try:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def _chunk_paths(harness: Harness, recording_id: str) -> list[str]:
    return [
        row["relative_path"] for row in _db_rows(
            harness,
            """SELECT a.relative_path FROM chunks c JOIN audio_files a ON a.id = c.audio_file_id
               WHERE c.recording_id = ? ORDER BY c.chunk_index""",
            (recording_id,),
        )
    ]


@pytest.mark.parametrize("heartbeat_detects_loss", [False, True])
def test_claim_replaced_during_second_pass_leaves_newer_generation_intact(
    harness: Harness, heartbeat_detects_loss: bool
) -> None:
    """A newer claim runs to completion while the stale worker is inside pass 2.

    heartbeat_detects_loss=False: the stale worker only notices at registration.
    heartbeat_detects_loss=True: its heartbeat renewal raises LeaseLostError mid-stream.
    """
    recording_id = harness.upload_ok(standard_wav(seed=60))
    calls: list[tuple[str, int]] = []
    snapshot: dict[str, bytes] = {}
    replaced = False

    def replace_claim(pass_index: int, block: int) -> None:
        nonlocal replaced
        if pass_index != 1 or block != 2 or replaced:
            return
        replaced = True
        harness.clock.advance(seconds=harness.settings.job_lease_seconds + 1)  # stale lease expires
        newer = _streaming_worker(harness, WaveBlockSource())
        newer._provider = CountingProvider(calls)  # noqa: SLF001
        assert newer.run_once() is True
        for relative_path in _chunk_paths(harness, recording_id):
            snapshot[relative_path] = (harness.settings.audio_dir / relative_path).read_bytes()

    if heartbeat_detects_loss:
        ticks = iter(range(0, 10**6, 400))  # every heartbeat renews (> lease/4)
        stale = _streaming_worker(
            harness, WaveBlockSource(on_block=replace_claim), monotonic=lambda: float(next(ticks))
        )
    else:
        stale = _streaming_worker(harness, WaveBlockSource(on_block=replace_claim), monotonic=lambda: 0.0)
    stale._provider = CountingProvider(calls)  # noqa: SLF001
    assert stale.run_once() is True
    assert replaced

    job = _db_rows(harness, "SELECT status, lease_generation FROM jobs WHERE recording_id = ?", (recording_id,))[0]
    assert job == {"status": "succeeded", "lease_generation": 2}
    paths = _chunk_paths(harness, recording_id)
    assert paths and all(p.startswith(f"chunks/{recording_id}/generation-2/") for p in paths)
    assert {p: (harness.settings.audio_dir / p).read_bytes() for p in paths} == snapshot  # untouched
    recording_dir = harness.settings.audio_dir / "chunks" / recording_id
    assert sorted(p.name for p in recording_dir.iterdir()) == ["generation-2"]  # stale gen-1 removed
    # Exactly one provider call per chunk, all from the newer worker; stale worker never called.
    assert sorted(calls) == sorted({(recording_id, i) for i in range(len(paths))})
    usage = _db_rows(harness, "SELECT chunk_id, outcome FROM usage_events WHERE recording_id = ?", (recording_id,))
    assert len(usage) == len(paths) and all(u["outcome"] == "success" for u in usage)


def test_audio_expiring_during_second_pass_is_not_registered(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=61))
    calls: list[tuple[str, int]] = []

    def expire(pass_index: int, block: int) -> None:
        if pass_index == 1 and block == 1:
            from agentch.db import connect

            conn = connect(harness.settings.db_path)
            try:
                with conn:
                    conn.execute("UPDATE recordings SET audio_expires_at_ms = 0 WHERE id = ?", (recording_id,))
            finally:
                conn.close()

    worker = _streaming_worker(harness, WaveBlockSource(on_block=expire))
    worker._provider = CountingProvider(calls)  # noqa: SLF001
    assert worker.run_once() is True
    assert harness.job_for(recording_id)["status"] == "failed"
    assert _chunk_paths(harness, recording_id) == []
    assert _db_rows(harness, "SELECT 1 FROM audio_files WHERE recording_id = ? AND kind = 'chunk'", (recording_id,)) == []
    assert not (harness.settings.audio_dir / "chunks" / recording_id).exists()
    assert calls == []


def test_only_strictly_older_unreferenced_generations_are_cleaned(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=62))
    recording_dir = harness.settings.audio_dir / "chunks" / recording_id
    for name in ("generation-0", "generation-99", "not-a-generation"):
        (recording_dir / name).mkdir(parents=True)
        (recording_dir / name / "0000.wav").write_bytes(b"leftover")
    (recording_dir / "0000.wav").write_bytes(b"legacy flat file")

    assert harness.drain(_streaming_worker(harness, WaveBlockSource())) == 1
    assert harness.job_for(recording_id)["status"] == "succeeded"
    names = sorted(p.name for p in recording_dir.iterdir())
    assert names == ["0000.wav", "generation-1", "generation-99", "not-a-generation"]
    assert (recording_dir / "generation-99" / "0000.wav").read_bytes() == b"leftover"
    assert all(p.startswith(f"chunks/{recording_id}/generation-1/") for p in _chunk_paths(harness, recording_id))


def test_generation_dir_symlink_is_refused(harness: Harness, tmp_path: Path) -> None:
    store = AudioStore(harness.settings.audio_dir)
    store.ensure_layout()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.wav").write_bytes(b"x")
    (harness.settings.audio_dir / "chunks" / "rec").mkdir()
    os.symlink(outside, harness.settings.audio_dir / "chunks" / "rec" / "generation-3")
    from agentch.storage import StoragePathError

    with pytest.raises(StoragePathError):
        store.delete_generation_dir("rec", 3)
    with pytest.raises(FileExistsError):
        store.create_generation_dir("rec", 3)
    assert (outside / "keep.wav").read_bytes() == b"x"
    assert store.generation_numbers("rec") == []


@pytest.mark.skipif(FFMPEG is None or os.name != "posix", reason="needs ffmpeg on POSIX")
def test_real_ffmpeg_stream_matches_in_memory_chunks(harness: Harness) -> None:
    decoder = FfmpegDecoder(FFMPEG, 60, max_duration_seconds=60)
    source = FfmpegBlockSource(
        decoder, max_samples=max_samples_for_duration(60), idle_timeout_seconds=10, absolute_timeout_seconds=60
    )
    streamed_id = harness.upload_ok(standard_wav(seed=58))
    worker = Worker(
        settings=harness.settings, store=AudioStore(harness.settings.audio_dir), decoder=NoDecode(),
        provider=FakeTranscriptionProvider(),
        clock=harness.clock, block_source=source,
    )
    harness.workers.append(worker)
    assert harness.drain(worker) == 1
    memory_id = harness.upload_ok(standard_wav(seed=59))
    assert harness.drain(harness.make_worker(decoder=decoder)) == 1
    streamed, memory = _chunks(harness, streamed_id), _chunks(harness, memory_id)
    assert [(s, e) for s, e, _ in streamed] == [(s, e) for s, e, _ in memory]
    assert [len(d) for *_, d in streamed] == [len(d) for *_, d in memory]
