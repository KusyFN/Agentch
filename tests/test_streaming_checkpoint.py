"""Durable pass-1 checkpoint of the streaming chunker (agentch.analysis_checkpoint, Issue #18).

Exactly one boundary is resumable: a completed, verified pass 1 (VAD analysis). Pass 2 always
restarts from sample 0 into a fresh generation directory. All audio is synthetic; failures and
restarts are injected deterministically through the WAV-backed block source.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from conftest import STANDARD_PARTS, Harness, drop_schema_12_objects, synth_samples, wav_bytes
from test_streaming_worker import ArrayStream, CountingProvider, WaveBlockSource, _chunks, _streaming_worker

from agentch.analysis_checkpoint import (
    CheckpointRejected,
    analysis_fingerprint,
    current_source_identity,
    validate_checkpoint,
)
from agentch.audio import (
    TARGET_SAMPLE_RATE,
    FfmpegDecoder,
    PcmAudio,
    detect_speech_regions,
    max_samples_for_duration,
    plan_chunks,
    write_wav_slice,
)
from agentch.config import VadSettings
from agentch.db import connect, init_db
from agentch.retention import purge_expired_audio
from agentch.storage import AudioStore
from agentch.streaming_chunks import FfmpegBlockSource, analyze_pcm_stream
from agentch.timeutil import to_ms

TABLE = "streaming_analysis_checkpoints"
CHECKPOINT_TRIGGERS = sorted(
    f"{TABLE}_{suffix}"
    for suffix in ("guard", "on_purge", "on_original_delete", "on_chunks", "on_transcript_erasure",
                   "on_segment_erasure")
)
CHUNK_1_BLOCK = 12  # with 7 919-sample blocks, block 12 lies inside the second speech chunk


class SimulatedCrash(BaseException):
    """Escapes run_once like a killed process: no retry or failure bookkeeping runs."""


class FingerprintedSource(WaveBlockSource):
    """WAV-backed source that declares its decode semantics, so checkpoints are enabled."""

    def __init__(self, fingerprint: str = "wave-test-decoder/1", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._fingerprint = fingerprint

    def checkpoint_fingerprint(self) -> str:
        return self._fingerprint


def _fail_at(pass_index: int, block: int, exc: BaseException) -> Callable[[int, int], None]:
    def hook(current_pass: int, current_block: int) -> None:
        if current_pass == pass_index and current_block == block:
            raise exc

    return hook


def _db(harness: Harness, sql: str, params: tuple = ()) -> list[dict]:
    conn = connect(harness.settings.db_path)
    try:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def _write(harness: Harness, sql: str, params: tuple = ()) -> None:
    conn = connect(harness.settings.db_path)
    try:
        with conn:
            conn.execute(sql, params)
    finally:
        conn.close()


def _checkpoint(harness: Harness, recording_id: str) -> dict | None:
    rows = _db(harness, f"SELECT * FROM {TABLE} WHERE recording_id = ?", (recording_id,))
    return rows[0] if rows else None


def _expected_chunks(
    harness: Harness, samples: np.ndarray, vad: VadSettings | None = None
) -> list[tuple[int, int, bytes]]:
    """Reference chunks from the in-memory detector and writer (an uninterrupted run's output)."""
    vad = vad or harness.settings.vad
    pcm = PcmAudio(samples, TARGET_SAMPLE_RATE)
    plans = plan_chunks(detect_speech_regions(pcm, vad).regions, vad.max_chunk_ms)
    reference = harness.settings.data_dir / "reference.wav"
    expected = []
    for plan in plans:
        write_wav_slice(reference, pcm, plan.start_ms, plan.end_ms)
        expected.append((plan.start_ms, plan.end_ms, reference.read_bytes()))
    return expected


def _leave_checkpoint(harness: Harness, seed: int) -> tuple[str, np.ndarray]:
    """Attempt 1 completes pass 1 and fails retryably inside pass 2: the job is queued with a checkpoint."""
    samples = synth_samples(STANDARD_PARTS, seed=seed)
    recording_id = harness.upload_ok(wav_bytes(samples))
    source = FingerprintedSource(on_block=_fail_at(1, CHUNK_1_BLOCK, RuntimeError("synthetic pass-2 failure")))
    assert _streaming_worker(harness, source).run_once() is True
    assert len(source.opened) == 2
    assert harness.job_for(recording_id)["status"] == "queued"
    assert _checkpoint(harness, recording_id) is not None
    assert not (harness.settings.audio_dir / "chunks" / recording_id).exists()  # partial WAVs discarded
    return recording_id, samples


def _retry_delay(harness: Harness) -> None:
    harness.clock.advance(seconds=harness.settings.retry_max_seconds + 1)


# --- reuse after pass-2 interruption ------------------------------------------------------


def test_retry_after_pass_two_failure_reuses_pass_one_and_publishes_identical_chunks(harness: Harness) -> None:
    calls: list[tuple[str, int]] = []
    samples = synth_samples(STANDARD_PARTS, seed=900)
    recording_id = harness.upload_ok(wav_bytes(samples))
    first = FingerprintedSource(on_block=_fail_at(1, CHUNK_1_BLOCK, RuntimeError("synthetic pass-2 failure")))
    worker = _streaming_worker(harness, first)
    worker._provider = CountingProvider(calls)  # noqa: SLF001
    assert worker.run_once() is True
    assert calls == []  # no provider call before chunks are published

    row = _checkpoint(harness, recording_id)
    assert row is not None and row["lease_generation"] == 1 and row["format_version"] == 1
    assert set(row) >= {"regions_json", "pcm_crc32", "total_samples"} and "samples" not in row
    # The stored result is exactly what pass 1 computes.
    conn = connect(harness.settings.db_path)
    try:
        stored = validate_checkpoint(
            conn.execute(f"SELECT * FROM {TABLE}").fetchone(),
            identity=current_source_identity(conn, recording_id), decoder_fingerprint="wave-test-decoder/1",
            analysis_fp=analysis_fingerprint(
                harness.settings.vad, sample_rate=TARGET_SAMPLE_RATE,
                max_samples=max_samples_for_duration(harness.settings.max_audio_duration_seconds),
            ),
            lease_generation=2, sample_rate=TARGET_SAMPLE_RATE,
            max_samples=max_samples_for_duration(harness.settings.max_audio_duration_seconds),
            max_regions=harness.settings.max_chunks_per_recording, vad=harness.settings.vad,
        )
    finally:
        conn.close()
    fresh = analyze_pcm_stream(
        ArrayStream(samples, 4_001), harness.settings.vad, max_samples=len(samples), sample_rate=TARGET_SAMPLE_RATE
    )
    assert stored == fresh

    _retry_delay(harness)
    second = FingerprintedSource()
    retry = _streaming_worker(harness, second)
    retry._provider = CountingProvider(calls)  # noqa: SLF001
    assert retry.run_once() is True
    assert len(second.opened) == 1  # pass 2 only
    assert harness.job_for(recording_id)["status"] == "succeeded"
    assert _chunks(harness, recording_id) == _expected_chunks(harness, samples)
    assert _checkpoint(harness, recording_id) is None  # cleared together with chunk registration
    assert sorted(calls) == [(recording_id, 0), (recording_id, 1)]  # exactly one call per chunk


def test_restart_after_crash_in_pass_two_reuses_pass_one_and_never_adopts_partial_wavs(harness: Harness) -> None:
    samples = synth_samples(STANDARD_PARTS, seed=901)
    recording_id = harness.upload_ok(wav_bytes(samples))
    crashed = FingerprintedSource(on_block=_fail_at(1, CHUNK_1_BLOCK, SimulatedCrash()))
    with pytest.raises(SimulatedCrash):
        _streaming_worker(harness, crashed).run_once()
    assert harness.job_for(recording_id)["status"] == "running"  # nothing recorded the crash
    assert _checkpoint(harness, recording_id)["lease_generation"] == 1
    # A hard kill would also leave generation-1's partial WAVs behind; plant them explicitly.
    leftover = harness.settings.audio_dir / "chunks" / recording_id / "generation-1"
    leftover.mkdir(parents=True, exist_ok=True)
    (leftover / "0000.wav").write_bytes(b"partial")
    (leftover / "0001.wav").write_bytes(b"partial")

    harness.clock.advance(seconds=harness.settings.job_lease_seconds + 1)
    restarted = FingerprintedSource()
    assert _streaming_worker(harness, restarted).run_once() is True
    assert len(restarted.opened) == 1
    job = _db(harness, "SELECT status, lease_generation FROM jobs WHERE recording_id = ?", (recording_id,))[0]
    assert job == {"status": "succeeded", "lease_generation": 2}
    assert _chunks(harness, recording_id) == _expected_chunks(harness, samples)
    paths = [r["relative_path"] for r in _db(
        harness, "SELECT relative_path FROM audio_files WHERE recording_id = ? AND kind = 'chunk'", (recording_id,))]
    assert paths and all(p.startswith(f"chunks/{recording_id}/generation-2/") for p in paths)
    assert not leftover.exists()  # the older unreferenced generation was removed, never adopted


def test_interrupted_pass_one_leaves_no_checkpoint_and_reruns_both_passes(harness: Harness) -> None:
    samples = synth_samples(STANDARD_PARTS, seed=902)
    recording_id = harness.upload_ok(wav_bytes(samples))
    with pytest.raises(SimulatedCrash):
        _streaming_worker(harness, FingerprintedSource(on_block=_fail_at(0, 15, SimulatedCrash()))).run_once()
    assert _checkpoint(harness, recording_id) is None  # no mid-pass-1 state is ever stored

    harness.clock.advance(seconds=harness.settings.job_lease_seconds + 1)
    source = FingerprintedSource()
    assert _streaming_worker(harness, source).run_once() is True
    assert len(source.opened) == 2
    assert _chunks(harness, recording_id) == _expected_chunks(harness, samples)


def test_source_without_fingerprint_never_writes_or_reads_checkpoints(harness: Harness) -> None:
    recording_id = harness.upload_ok(wav_bytes(synth_samples(STANDARD_PARTS, seed=903)))
    _streaming_worker(harness, WaveBlockSource(on_block=_fail_at(1, CHUNK_1_BLOCK, RuntimeError("x")))).run_once()
    assert harness.job_for(recording_id)["status"] == "queued"
    assert _checkpoint(harness, recording_id) is None


# --- validation: stale or malformed rows are discarded and pass 1 reruns -------------------


CORRUPTIONS: dict[str, tuple[str, ...]] = {
    "format_version": (f"UPDATE {TABLE} SET format_version = 2",),
    "future_generation": (f"UPDATE {TABLE} SET lease_generation = 99",),
    "regions_not_json": (f"UPDATE {TABLE} SET regions_json = '[[1,'",),
    "regions_unordered": (f"UPDATE {TABLE} SET regions_json = '[[5000,6000],[1000,2000]]'",),
    "regions_overlapping": (f"UPDATE {TABLE} SET regions_json = '[[1000,3000],[3000,4000]]'",),
    "regions_beyond_audio": (f"UPDATE {TABLE} SET regions_json = '[[0,999999]]'",),
    "regions_wrong_type": (f"UPDATE {TABLE} SET regions_json = '[[0.5,1000]]'",),
    # Never written (empty plans get no checkpoint); reusing it would skip pass-2 verification.
    "regions_empty": (f"UPDATE {TABLE} SET regions_json = '[]'",),
    "regions_not_a_list": (f"UPDATE {TABLE} SET regions_json = '{{}}'",),
    "total_samples_zero": (f"UPDATE {TABLE} SET total_samples = 0",),
    "total_samples_text": (f"UPDATE {TABLE} SET total_samples = 'abc'",),
    "crc_negative": (f"UPDATE {TABLE} SET pcm_crc32 = -1",),
    "threshold_out_of_range": (f"UPDATE {TABLE} SET threshold_dbfs = 5.0",),
    "analysis_fingerprint": (f"UPDATE {TABLE} SET analysis_fingerprint = 'stale'",),
    "sample_rate": (f"UPDATE {TABLE} SET sample_rate = 8000",),
    "original_size": (f"UPDATE {TABLE} SET original_byte_size = original_byte_size + 1",),
    "original_file_row": (f"UPDATE {TABLE} SET original_audio_file_id = original_audio_file_id + 1000",),
    # Identity rows agree, but the stored original's bytes do not hash to them.
    "original_content": (
        f"UPDATE {TABLE} SET original_sha256 = '{'ab' * 32}'",
        f"UPDATE recordings SET content_sha256 = '{'ab' * 32}'",
    ),
}


@pytest.mark.parametrize("case", sorted(CORRUPTIONS))
def test_malformed_or_stale_checkpoint_is_discarded_and_analysis_recomputed(harness: Harness, case: str) -> None:
    recording_id, samples = _leave_checkpoint(harness, seed=910)
    for statement in CORRUPTIONS[case]:
        _write(harness, statement)
    _retry_delay(harness)
    source = FingerprintedSource()
    assert _streaming_worker(harness, source).run_once() is True
    assert len(source.opened) == 2, case  # pass 1 ran again
    assert harness.job_for(recording_id)["status"] == "succeeded"
    assert _chunks(harness, recording_id) == _expected_chunks(harness, samples)
    assert _checkpoint(harness, recording_id) is None


@pytest.mark.parametrize(
    "raw",
    ["[]", "[" * 50_000 + "]" * 50_000, "\"x\"", "[[1,2],[3]]", "[[1,2]", "\udcff", "null", "[[true,2]]"],
    ids=["empty", "deep_nesting", "string", "short_pair", "truncated", "lone_surrogate", "null", "bool"],
)
def test_decode_regions_rejects_malformed_json_with_a_fixed_reason(raw: str) -> None:
    from agentch.analysis_checkpoint import _decode_regions

    # A huge region cap lets the deep-nesting input past the length check, so the parser itself sees it.
    with pytest.raises(CheckpointRejected) as caught:
        _decode_regions(raw, duration_ms=10_000, max_regions=10_000)
    assert caught.value.reason == "regions"


def test_decoder_change_discards_the_checkpoint(harness: Harness) -> None:
    recording_id, samples = _leave_checkpoint(harness, seed=911)
    _retry_delay(harness)
    source = FingerprintedSource(fingerprint="wave-test-decoder/2")
    assert _streaming_worker(harness, source).run_once() is True
    assert len(source.opened) == 2
    assert _chunks(harness, recording_id) == _expected_chunks(harness, samples)


def test_vad_setting_change_discards_the_checkpoint(harness: Harness) -> None:
    recording_id, samples = _leave_checkpoint(harness, seed=912)
    _retry_delay(harness)
    vad = replace(harness.settings.vad, padding_ms=300)
    settings = replace(harness.settings, vad=vad)
    source = FingerprintedSource()
    assert _streaming_worker(harness, source, settings=settings).run_once() is True
    assert len(source.opened) == 2
    # The new padding applied, not the stored regions.
    assert _chunks(harness, recording_id) == _expected_chunks(harness, samples, vad)
    assert _chunks(harness, recording_id) != _expected_chunks(harness, samples)


def test_lowered_chunk_budget_is_enforced_on_reuse_and_failure_clears_the_checkpoint(harness: Harness) -> None:
    recording_id, _ = _leave_checkpoint(harness, seed=913)
    _retry_delay(harness)
    settings = replace(harness.settings, max_chunks_per_recording=1)
    _streaming_worker(harness, FingerprintedSource(), settings=settings).run_once()
    job = harness.job_for(recording_id)
    assert job["status"] == "failed" and "limit is 1" in job["last_error"]
    assert _checkpoint(harness, recording_id) is None


def test_pass_two_mismatch_after_reuse_deletes_the_checkpoint_then_recomputes(harness: Harness) -> None:
    recording_id, samples = _leave_checkpoint(harness, seed=914)
    _retry_delay(harness)

    def flip_last_sample(pass_index: int, decoded: np.ndarray) -> np.ndarray:
        decoded = decoded.copy()
        decoded[-1] ^= 1
        return decoded

    drifted = FingerprintedSource(mutate=flip_last_sample)  # e.g. ffmpeg upgraded in place at the same path
    assert _streaming_worker(harness, drifted).run_once() is True
    assert len(drifted.opened) == 1
    job = harness.job_for(recording_id)
    assert job["status"] == "queued" and "DecodeMismatchError" in job["last_error"]
    assert _checkpoint(harness, recording_id) is None
    assert _chunks(harness, recording_id) == []

    _retry_delay(harness)
    source = FingerprintedSource()
    assert _streaming_worker(harness, source).run_once() is True
    assert len(source.opened) == 2
    assert _chunks(harness, recording_id) == _expected_chunks(harness, samples)


def test_checkpoint_from_the_same_generation_is_rejected(harness: Harness) -> None:
    recording_id, _ = _leave_checkpoint(harness, seed=915)
    max_samples = max_samples_for_duration(harness.settings.max_audio_duration_seconds)
    conn = connect(harness.settings.db_path)
    try:
        row = conn.execute(f"SELECT * FROM {TABLE}").fetchone()
        with pytest.raises(CheckpointRejected) as rejected:
            validate_checkpoint(
                row, identity=current_source_identity(conn, recording_id), decoder_fingerprint="wave-test-decoder/1",
                analysis_fp=analysis_fingerprint(harness.settings.vad, sample_rate=TARGET_SAMPLE_RATE,
                                                 max_samples=max_samples),
                lease_generation=row["lease_generation"], sample_rate=TARGET_SAMPLE_RATE, max_samples=max_samples,
                max_regions=harness.settings.max_chunks_per_recording, vad=harness.settings.vad,
            )
    finally:
        conn.close()
    assert rejected.value.reason == "lease_generation"


# --- lease fencing ----------------------------------------------------------------------


def test_replaced_worker_never_writes_a_checkpoint(harness: Harness) -> None:
    recording_id = harness.upload_ok(wav_bytes(synth_samples(STANDARD_PARTS, seed=920)))

    def steal(pass_index: int, block: int) -> None:
        if pass_index == 0 and block == 3:
            _write(harness, "UPDATE jobs SET lease_generation = lease_generation + 100 WHERE recording_id = ?",
                   (recording_id,))

    source = FingerprintedSource(on_block=steal)
    assert _streaming_worker(harness, source, monotonic=lambda: 0.0).run_once() is True
    assert len(source.opened) == 1  # stopped at the fenced renewal after pass 1
    assert _checkpoint(harness, recording_id) is None
    assert harness.job_for(recording_id)["status"] == "running"


# --- retention, erasure and failure cleanup ----------------------------------------------


EVENTS: dict[str, tuple[str, ...]] = {
    "expiry_shortened": ("UPDATE recordings SET audio_expires_at_ms = audio_expires_at_ms - 1 WHERE id = :r",),
    "original_deleted": ("UPDATE audio_files SET deleted_at_ms = 1 WHERE recording_id = :r AND kind = 'original'",),
    "segment_erasure": (
        """INSERT INTO segment_erasures (segment_id, recording_id, erasure_id, origin, erased_at_ms)
           VALUES (424242, :r, 'ser_synthetic', 'manifest_reservation', 1)""",
    ),
    "transcript_erasure": (
        """INSERT INTO transcript_erasures (recording_id, erasure_id, erased_at_ms, segments_erased, revisions_erased,
               tasks_erased, due_revalidations_erased, speakers_erased) VALUES (:r, 'era_synthetic', 1, 0, 0, 0, 0, 0)""",
    ),
    "audio_purged": ("UPDATE recordings SET audio_purged_at_ms = 1 WHERE id = :r",),
}


@pytest.mark.parametrize("event", sorted(EVENTS))
def test_checkpoint_is_removed_atomically_with_source_or_transcript_events(harness: Harness, event: str) -> None:
    recording_id, _ = _leave_checkpoint(harness, seed=930)
    saved = _checkpoint(harness, recording_id)
    conn = connect(harness.settings.db_path)
    try:
        with conn:
            for statement in EVENTS[event]:
                conn.execute(statement, {"r": recording_id})
        assert conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0] == 0
        if event != "expiry_shortened" and event != "original_deleted":
            columns = ", ".join(saved)
            with pytest.raises(sqlite3.IntegrityError):
                with conn:
                    conn.execute(f"INSERT INTO {TABLE} ({columns}) VALUES ({', '.join('?' * len(saved))})",
                                 tuple(saved.values()))
    finally:
        conn.close()


def test_retention_purge_removes_the_checkpoint_and_fails_the_job(harness: Harness) -> None:
    recording_id, _ = _leave_checkpoint(harness, seed=931)
    harness.clock.advance(days=harness.settings.audio_retention_days + 1)
    conn = connect(harness.settings.db_path)
    try:
        purge_expired_audio(conn, AudioStore(harness.settings.audio_dir), to_ms(harness.clock()))
    finally:
        conn.close()
    assert _checkpoint(harness, recording_id) is None
    assert harness.job_for(recording_id)["status"] == "failed"


def test_expired_audio_is_refused_before_a_checkpoint_is_reused(harness: Harness) -> None:
    recording_id, _ = _leave_checkpoint(harness, seed=932)
    harness.clock.advance(days=harness.settings.audio_retention_days + 1)
    source = FingerprintedSource()
    assert _streaming_worker(harness, source).run_once() is True
    assert source.opened == []
    assert harness.job_for(recording_id)["status"] == "failed"
    assert _checkpoint(harness, recording_id) is None  # cleared by the fenced failure


def test_admin_requeue_after_failure_reruns_both_passes(harness: Harness) -> None:
    recording_id, samples = _leave_checkpoint(harness, seed=933)
    job_id = harness.job_for(recording_id)["job_id"]
    _write(harness, "UPDATE jobs SET attempts = max_attempts WHERE id = ?", (job_id,))
    harness.clock.advance(seconds=harness.settings.retry_max_seconds + 1)
    _streaming_worker(harness, FingerprintedSource()).run_once()  # claim refuses: attempt limit reached
    assert harness.job_for(recording_id)["status"] == "failed"
    assert _checkpoint(harness, recording_id) is None
    assert harness.client.post(f"/v1/admin/jobs/{job_id}/retry", headers=harness.auth("admin")).status_code == 200
    source = FingerprintedSource()
    assert _streaming_worker(harness, source).run_once() is True
    assert len(source.opened) == 2
    assert _chunks(harness, recording_id) == _expected_chunks(harness, samples)


# --- fingerprints -------------------------------------------------------------------------


def test_ffmpeg_fingerprint_covers_decode_semantics_but_not_timeouts() -> None:
    def fingerprint(path: str = "ffmpeg", max_samples: int = 1000, idle: float = 10.0, total: float = 60.0) -> str:
        decoder = FfmpegDecoder(path, total, max_duration_seconds=60)
        return FfmpegBlockSource(
            decoder, max_samples=max_samples, idle_timeout_seconds=idle, absolute_timeout_seconds=total
        ).checkpoint_fingerprint()

    assert fingerprint() == fingerprint()
    assert fingerprint(idle=20.0, total=90.0) == fingerprint()
    assert fingerprint(path="/opt/ffmpeg") != fingerprint()
    assert fingerprint(max_samples=1001) != fingerprint()


def test_analysis_fingerprint_covers_every_vad_field_and_the_sample_cap() -> None:
    base = analysis_fingerprint(VadSettings(), sample_rate=TARGET_SAMPLE_RATE, max_samples=1000)
    assert base == analysis_fingerprint(VadSettings(), sample_rate=TARGET_SAMPLE_RATE, max_samples=1000)
    assert analysis_fingerprint(VadSettings(), sample_rate=TARGET_SAMPLE_RATE, max_samples=1001) != base
    for name, value in (("frame_ms", 20), ("noise_percentile", 11.0), ("margin_db", 7.0), ("min_speech_ms", 100),
                        ("min_silence_ms", 1000), ("padding_ms", 300), ("threshold_floor_dbfs", -61.0),
                        ("threshold_ceiling_dbfs", -37.0), ("max_chunk_ms", 60_000)):
        changed = replace(VadSettings(), **{name: value})
        assert analysis_fingerprint(changed, sample_rate=TARGET_SAMPLE_RATE, max_samples=1000) != base, name


# --- migration ----------------------------------------------------------------------------


def test_version_10_archive_upgrades_to_11_with_an_empty_checkpoint_table(harness: Harness) -> None:
    from agentch.db import _migrate_existing

    done = harness.upload_ok(wav_bytes(synth_samples(STANDARD_PARTS, seed=940)))
    assert harness.drain(_streaming_worker(harness, FingerprintedSource())) == 1
    pending, _ = _leave_checkpoint(harness, seed=941)
    db = harness.settings.db_path
    raw = sqlite3.connect(db)
    try:
        drop_schema_12_objects(raw)
        for name in CHECKPOINT_TRIGGERS:
            raw.execute(f"DROP TRIGGER {name}")
        raw.execute(f"DROP TABLE {TABLE}")
        raw.execute("UPDATE schema_meta SET version = 10")
        raw.commit()
    finally:
        raw.close()
    audited = ("recordings", "audio_files", "chunks", "jobs", "segments", "usage_events")
    dump = {t: _db(harness, f"SELECT * FROM {t} ORDER BY rowid") for t in audited}

    conn = connect(db)
    try:
        _migrate_existing(conn)  # the table and triggers exist before SCHEMA runs
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == 14
        names = sorted(r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'streaming_analysis_checkpoints%'"))
        assert names == CHECKPOINT_TRIGGERS
        assert conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0] == 0
    finally:
        conn.close()
    init_db(db)
    init_db(db)  # idempotent reopen
    assert {t: _db(harness, f"SELECT * FROM {t} ORDER BY rowid") for t in audited} == dump
    assert harness.get(f"/v1/recordings/{done}").json()["status"] == "transcribed"

    # The pending job has no checkpoint after the upgrade: it simply runs both passes.
    _retry_delay(harness)
    source = FingerprintedSource()
    assert _streaming_worker(harness, source).run_once() is True
    assert len(source.opened) == 2
    assert harness.job_for(pending)["status"] == "succeeded"
