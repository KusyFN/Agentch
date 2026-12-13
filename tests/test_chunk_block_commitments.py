"""Opt-in writer-side WAV block commitments for newly streamed chunks (Issue #66, the slice after #73).

All audio is synthetic. Nothing here touches the network, real recordings or credentials.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import STANDARD_PARTS, Harness, WaveDecoder, drop_schema_19_objects, synth_samples, wav_bytes
from test_streaming_worker import WaveBlockSource, _streaming_worker

from agentch import wav_block_commitments as wbc
from agentch.chunk_block_commitments import (
    ChunkCommitmentContext,
    StoredChunkCommitments,
    load_chunk_commitments,
)
from agentch.config import ConfigError, Settings
from agentch.db import SCHEMA_VERSION, connect, init_db
from agentch.providers import FakeTranscriptionProvider, TranscriptionError
from agentch.retention import purge_expired_audio
from agentch.storage import AudioStore
from agentch.timeutil import to_ms
from agentch.worker import Worker

REPO = Path(__file__).resolve().parents[1]
TABLE = "chunk_block_commitments"
RID = "rec_" + "0" * 32
FLAG = "AGENTCH_WAV_BLOCK_COMMITMENTS_ENABLED"


# --- helpers ---------------------------------------------------------------------------------------------------


def _enabled(harness: Harness) -> Settings:
    return replace(harness.settings, wav_block_commitments_enabled=True)


@contextmanager
def _db(harness: Harness) -> Iterator[sqlite3.Connection]:
    conn = connect(harness.settings.db_path)
    try:
        yield conn
    finally:
        conn.close()


def _rows(harness: Harness, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    with _db(harness) as conn:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


def _chunks(harness: Harness, recording_id: str) -> list[dict[str, Any]]:
    return _rows(harness, """SELECT c.id, c.chunk_index, c.start_ms, c.end_ms, c.audio_file_id, a.relative_path
                             FROM chunks c JOIN audio_files a ON a.id = c.audio_file_id
                             WHERE c.recording_id = ? ORDER BY c.chunk_index""", (recording_id,))


def _stored(harness: Harness, recording_id: str) -> list[dict[str, Any]]:
    return _rows(harness, f"SELECT * FROM {TABLE} WHERE recording_id = ? ORDER BY chunk_index", (recording_id,))


def _process(harness: Harness, *, seed: int, settings: Settings | None = None) -> tuple[str, np.ndarray]:
    samples = synth_samples(STANDARD_PARTS, seed=seed)
    recording_id = harness.upload_ok(wav_bytes(samples))
    worker = _streaming_worker(harness, WaveBlockSource(), settings=settings or _enabled(harness))
    assert harness.drain(worker) == 1
    assert harness.job_for(recording_id)["status"] == "succeeded"
    return recording_id, samples


def _open(harness: Harness, relative_path: str) -> int:
    return os.open(AudioStore(harness.settings.audio_dir).resolve(relative_path), os.O_RDONLY)


def _verify_whole_chunk(harness: Harness, stored: StoredChunkCommitments) -> np.ndarray:
    length_ms = stored.context.end_ms - stored.context.start_ms
    assert length_ms <= 15_000  # the synthetic chunks are short enough to read as one span
    fd = _open(harness, stored.context.relative_path)
    try:
        span = wbc.read_committed_span(fd, stored.commitments, expected_samples=stored.expected_samples,
                                       context=stored.context_bytes, start_ms=0, end_ms=length_ms)
    finally:
        os.close(fd)
    return span.samples


def _context(**overrides: Any) -> ChunkCommitmentContext:
    values: dict[str, Any] = {"recording_id": RID, "lease_generation": 3, "chunk_index": 1, "start_ms": 1500,
                              "end_ms": 4200}
    values.update(overrides)
    if "relative_path" not in values:
        values["relative_path"] = AudioStore.generation_chunk_relpath(
            values["recording_id"], values["lease_generation"], values["chunk_index"]
        )
    return ChunkCommitmentContext(**values)


# --- writer-side builder and context encoding (pure) -----------------------------------------------------------


@pytest.mark.parametrize("block", [wbc.MIN_BLOCK_SAMPLES, wbc.DEFAULT_BLOCK_SAMPLES, wbc.MAX_BLOCK_SAMPLES])
@pytest.mark.parametrize("piece_bytes", [1, 3, 15_839, 10**7])
def test_builder_equals_committing_the_written_file(tmp_path: Path, block: int, piece_bytes: int) -> None:
    # 5 s + 123 samples: several whole blocks and a shorter last one for every block size.
    samples = np.random.default_rng(7).integers(-32768, 32767, 16_000 * 5 + 123, dtype=np.int16)
    path = tmp_path / "chunk.wav"
    path.write_bytes(wav_bytes(samples))
    pcm = samples.astype("<i2").tobytes()
    builder = wbc.BlockCommitmentBuilder(expected_samples=len(samples), context=b"ctx", block_samples=block)
    for offset in range(0, len(pcm), piece_bytes):
        builder.update(pcm[offset:offset + piece_bytes])
    fd = os.open(path, os.O_RDONLY)
    try:
        assert builder.finish() == wbc.commit_wav_blocks(fd, expected_samples=len(samples), context=b"ctx",
                                                         block_samples=block)
    finally:
        os.close(fd)


@pytest.mark.parametrize("feed", ["extra_byte", "short", "not_bytes", "after_finish"])
def test_builder_never_raises_while_writing_and_refuses_at_finish(feed: str) -> None:
    pcm = np.arange(20_000, dtype="<i2").tobytes()
    builder = wbc.BlockCommitmentBuilder(expected_samples=20_000, context=b"ctx")
    if feed == "extra_byte":
        builder.update(pcm)
        builder.update(b"\x00")
    elif feed == "short":
        builder.update(pcm[:-2])
    elif feed == "not_bytes":
        builder.update(bytearray(pcm))  # type: ignore[arg-type]
    else:
        builder.update(pcm)
        builder.finish()
        builder.update(b"\x00\x00")  # still no exception while "writing"
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        builder.finish()
    assert excinfo.value.code == "layout_mismatch"
    assert "ctx" not in repr(builder)


def test_context_encoding_is_unambiguous_bounded_and_streaming_only() -> None:
    base = _context()
    variants = [base, _context(lease_generation=4), _context(chunk_index=2), _context(start_ms=1501),
                _context(end_ms=4201), _context(recording_id="rec_" + "1" * 32)]
    encodings = {variant.encode() for variant in variants}
    assert len(encodings) == len(variants)
    assert base.expected_samples == (4200 - 1500) * 16
    eighteen_hours_ms = wbc.MAX_COMMITTED_SAMPLES // 16
    widest = _context(lease_generation=2**63 - 1, chunk_index=2**32 - 1, start_ms=2**62,
                      end_ms=2**62 + eighteen_hours_ms)
    assert len(widest.encode()) <= wbc.MAX_CONTEXT_BYTES
    own_path = AudioStore.generation_chunk_relpath(RID, 3, 1)
    for bad in (
        {"relative_path": AudioStore.chunk_relpath(RID, 1)},  # the in-memory layout is never attested
        {"relative_path": AudioStore.generation_chunk_relpath(RID, 2, 1)},  # another generation
        {"relative_path": AudioStore.generation_chunk_relpath(RID, 3, 0)},  # another chunk
        {"recording_id": "rec_X", "relative_path": "chunks/rec_X/generation-3/0001.wav"},
        {"lease_generation": True, "relative_path": own_path}, {"chunk_index": -1, "relative_path": own_path},
        {"end_ms": 1500}, {"end_ms": 1500 + eighteen_hours_ms + 1},
    ):
        with pytest.raises(wbc.BlockCommitmentError):
            _context(**bad)


def test_stored_length_bounds_equal_the_helper_limits() -> None:
    from agentch.db import CHUNK_BLOCK_COMMITMENT_SCHEMA

    assert f"<= {wbc.MAX_ENCODED_BYTES})" in CHUNK_BLOCK_COMMITMENT_SCHEMA
    assert f"BETWEEN 1 AND {wbc.MAX_COMMITTED_SAMPLES})" in CHUNK_BLOCK_COMMITMENT_SCHEMA
    assert f"BETWEEN {wbc.MIN_BLOCK_SAMPLES} AND {wbc.MAX_BLOCK_SAMPLES})" in CHUNK_BLOCK_COMMITMENT_SCHEMA


# --- worker capture ---------------------------------------------------------------------------------------------


def test_enabled_capture_stores_commitments_that_verify_after_a_restart(harness: Harness) -> None:
    recording_id, samples = _process(harness, seed=1101)
    chunks = _chunks(harness, recording_id)
    assert len(chunks) == 2
    stored = _stored(harness, recording_id)
    assert [(r["chunk_id"], r["audio_file_id"], r["relative_path"]) for r in stored] == [
        (c["id"], c["audio_file_id"], c["relative_path"]) for c in chunks]
    assert all(r["lease_generation"] == 1 and r["block_samples"] == wbc.DEFAULT_BLOCK_SAMPLES for r in stored)

    for worker in harness.workers:  # "restart": fresh schema check and fresh connections
        worker.close()
    harness.workers.clear()
    init_db(harness.settings.db_path)
    with _db(harness) as conn:
        loaded = [load_chunk_commitments(conn, chunk["id"], now_ms=to_ms(harness.clock())) for chunk in chunks]
    for chunk, item in zip(chunks, loaded, strict=True):
        assert item is not None
        assert np.array_equal(_verify_whole_chunk(harness, item), samples[chunk["start_ms"] * 16:chunk["end_ms"] * 16])
    assert harness.get(f"/v1/recordings/{recording_id}").json()["status"] == "transcribed"


def _settings_from_env(harness: Harness, flag: str | None) -> Settings:
    """The harness settings, loaded through the real environment loader, with the flag unset (None) or set."""
    env = {
        "AGENTCH_DATA_DIR": str(harness.settings.data_dir),
        "AGENTCH_TRANSCRIPTION_PROVIDER": "fake",
        "AGENTCH_TIMEZONE": harness.settings.timezone,
        "AGENTCH_RETRY_BASE_SECONDS": str(harness.settings.retry_base_seconds),
        "AGENTCH_RETRY_MAX_SECONDS": str(harness.settings.retry_max_seconds),
        "AGENTCH_MAX_JOB_ATTEMPTS": str(harness.settings.max_job_attempts),
    }
    if flag is not None:
        env[FLAG] = flag
    return Settings.from_env(env, resolve_data_dir=False)


def test_environment_flag_is_off_by_default_and_parsed_strictly(harness: Harness) -> None:
    assert harness.settings.wav_block_commitments_enabled is False
    # Unset or blank keeps the default, and the loader changes nothing else.
    for unset in (None, "", "   "):
        assert _settings_from_env(harness, unset) == harness.settings
    for raw in ("true", "TRUE", "1", "yes", " on "):
        assert _settings_from_env(harness, raw) == _enabled(harness)
    for raw in ("false", "0", "no", "off"):
        assert _settings_from_env(harness, raw).wav_block_commitments_enabled is False
    # Anything else stops the process at start instead of guessing.
    for raw in ("maybe", "2", "enabled", "t", "true!", "-1"):
        with pytest.raises(ConfigError, match=FLAG):
            _settings_from_env(harness, raw)
    for value in ("yes", 1, None):
        with pytest.raises(ConfigError, match=FLAG):
            replace(harness.settings, wav_block_commitments_enabled=value)


def test_worker_stores_commitments_only_when_the_environment_opts_in_with_no_extra_transcription_calls(
    harness: Harness,
) -> None:
    def run(seed: int, flag: str | None) -> tuple[str, list[tuple[int, int]]]:
        recording_id = harness.upload_ok(wav_bytes(synth_samples(STANDARD_PARTS, seed=seed)))
        worker = _streaming_worker(harness, WaveBlockSource(), settings=_settings_from_env(harness, flag))
        assert harness.drain(worker) == 1
        assert harness.job_for(recording_id)["status"] == "succeeded"
        calls = worker._provider.calls  # noqa: SLF001
        return recording_id, [(call.chunk_index, call.duration_ms) for call in calls]

    default_id, default_calls = run(1102, None)
    off_id, off_calls = run(1118, "false")
    on_id, on_calls = run(1119, "true")

    assert _stored(harness, default_id) == [] and _stored(harness, off_id) == []
    on_chunks = _chunks(harness, on_id)
    assert [r["chunk_id"] for r in _stored(harness, on_id)] == [c["id"] for c in on_chunks]
    with _db(harness) as conn:
        assert all(load_chunk_commitments(conn, c["id"], now_ms=to_ms(harness.clock())) is not None for c in on_chunks)
    # One provider call per chunk in every mode: the capture never adds or repeats a transcription.
    assert len(on_chunks) == len(on_calls) == 2
    assert default_calls == off_calls == on_calls
    for recording_id in (default_id, off_id, on_id):  # the usage ledger the canary counts agrees
        usage = _rows(harness, "SELECT outcome FROM usage_events WHERE recording_id = ?", (recording_id,))
        assert [row["outcome"] for row in usage] == ["success", "success"]


def test_worker_start_logs_the_opt_in_only_when_enabled(
    harness: Harness, caplog: pytest.LogCaptureFixture,
) -> None:
    from agentch.runtime import build_worker

    caplog.set_level(logging.INFO, logger="agentch.runtime")
    for flag, expected in ((None, False), ("true", True)):
        caplog.clear()
        worker = build_worker(_settings_from_env(harness, flag), {})
        worker.close()
        assert ("opt-in WAV block commitments enabled" in caplog.text) is expected


def test_capture_does_not_change_the_chunk_files(harness: Harness) -> None:
    from agentch.audio import TARGET_SAMPLE_RATE, PcmAudio, write_wav_slice

    recording_id, samples = _process(harness, seed=1103)
    reference = harness.settings.data_dir / "reference.wav"
    for chunk in _chunks(harness, recording_id):
        write_wav_slice(reference, PcmAudio(samples, TARGET_SAMPLE_RATE), chunk["start_ms"], chunk["end_ms"])
        stored = (harness.settings.audio_dir / chunk["relative_path"]).read_bytes()
        assert stored == reference.read_bytes()


def test_in_memory_worker_path_is_never_attested(harness: Harness) -> None:
    recording_id = harness.upload_ok(wav_bytes(synth_samples(STANDARD_PARTS, seed=1104)))
    worker = Worker(settings=_enabled(harness), store=AudioStore(harness.settings.audio_dir), decoder=WaveDecoder(),
                    provider=FakeTranscriptionProvider(), clock=harness.clock, random_fraction=lambda: 1.0)
    harness.workers.append(worker)
    assert harness.drain(worker) == 1
    assert len(_chunks(harness, recording_id)) == 2
    assert _stored(harness, recording_id) == []


def test_chunks_registered_before_enabling_are_never_backfilled(harness: Harness) -> None:
    recording_id = harness.upload_ok(wav_bytes(synth_samples(STANDARD_PARTS, seed=1105)))

    def fail(context: Any) -> Any:
        raise TranscriptionError("synthetic outage", retryable=True)

    first = _streaming_worker(harness, WaveBlockSource())  # capture off
    first._provider = FakeTranscriptionProvider(script=fail)  # noqa: SLF001
    assert first.run_once() is True
    assert harness.job_for(recording_id)["status"] == "queued"
    before = _chunks(harness, recording_id)
    assert len(before) == 2

    harness.clock.advance(seconds=120)
    assert harness.drain(_streaming_worker(harness, WaveBlockSource(), settings=_enabled(harness))) == 1
    assert harness.job_for(recording_id)["status"] == "succeeded"
    assert _chunks(harness, recording_id) == before
    assert _stored(harness, recording_id) == []
    with _db(harness) as conn:
        assert all(load_chunk_commitments(conn, chunk["id"], now_ms=to_ms(harness.clock())) is None for chunk in before)


def test_same_sized_substitute_and_another_chunks_commitments_fail_closed(harness: Harness) -> None:
    recording_id, _ = _process(harness, seed=1106)
    with _db(harness) as conn:
        first, second = (load_chunk_commitments(conn, chunk["id"], now_ms=to_ms(harness.clock())) for chunk in _chunks(harness, recording_id))
    assert first is not None and second is not None

    # Another chunk's commitments under this chunk's context: refused before or at the content check.
    fd = _open(harness, first.context.relative_path)
    try:
        with pytest.raises(wbc.BlockCommitmentError) as excinfo:
            wbc.read_committed_span(fd, second.commitments, expected_samples=first.expected_samples,
                                    context=first.context_bytes, start_ms=0, end_ms=500)
        assert excinfo.value.code in ("layout_mismatch", "content_mismatch")
    finally:
        os.close(fd)

    # A canonical WAV of the same length with other samples, installed after registration.
    path = harness.settings.audio_dir / first.context.relative_path
    substitute = synth_samples(STANDARD_PARTS, seed=9999)[: first.expected_samples]
    path.write_bytes(wav_bytes(substitute))
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _verify_whole_chunk(harness, first)
    assert excinfo.value.code == "content_mismatch"


def test_stale_claim_stores_nothing(harness: Harness) -> None:
    recording_id = harness.upload_ok(wav_bytes(synth_samples(STANDARD_PARTS, seed=1107)))

    def steal(pass_index: int, block: int) -> None:
        if pass_index == 1 and block == 2:  # inside pass 2, while the builders are hashing
            with _db(harness) as conn, conn:
                conn.execute("UPDATE jobs SET lease_generation = lease_generation + 100 WHERE recording_id = ?",
                             (recording_id,))

    stale = _streaming_worker(harness, WaveBlockSource(on_block=steal), settings=_enabled(harness),
                              monotonic=lambda: 0.0)  # the heartbeat never fires: only registration notices
    assert stale.run_once() is True
    assert _chunks(harness, recording_id) == []
    assert _stored(harness, recording_id) == []
    assert not (harness.settings.audio_dir / "chunks" / recording_id / "generation-1").exists()
    assert harness.job_for(recording_id)["status"] == "running"  # untouched by the stale worker


def test_guard_refuses_rows_that_do_not_name_the_running_claims_live_chunk(harness: Harness) -> None:
    recording_id, _ = _process(harness, seed=1108)
    good = _stored(harness, recording_id)
    first, second = good
    with _db(harness) as conn, conn:
        conn.execute(f"DELETE FROM {TABLE} WHERE recording_id = ?", (recording_id,))
        # Rewind to the registration moment: the claim is running and the chunks are pending.
        conn.execute("UPDATE jobs SET status = 'running' WHERE recording_id = ?", (recording_id,))
        conn.execute("UPDATE chunks SET status = 'pending' WHERE recording_id = ?", (recording_id,))

    def insert(row: dict[str, Any]) -> None:
        columns = ", ".join(row)
        with _db(harness) as conn, conn:
            conn.execute(f"INSERT INTO {TABLE} ({columns}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))

    other_chunk = {**first, **{k: second[k] for k in ("chunk_index", "start_ms", "end_ms", "relative_path",
                                                       "total_samples", "commitments")}}
    next_generation = {**first, "lease_generation": 2,
                       "relative_path": AudioStore.generation_chunk_relpath(recording_id, 2, first["chunk_index"])}
    legacy = {**first, "relative_path": AudioStore.chunk_relpath(recording_id, first["chunk_index"])}
    for refused in (other_chunk, {**first, "audio_file_id": second["audio_file_id"]}, next_generation, legacy):
        with pytest.raises(sqlite3.IntegrityError):
            insert(refused)
    insert(first)
    with _db(harness) as conn, conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(f"UPDATE {TABLE} SET created_at_ms = created_at_ms + 1 WHERE chunk_id = ?", (first["chunk_id"],))
    with _db(harness) as conn, conn:
        conn.execute("UPDATE jobs SET status = 'succeeded' WHERE recording_id = ?", (recording_id,))
    with pytest.raises(sqlite3.IntegrityError):
        insert(second)  # the claim is no longer running
    with _db(harness) as conn, conn:
        conn.execute("UPDATE jobs SET status = 'running' WHERE recording_id = ?", (recording_id,))
        conn.execute("UPDATE audio_files SET deleted_at_ms = 1 WHERE id = ?", (second["audio_file_id"],))
    with pytest.raises(sqlite3.IntegrityError):
        insert(second)  # its file is deleted


class _RefuseNth:
    """Wraps insert_chunk_commitments: the n-th call (1-based) raises ``error`` after earlier calls inserted."""

    def __init__(self, n: int, error: Exception) -> None:
        from agentch import worker as worker_module

        self._real = worker_module.insert_chunk_commitments
        self._n = n
        self._error = error
        self.calls = 0

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        self.calls += 1
        if self.calls == self._n:
            raise self._error
        self._real(*args, **kwargs)


def test_refused_commitment_insert_rolls_back_every_commitment_but_keeps_transcription(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    refuse = _RefuseNth(2, sqlite3.IntegrityError("synthetic refusal"))
    monkeypatch.setattr("agentch.worker.insert_chunk_commitments", refuse)
    caplog.set_level(logging.WARNING, logger="agentch.worker")
    recording_id, _ = _process(harness, seed=1109)
    assert refuse.calls == 2  # the first chunk's row was inserted, then rolled back
    assert len(_chunks(harness, recording_id)) == 2
    assert _stored(harness, recording_id) == []
    assert "not recorded (refused_by_database)" in caplog.text


def test_unexpected_database_error_rolls_back_the_whole_registration(
    harness: Harness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    refuse = _RefuseNth(2, sqlite3.OperationalError("synthetic disk error"))
    monkeypatch.setattr("agentch.worker.insert_chunk_commitments", refuse)
    recording_id = harness.upload_ok(wav_bytes(synth_samples(STANDARD_PARTS, seed=1110)))
    worker = _streaming_worker(harness, WaveBlockSource(), settings=_enabled(harness))
    assert worker.run_once() is True
    assert harness.job_for(recording_id)["status"] == "queued"  # retried like any unexpected error
    assert _chunks(harness, recording_id) == []
    assert _stored(harness, recording_id) == []
    assert not (harness.settings.audio_dir / "chunks" / recording_id / "generation-1").exists()


def test_failed_capture_records_nothing_and_keeps_transcription(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    finished = 0
    real_finish = wbc.BlockCommitmentBuilder.finish

    def finish_fails_for_the_second_chunk(self: wbc.BlockCommitmentBuilder) -> wbc.BlockCommitments:
        nonlocal finished
        finished += 1
        if finished == 2:
            raise wbc.BlockCommitmentError("layout_mismatch", "synthetic")
        return real_finish(self)

    monkeypatch.setattr(wbc.BlockCommitmentBuilder, "finish", finish_fails_for_the_second_chunk)
    caplog.set_level(logging.WARNING, logger="agentch.worker")
    recording_id, _ = _process(harness, seed=1111)
    assert len(_chunks(harness, recording_id)) == 2
    assert _stored(harness, recording_id) == []  # never a partial set
    assert "not recorded (layout_mismatch)" in caplog.text


# --- retention and erasure ---------------------------------------------------------------------------------------


class _UndeletableChunks(AudioStore):
    def delete_file(self, relative_path: str) -> None:
        if relative_path.startswith("chunks/"):
            raise PermissionError("synthetic")
        super().delete_file(relative_path)

    def delete_chunk_dir(self, recording_id: str) -> None:
        raise PermissionError("synthetic")


def test_deleted_audio_and_expiry_remove_the_commitments(harness: Harness) -> None:
    recording_id, _ = _process(harness, seed=1112)
    first, second = _stored(harness, recording_id)
    with _db(harness) as conn, conn:
        conn.execute("UPDATE audio_files SET deleted_at_ms = 1 WHERE id = ?", (first["audio_file_id"],))
    assert [r["chunk_id"] for r in _stored(harness, recording_id)] == [second["chunk_id"]]

    kept_id, _ = _process(harness, seed=1113)
    with _db(harness) as conn:
        with conn:
            conn.execute("UPDATE recordings SET audio_expires_at_ms = 1 WHERE id = ?", (recording_id,))
        # An expired commitment is unavailable even before the cleanup job gets to its row.
        assert load_chunk_commitments(conn, second["chunk_id"], now_ms=to_ms(harness.clock())) is None
        # A failed file deletion leaves the recording unpurged, but its digests go at once.
        purge_expired_audio(conn, _UndeletableChunks(harness.settings.audio_dir), to_ms(harness.clock()))
        assert conn.execute("SELECT audio_purged_at_ms FROM recordings WHERE id = ?", (recording_id,)).fetchone()[0] \
            is None
    assert _stored(harness, recording_id) == []
    assert len(_stored(harness, kept_id)) == 2  # other recordings are untouched

    with _db(harness) as conn:
        with conn:
            conn.execute("UPDATE recordings SET audio_expires_at_ms = 1 WHERE id = ?", (kept_id,))
        purge_expired_audio(conn, AudioStore(harness.settings.audio_dir), to_ms(harness.clock()))
    assert _stored(harness, kept_id) == []


def test_erasures_remove_commitments_scoped_to_what_was_erased(harness: Harness) -> None:
    recording_id, _ = _process(harness, seed=1114)
    other_id, _ = _process(harness, seed=1115)
    first, second = _stored(harness, recording_id)
    now = to_ms(harness.clock())
    with _db(harness) as conn, conn:
        # A segment erasure tombstone for chunk 0 (as agentch.segment_erasure writes it).
        conn.execute("""INSERT INTO segment_erasures (segment_id, recording_id, erasure_id, origin, chunk_index,
                            start_ms, end_ms, erased_at_ms) VALUES (?, ?, 'era_seg_1', 'admin_api', ?, ?, ?, ?)""",
                     (10**9, recording_id, first["chunk_index"], first["start_ms"], first["end_ms"], now))
    assert [r["chunk_id"] for r in _stored(harness, recording_id)] == [second["chunk_id"]]
    assert len(_stored(harness, other_id)) == 2

    with _db(harness) as conn, conn:
        conn.execute("""INSERT INTO transcript_erasures (recording_id, erasure_id, erased_at_ms, segments_erased,
                            revisions_erased, tasks_erased, due_revalidations_erased, speakers_erased)
                        VALUES (?, 'era_rec_1', ?, 0, 0, 0, 0, 0)""", (recording_id, now))
    assert _stored(harness, recording_id) == []
    assert len(_stored(harness, other_id)) == 2

    with _db(harness) as conn, conn:
        # A manifest reservation has no chunk index, so it cannot be scoped: the whole recording goes.
        conn.execute("""INSERT INTO segment_erasures (segment_id, recording_id, erasure_id, origin, erased_at_ms)
                        VALUES (?, ?, 'era_seg_2', 'manifest_reservation', ?)""", (10**9 + 1, other_id, now))
    assert _stored(harness, other_id) == []


# --- migration and exposure --------------------------------------------------------------------------------------


def test_version_18_archive_upgrades_with_an_empty_table_and_unattested_chunks(harness: Harness) -> None:
    recording_id, _ = _process(harness, seed=1116, settings=harness.settings)
    for worker in harness.workers:
        worker.close()
    harness.workers.clear()
    audited = ("recordings", "audio_files", "chunks", "jobs", "segments", "usage_events")
    raw = sqlite3.connect(harness.settings.db_path)
    try:
        drop_schema_19_objects(raw)
        raw.execute("UPDATE schema_meta SET version = 18")
        raw.commit()
        before = {t: raw.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall() for t in audited}
    finally:
        raw.close()

    init_db(harness.settings.db_path)

    with _db(harness) as conn:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 20
        assert conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0] == 0
        assert {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid")] for t in audited} == before
        assert all(load_chunk_commitments(conn, c["id"], now_ms=to_ms(harness.clock())) is None for c in _chunks(harness, recording_id))
    init_db(harness.settings.db_path)  # idempotent reopen


def test_commitments_are_never_logged_returned_or_exposed(
    harness: Harness, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    recording_id, _ = _process(harness, seed=1117)
    secrets: list[str] = []
    with _db(harness) as conn:
        for chunk in _chunks(harness, recording_id):
            stored = load_chunk_commitments(conn, chunk["id"], now_ms=to_ms(harness.clock()))
            assert stored is not None
            secrets += [digest.hex() for digest in stored.commitments.digests]
            assert all(d.hex() not in repr(stored) for d in stored.commitments.digests)
            assert stored.context_bytes.hex() not in repr(stored)
    assert secrets
    responses = [
        harness.get(f"/v1/recordings/{recording_id}").text,
        harness.get(f"/v1/recordings/{recording_id}/segments").text,
        harness.get("/v1/admin/jobs", scope="admin").text,
        harness.get("/v1/search", q="合成").text,
    ]
    for text in [caplog.text, *responses]:
        assert not any(secret in text for secret in secrets)
    exposed = [REPO / "agentch" / "cli.py", REPO / "agentch" / "mcp_server.py",
               *sorted((REPO / "agentch" / "api").rglob("*.py"))]
    for source in exposed:
        text = source.read_text(encoding="utf-8")
        assert TABLE not in text and "block_commitments" not in text, source.name
