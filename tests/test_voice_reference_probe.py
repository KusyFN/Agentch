"""Issue #66 slice: library-only extraction probe for one granted voice reference intent.

All audio is synthesized tones written by the test worker, and the embedding backend is a stand-in that returns a
fixed-size list. No real recording, person, model, key, network or native library is used. The probe returns only
a status: these tests check that it reads exactly the granted span of the exact registered chunk, refuses every
other source, and discards its result when the source or the authorization changes while the backend runs.

The chunks are written by the real streaming worker with the WAV block commitment capture enabled, so every
successful probe goes from the writer's own commitments through the grant to the verified span. Chunks written by
the in-memory path or with the capture off are refused as unattested; nothing is attested after the fact.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import shutil
import sqlite3
import struct
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import Harness, WaveDecoder, synth_samples, texts_script, wav_bytes
from test_speakers_and_tasks import SequenceDiarizer
from test_streaming_worker import WaveBlockSource
from test_voice_reference_intents import (
    LONG_PARTS,
    TEXTS,
    _admin,
    _body,
    _create_person,
    _enable,
    _execute,
    _grant,
    _link,
    _process,
    _revoke,
    _rows,
)

from agentch import voice_reference_probe as probe
from agentch.db import connect
from agentch.providers import FakeTranscriptionProvider
from agentch.storage import AudioStore
from agentch.timeutil import from_ms
from agentch.worker import Worker
from agentch.voice_embedding import VoiceEmbeddingError, embed_wav_span
from agentch.voice_match_preview import ExtractorSpec, SpanQuality
from agentch.wav_span import WavSpanError, read_wav_span_from_descriptor

SEED = 401
DIM = 8
SPEC = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ab" * 32, dimension=DIM)


class FakeBackend:
    """Records the waveforms it gets (test-only) and returns a valid vector. `during` runs inside embed()."""

    def __init__(self, during: Callable[[], None] | None = None, error: Exception | None = None) -> None:
        self.spec = SPEC
        self.during = during
        self.error = error
        self.seen: list[np.ndarray] = []

    def embed(self, waveform: np.ndarray) -> object:
        self.seen.append(np.array(waveform, copy=True))
        if self.during is not None:
            self.during()
        if self.error is not None:
            raise self.error
        return [float(np.mean(np.abs(waveform))) + i for i in range(DIM)]


@dataclasses.dataclass
class Granted:
    harness: Harness
    recording_id: str
    other_recording_id: str
    intents: dict[str, str]  # label -> intent_id

    @property
    def settings(self) -> Any:
        return dataclasses.replace(self.harness.settings, voice_reference_intents_enabled=True)

    def chunk(self, label: str) -> dict[str, Any]:
        rows = _rows(self.harness, """SELECT c.id, c.chunk_index, c.start_ms, c.end_ms, f.id, f.relative_path,
                                             f.byte_size
                                      FROM voice_reference_intents AS i JOIN chunks AS c ON c.id = i.chunk_id
                                      JOIN audio_files AS f ON f.id = c.audio_file_id WHERE i.intent_id = ?""",
                     self.intents[label])
        chunk_id, index, start_ms, end_ms, file_id, relative_path, byte_size = rows[0]
        return {"chunk_id": chunk_id, "index": index, "start_ms": start_ms, "end_ms": end_ms, "file_id": file_id,
                "relative_path": relative_path, "byte_size": byte_size,
                "path": self.harness.settings.audio_dir / relative_path}

    def span_ms(self, label: str) -> tuple[int, int]:
        start_cs, end_cs = _rows(self.harness, "SELECT start_cs, end_cs FROM voice_reference_intents WHERE intent_id = ?",
                                 self.intents[label])[0]
        return start_cs * 10, end_cs * 10


def _process_streamed(harness: Harness, seeds: list[int], *, capture: bool) -> list[str]:
    """Uploads and processes recordings with the real streaming worker; ``capture`` turns on its commitments."""
    texts: dict[str, list[str]] = {}
    worker = Worker(
        settings=dataclasses.replace(harness.settings, wav_block_commitments_enabled=capture),
        store=AudioStore(harness.settings.audio_dir),
        decoder=WaveDecoder(),  # read only by the diarization step; chunks come from the two streaming passes
        provider=FakeTranscriptionProvider(script=texts_script(texts)),
        diarizer=SequenceDiarizer(["c1", "c2"]),
        clock=harness.clock,
        random_fraction=lambda: 1.0,
        block_source=WaveBlockSource(),
    )
    harness.workers.append(worker)
    ids = []
    for seed in seeds:
        recording_id = harness.upload_ok(wav_bytes(synth_samples(LONG_PARTS, seed)),
                                         recorded_at="2026-11-30T10:00:00+09:00")
        texts[recording_id] = list(TEXTS)
        ids.append(recording_id)
    harness.drain(worker)
    return ids


def _grant_both(harness: Harness, rid: str) -> dict[str, str]:
    ids = {}
    for label, name in (("A", "Person Alpha"), ("B", "Person Beta")):
        person = _create_person(harness, name)
        _link(harness, rid, label, person["person_id"])
        ids[label] = _grant(harness, _body(harness, rid, label, person))["intent_id"]
    return ids


def _commitment_count(harness: Harness) -> int:
    return _rows(harness, "SELECT COUNT(*) FROM chunk_block_commitments")[0][0]


@pytest.fixture
def granted(harness: Harness) -> Granted:
    """Recording 1: slot A linked to Person Alpha and slot B to Person Beta, one 4 s intent each (A lies in chunk 0,
    B in a later chunk). Recording 2 is processed but has no intent. Every chunk carries writer commitments."""
    _enable(harness)
    rid, other = _process_streamed(harness, [SEED, SEED + 1], capture=True)
    ids = _grant_both(harness, rid)
    attested = _rows(harness, """SELECT COUNT(*) FROM chunks AS c JOIN chunk_block_commitments AS b ON b.chunk_id = c.id
                                 WHERE c.recording_id = ?""", rid)[0][0]
    total = _rows(harness, "SELECT COUNT(*) FROM chunks WHERE recording_id = ?", rid)[0][0]
    assert attested == total >= 2, "the streaming worker must have attested every chunk it wrote"
    return Granted(harness, rid, other, ids)


@pytest.fixture
def conn(harness: Harness) -> Iterator[sqlite3.Connection]:
    connection = connect(harness.settings.db_path)
    try:
        yield connection
    finally:
        connection.close()


def _run(granted: Granted, conn: sqlite3.Connection, label: str, backend: Any, **kwargs: Any) -> probe.ProbeResult:
    settings = kwargs.pop("settings", granted.settings)
    intent_id = kwargs.pop("intent_id", granted.intents[label])
    return probe.probe_reference_extraction(conn, settings, intent_id, backend, clock=granted.harness.clock)


def _state(harness: Harness) -> dict[str, list[tuple]]:
    tables = ("voice_reference_intents", "transcript_mutations", "audio_files", "chunks", "recordings", "segments",
              "jobs", "people", "recording_speaker_people", "chunk_block_commitments")
    return {t: _rows(harness, f"SELECT * FROM {t} ORDER BY rowid") for t in tables}


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(root)): (p.lstat().st_size, p.lstat().st_mtime_ns) for p in sorted(root.rglob("*"))}


# --- success ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("label", ["A", "B"])
def test_success_reads_exactly_the_granted_span_of_the_bound_chunk_and_returns_only_a_status(
    granted: Granted, conn: sqlite3.Connection, caplog: pytest.LogCaptureFixture, label: str,
) -> None:
    chunk = granted.chunk(label)
    if label == "B":
        assert chunk["index"] >= 1 and chunk["start_ms"] > 0, "B must exercise a later chunk with an offset"
    audio_root = granted.harness.settings.audio_dir
    before_db, before_files = _state(granted.harness), _tree(audio_root)
    backend = FakeBackend()

    with caplog.at_level(logging.DEBUG):
        result = _run(granted, conn, label, backend)

    assert result == probe.ProbeResult(succeeded=True, code="succeeded")
    assert [f.name for f in dataclasses.fields(result)] == ["succeeded", "code"]
    for secret in (granted.recording_id, granted.intents[label], chunk["relative_path"], str(audio_root)):
        assert secret not in repr(result)
    # The backend got exactly the granted span of the ORIGINAL timeline, read from the chunk at its offset.
    start_ms, end_ms = granted.span_ms(label)
    original = synth_samples(LONG_PARTS, SEED)
    expected = original[start_ms * 16:end_ms * 16].astype(np.float32) / np.float32(32768.0)
    assert len(backend.seen) == 1 and np.array_equal(backend.seen[0], expected)
    # No side effects: no database write, no file created or touched, nothing logged.
    assert conn.total_changes == 0
    assert _state(granted.harness) == before_db and _tree(audio_root) == before_files
    assert caplog.records == []


def test_lease_generation_layout_is_accepted_and_other_generations_are_refused(
    granted: Granted, conn: sqlite3.Connection,
) -> None:
    harness, rid = granted.harness, granted.recording_id
    chunk = granted.chunk("B")
    (lease,) = _rows(harness, "SELECT lease_generation FROM jobs WHERE recording_id = ?", rid)[0]
    assert lease >= 1
    name = f"{chunk['index']:04d}.wav"
    generation_dir = harness.settings.audio_dir / "chunks" / rid / f"generation-{lease}"
    assert chunk["relative_path"] == f"chunks/{rid}/generation-{lease}/{name}"  # written there by the worker
    assert _run(granted, conn, "B", FakeBackend()).succeeded

    (generation_dir.parent / f"generation-{lease + 1}").mkdir(mode=0o700)
    shutil.copy(generation_dir / name, generation_dir.parent / f"generation-{lease + 1}" / name)
    for relative in (f"chunks/{rid}/generation-{lease + 1}/{name}", f"chunks/{rid}/generation-0{lease}/{name}",
                     f"chunks/{rid}/generation-{lease}/x{name}", f"chunks/{rid}/generation--1/{name}"):
        _execute(harness, "UPDATE audio_files SET relative_path = ? WHERE id = ?", relative, chunk["file_id"])
        backend = FakeBackend()
        assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "source_not_canonical"), relative
        assert backend.seen == []


def test_attested_chunk_moved_to_another_canonical_layout_is_refused(
    granted: Granted, conn: sqlite3.Connection,
) -> None:
    # The same bytes under an older generation or the in-memory layout pass the path check, but the commitments
    # name the generation path the worker wrote, so they no longer describe the row: refused before any read.
    harness, rid = granted.harness, granted.recording_id
    chunk = granted.chunk("B")
    name = f"{chunk['index']:04d}.wav"
    older = harness.settings.audio_dir / "chunks" / rid / "generation-0"
    older.mkdir(mode=0o700)
    shutil.copy(chunk["path"], older / name)
    shutil.copy(chunk["path"], harness.settings.audio_dir / "chunks" / rid / name)
    for relative in (f"chunks/{rid}/generation-0/{name}", f"chunks/{rid}/{name}"):
        _execute(harness, "UPDATE audio_files SET relative_path = ? WHERE id = ?", relative, chunk["file_id"])
        backend = FakeBackend()
        assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "commitments_invalid"), relative
        assert backend.seen == []


# --- writer attestation ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("writer", ["in_memory", "streaming_capture_off"])
def test_chunks_without_writer_commitments_are_unattested_and_never_backfilled(
    harness: Harness, conn: sqlite3.Connection, writer: str,
) -> None:
    _enable(harness)
    if writer == "in_memory":
        (rid,) = _process(harness, [SEED])
    else:
        (rid,) = _process_streamed(harness, [SEED], capture=False)
    ids = _grant_both(harness, rid)
    assert _commitment_count(harness) == 0
    settings = dataclasses.replace(harness.settings, voice_reference_intents_enabled=True)
    for intent_id in ids.values():
        backend = FakeBackend()
        result = probe.probe_reference_extraction(conn, settings, intent_id, backend, clock=harness.clock)
        assert result == probe.ProbeResult(False, "source_unattested")
        assert backend.seen == []
    assert _commitment_count(harness) == 0  # the probe never computes or stores commitments itself


def test_same_size_canonical_substitute_installed_before_opening_is_refused(
    granted: Granted, conn: sqlite3.Connection,
) -> None:
    chunk = granted.chunk("B")
    path: Path = chunk["path"]
    samples = (chunk["end_ms"] - chunk["start_ms"]) * 16
    substitute = synth_samples(LONG_PARTS, SEED + 99)[chunk["start_ms"] * 16:chunk["start_ms"] * 16 + samples]
    replacement = path.with_name("substitute.tmp")
    replacement.write_bytes(wav_bytes(substitute))
    assert replacement.stat().st_size == chunk["byte_size"]  # canonical header, same length, one link
    os.replace(replacement, path)

    backend = FakeBackend()
    assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "source_content_mismatch")
    assert backend.seen == []  # no unverified sample ever reaches the extractor


def test_missing_commitments_row_is_unattested(granted: Granted, conn: sqlite3.Connection) -> None:
    _execute(granted.harness, "DELETE FROM chunk_block_commitments WHERE chunk_id = ?", granted.chunk("B")["chunk_id"])
    backend = FakeBackend()
    assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "source_unattested")
    assert backend.seen == []
    assert _run(granted, conn, "A", FakeBackend()).succeeded  # other chunks keep their own commitments


def _tamper_commitments(granted: Granted, chunk_id: int, **columns: object) -> None:
    """Test-only: rewrites a stored row as an attacker with database write access could (drops the update guard)."""
    _execute(granted.harness, "DROP TRIGGER IF EXISTS chunk_block_commitments_no_update")
    assignments = ", ".join(f"{name} = ?" for name in columns)
    _execute(granted.harness, f"UPDATE chunk_block_commitments SET {assignments} WHERE chunk_id = ?",
             *columns.values(), chunk_id)


@pytest.mark.parametrize("wrong", ["flipped_digests", "malformed_blob", "other_generation", "other_chunk_blob"])
def test_wrong_commitments_are_refused_without_extraction(
    granted: Granted, conn: sqlite3.Connection, wrong: str,
) -> None:
    chunk = granted.chunk("B")
    (blob, lease) = _rows(granted.harness, "SELECT commitments, lease_generation FROM chunk_block_commitments "
                                           "WHERE chunk_id = ?", chunk["chunk_id"])[0]
    if wrong == "flipped_digests":  # still a valid encoding of the right geometry, but every digest is wrong
        changed = bytearray(blob)
        for offset in range(26, len(changed), 32):
            changed[offset] ^= 0x01
        _tamper_commitments(granted, chunk["chunk_id"], commitments=bytes(changed))
        expected = "source_content_mismatch"
    elif wrong == "malformed_blob":
        _tamper_commitments(granted, chunk["chunk_id"], commitments=b"XXXX" + bytes(blob[4:]))
        expected = "commitments_invalid"
    elif wrong == "other_generation":  # a row claiming another claim's generation and path
        rid = granted.recording_id
        _tamper_commitments(granted, chunk["chunk_id"], lease_generation=lease + 1,
                            relative_path=f"chunks/{rid}/generation-{lease + 1}/{chunk['index']:04d}.wav")
        expected = "commitments_invalid"
    else:  # chunk A's genuine digests under B's header and geometry: made for another context and other bytes
        a_blob = _rows(granted.harness, "SELECT commitments FROM chunk_block_commitments WHERE chunk_id = ?",
                       granted.chunk("A")["chunk_id"])[0][0]
        a_digests = [a_blob[i:i + 32] for i in range(26, len(a_blob), 32)]
        b_count = (len(blob) - 26) // 32
        borrowed = b"".join(a_digests[i % len(a_digests)] for i in range(b_count))
        _tamper_commitments(granted, chunk["chunk_id"], commitments=bytes(blob[:26]) + borrowed)
        expected = "source_content_mismatch"
    backend = FakeBackend()
    assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, expected)
    assert backend.seen == []


def test_commitments_removed_while_computing_discard_the_result(granted: Granted, conn: sqlite3.Connection) -> None:
    chunk_id = granted.chunk("B")["chunk_id"]
    backend = FakeBackend(during=lambda: _execute(granted.harness,
                                                  "DELETE FROM chunk_block_commitments WHERE chunk_id = ?", chunk_id))
    assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "authorization_changed")
    assert len(backend.seen) == 1


def test_end_boundary_block_is_verified_and_later_blocks_are_not_read(
    granted: Granted, conn: sqlite3.Connection,
) -> None:
    chunk = granted.chunk("B")
    path: Path = chunk["path"]
    pristine = path.read_bytes()
    total = (chunk["end_ms"] - chunk["start_ms"]) * 16
    (block,) = _rows(granted.harness, "SELECT block_samples FROM chunk_block_commitments WHERE chunk_id = ?",
                     chunk["chunk_id"])[0]
    start_ms, end_ms = granted.span_ms("B")
    span_end = (end_ms - chunk["start_ms"]) * 16  # exclusive, on the chunk's own timeline
    last_block_end = min(-(-span_end // block) * block, total)

    def flip(sample: int) -> None:
        changed = bytearray(pristine)
        changed[44 + 2 * sample] ^= 0x01
        with open(path, "r+b") as handle:  # same file, same size: only the commitments can notice
            handle.write(bytes(changed))

    # The span's last sample and the last sample of the block holding it are both checked.
    for sample in sorted({span_end - 1, last_block_end - 1}):
        flip(sample)
        backend = FakeBackend()
        assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "source_content_mismatch"), sample
        assert backend.seen == []
    # The first sample after the last overlapped block is neither read nor checked, and never reaches the backend.
    if last_block_end < total:
        flip(last_block_end)
        backend = FakeBackend()
        assert _run(granted, conn, "B", backend).succeeded
        original = synth_samples(LONG_PARTS, SEED)
        expected = original[start_ms * 16:end_ms * 16].astype(np.float32) / np.float32(32768.0)
        assert len(backend.seen) == 1 and np.array_equal(backend.seen[0], expected)


def test_canonical_chunk_paths_are_exactly_the_worker_layouts() -> None:
    rid = "rec_0123456789abcdef0123456789abcdef"
    ok = [(f"chunks/{rid}/0003.wav", 3, 0), (f"chunks/{rid}/generation-0/0003.wav", 3, 0),
          (f"chunks/{rid}/generation-2/0003.wav", 3, 2), (f"chunks/{rid}/generation-1/12345.wav", 12345, 7)]
    for path, index, lease in ok:
        assert probe.is_canonical_chunk_path(path, rid, index, lease), path
    refused = [(f"chunks/{rid}/0003.wav", 4, 0), (f"chunks/{rid}/3.wav", 3, 0), (f"originals/{rid}.wav", 3, 0),
               (f"chunks/{rid}/generation-3/0003.wav", 3, 2), (f"chunks/{rid}/generation-01/0003.wav", 3, 2),
               (f"chunks/{rid}/generation-1/../0003.wav", 3, 2), ("chunks/rec_other/0003.wav", 3, 0),
               (f"chunks/{rid}/generation-1/sub/0003.wav", 3, 2), (f"/chunks/{rid}/0003.wav", 3, 0)]
    for path, index, lease in refused:
        assert not probe.is_canonical_chunk_path(path, rid, index, lease), path


# --- refused before reading -----------------------------------------------------------------------------------


def test_setting_off_refuses_an_earlier_grant_without_reading_anything(granted: Granted) -> None:
    closed = connect(granted.harness.settings.db_path)
    closed.close()  # any database access would raise
    backend = FakeBackend()
    off = dataclasses.replace(granted.harness.settings, voice_reference_intents_enabled=False)
    assert _run(granted, closed, "A", backend, settings=off) == probe.ProbeResult(False, "feature_disabled")
    assert backend.seen == []


def test_unknown_malformed_ended_or_expired_intents_are_refused(granted: Granted, conn: sqlite3.Connection) -> None:
    backend = FakeBackend()
    for intent_id in ("vri_" + "0" * 32, "vri_short", "../vri", None):
        assert _run(granted, conn, "A", backend, intent_id=intent_id) == probe.ProbeResult(False, "intent_not_found")
    assert _revoke(granted.harness, granted.intents["A"]).status_code == 200
    assert _run(granted, conn, "A", backend) == probe.ProbeResult(False, "intent_not_usable")

    (expires,) = _rows(granted.harness, "SELECT audio_expires_at_ms FROM voice_reference_intents WHERE intent_id = ?",
                       granted.intents["B"])[0]
    granted.harness.clock.now = from_ms(expires)  # expired at the deadline itself
    assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "intent_not_usable")
    assert backend.seen == []


def test_invalid_backend_is_refused_before_any_read(granted: Granted) -> None:
    closed = connect(granted.harness.settings.db_path)
    closed.close()
    backend = FakeBackend()
    backend.spec = None  # type: ignore[assignment]
    assert _run(granted, closed, "A", backend) == probe.ProbeResult(False, "invalid_backend")


def test_foreign_original_and_escaping_paths_are_refused(granted: Granted, conn: sqlite3.Connection) -> None:
    harness, rid, other = granted.harness, granted.recording_id, granted.other_recording_id
    chunk = granted.chunk("B")
    other_path = _rows(harness, "SELECT relative_path FROM audio_files WHERE recording_id = ? AND kind = 'chunk' "
                                "ORDER BY id LIMIT 1", other)[0][0]
    foreign_copy = f"chunks/{other}/{chunk['index'] + 50:04d}.wav"
    shutil.copy(harness.settings.audio_dir / other_path, harness.settings.audio_dir / foreign_copy)
    for relative in (foreign_copy, f"chunks/{rid}/../{other}/{chunk['index']:04d}.wav", f"originals/{rid}-x.wav",
                     f"{chunk['relative_path']}/", f"chunks/{rid}/{chunk['index'] + 1:04d}.wav"):
        _execute(harness, "UPDATE audio_files SET relative_path = ? WHERE id = ?", relative, chunk["file_id"])
        backend = FakeBackend()
        assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "source_not_canonical"), relative
        assert backend.seen == []

    # A chunk file row that belongs to another recording is not this intent's source (the fresh check sees it too).
    _execute(harness, "UPDATE audio_files SET relative_path = ?, recording_id = ? WHERE id = ?",
             chunk["relative_path"], other, chunk["file_id"])
    result = _run(granted, conn, "B", FakeBackend())
    assert not result.succeeded and result.code in {"intent_not_usable", "source_not_canonical"}


def test_symlinked_file_or_directory_and_missing_files_are_refused(
    granted: Granted, conn: sqlite3.Connection, tmp_path: Path,
) -> None:
    chunk = granted.chunk("B")
    path: Path = chunk["path"]
    outside = tmp_path / "outside"
    outside.mkdir()
    shutil.copy(path, outside / path.name)

    path.unlink()
    assert _run(granted, conn, "B", FakeBackend()) == probe.ProbeResult(False, "source_unavailable")

    path.symlink_to(outside / path.name)  # same bytes, but the final component is a link
    assert _run(granted, conn, "B", FakeBackend()) == probe.ProbeResult(False, "source_unavailable")
    path.unlink()
    shutil.copy(outside / path.name, path)
    assert _run(granted, conn, "B", FakeBackend()).succeeded

    recording_dir = path.parent  # a directory component that is a link to an identical copy
    moved = tmp_path / "moved-recording-dir"
    os.replace(recording_dir, moved)
    recording_dir.symlink_to(moved, target_is_directory=True)
    backend = FakeBackend()
    assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "source_unavailable")
    assert backend.seen == []


def test_size_and_layout_mismatches_are_refused(granted: Granted, conn: sqlite3.Connection) -> None:
    harness = granted.harness
    chunk = granted.chunk("B")
    path: Path = chunk["path"]
    pristine = path.read_bytes()
    samples = (chunk["end_ms"] - chunk["start_ms"]) * 16
    assert chunk["byte_size"] == len(pristine) == 44 + 2 * samples  # the documented worker size

    with open(path, "ab") as handle:
        handle.write(b"\x00\x00")
    assert _run(granted, conn, "B", FakeBackend()) == probe.ProbeResult(False, "source_size_mismatch")
    path.write_bytes(pristine)

    _execute(harness, "UPDATE audio_files SET byte_size = byte_size + 2 WHERE id = ?", chunk["file_id"])
    assert _run(granted, conn, "B", FakeBackend()) == probe.ProbeResult(False, "source_size_mismatch")
    _execute(harness, "UPDATE audio_files SET byte_size = ? WHERE id = ?", chunk["byte_size"], chunk["file_id"])

    # Same size, but the header says 8 kHz: not the canonical layout.
    header = bytearray(pristine)
    header[24:32] = struct.pack("<II", 8_000, 16_000)
    path.write_bytes(bytes(header))
    assert _run(granted, conn, "B", FakeBackend()) == probe.ProbeResult(False, "source_layout_mismatch")
    # Same size, but the data chunk declares fewer samples than the chunk row covers (an extra trailing chunk).
    shorter = bytearray(pristine)
    shorter[40:44] = struct.pack("<I", 2 * samples - 2)
    path.write_bytes(bytes(shorter))
    backend = FakeBackend()
    assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "source_layout_mismatch")
    assert backend.seen == []
    path.write_bytes(pristine)
    assert _run(granted, conn, "B", FakeBackend()).succeeded


def test_backend_failure_is_a_status_without_details(granted: Granted, conn: sqlite3.Connection) -> None:
    secret = str(granted.chunk("B")["path"])
    result = _run(granted, conn, "B", FakeBackend(error=RuntimeError(secret)))
    assert result == probe.ProbeResult(False, "extraction_refused")
    assert secret not in repr(result)


# --- changes while the backend runs ------------------------------------------------------------------------------


def test_disk_reads_and_extractor_run_outside_the_database_snapshot(
    granted: Granted, conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_span = probe.read_committed_span

    def checked_read(*args, **kwargs):
        assert not conn.in_transaction
        return read_span(*args, **kwargs)

    def checked_backend() -> None:
        assert not conn.in_transaction

    monkeypatch.setattr(probe, "read_committed_span", checked_read)
    assert _run(granted, conn, "B", FakeBackend(during=checked_backend)) == probe.ProbeResult(True, "succeeded")


def test_revoke_while_computing_discards_the_result(granted: Granted, conn: sqlite3.Connection) -> None:
    backend = FakeBackend(during=lambda: _revoke(granted.harness, granted.intents["B"]))
    assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "authorization_changed")
    assert len(backend.seen) == 1
    assert _rows(granted.harness, "SELECT ended_reason FROM voice_reference_intents WHERE intent_id = ?",
                 granted.intents["B"])[0][0] == "revoked"


def test_expiry_while_computing_discards_the_result(granted: Granted, conn: sqlite3.Connection) -> None:
    (expires,) = _rows(granted.harness, "SELECT audio_expires_at_ms FROM voice_reference_intents WHERE intent_id = ?",
                       granted.intents["B"])[0]

    def expire() -> None:
        granted.harness.clock.now = from_ms(expires)

    backend = FakeBackend(during=expire)
    assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "authorization_changed")
    assert len(backend.seen) == 1


def test_source_row_or_identity_change_while_computing_discards_the_result(
    granted: Granted, conn: sqlite3.Connection,
) -> None:
    harness = granted.harness
    chunk = granted.chunk("B")
    # Deleting the chunk file row ends the intent (database trigger).
    deleting = FakeBackend(during=lambda: _execute(harness, "UPDATE audio_files SET deleted_at_ms = 1 WHERE id = ?",
                                                   chunk["file_id"]))
    assert _run(granted, conn, "B", deleting) == probe.ProbeResult(False, "authorization_changed")

    # A change of the person ends A's intent the same way.
    person_id = _rows(harness, "SELECT person_id FROM voice_reference_intents WHERE intent_id = ?",
                      granted.intents["A"])[0][0]
    responses: list[int] = []
    renaming = FakeBackend(during=lambda: responses.append(_admin(
        harness, "PATCH", f"/v1/admin/people/{person_id}", json={"expected_revision": 1, "display_name": "Person Gamma"},
    ).status_code))
    assert _run(granted, conn, "A", renaming) == probe.ProbeResult(False, "authorization_changed")
    assert responses == [200]


@pytest.mark.parametrize("change", ["replace", "remove", "modify"])
def test_file_replaced_removed_or_modified_while_computing_discards_the_result(
    granted: Granted, conn: sqlite3.Connection, change: str,
) -> None:
    path: Path = granted.chunk("B")["path"]
    pristine = path.read_bytes()

    def act() -> None:
        if change == "replace":  # identical bytes, but another file
            replacement = path.with_name("replacement.tmp")
            replacement.write_bytes(pristine)
            os.replace(replacement, path)
        elif change == "remove":
            path.unlink()
        else:  # same inode and size, different content and times
            with open(path, "r+b") as handle:
                handle.seek(100)
                handle.write(b"\x01\x02")
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    backend = FakeBackend(during=act)
    assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "source_changed")
    assert len(backend.seen) == 1


# --- reusable reader pieces --------------------------------------------------------------------------------------


def test_descriptor_reader_rereads_from_the_header_and_leaves_the_descriptor_open(granted: Granted) -> None:
    chunk = granted.chunk("B")
    fd = os.open(chunk["path"], os.O_RDONLY)
    try:
        os.read(fd, 10)  # a previous read must not shift the header parse
        span = read_wav_span_from_descriptor(fd, 1_000, 4_000)
        again = read_wav_span_from_descriptor(fd, 1_000, 4_000)
        assert np.array_equal(span.samples, again.samples)
        assert span.source_samples == (chunk["end_ms"] - chunk["start_ms"]) * 16
        os.fstat(fd)  # still open
        for bad in (-1, True, "3"):
            with pytest.raises(WavSpanError):
                read_wav_span_from_descriptor(bad, 0, 3_000)  # type: ignore[arg-type]
        quality = SpanQuality(speech_ms=3_000, overlap=False, noisy=False)
        with pytest.raises(VoiceEmbeddingError):
            embed_wav_span(span, 1_010, 4_010, quality, FakeBackend())  # offsets differ from the read
        invalid = dataclasses.replace(span, samples=np.tile(span.samples, 2))
        backend = FakeBackend()
        with pytest.raises(VoiceEmbeddingError, match="exactly the declared"):
            embed_wav_span(invalid, 1_000, 4_000, quality, backend)
        assert backend.seen == []
        assert embed_wav_span(span, 1_000, 4_000, quality, FakeBackend()).start_ms == 1_000
    finally:
        os.close(fd)


def test_hard_linked_chunk_is_refused(granted: Granted, conn: sqlite3.Connection, tmp_path: Path) -> None:
    path: Path = granted.chunk("B")["path"]
    os.link(path, tmp_path / "other-link.wav")
    backend = FakeBackend()
    assert _run(granted, conn, "B", backend) == probe.ProbeResult(False, "source_unavailable")
    assert backend.seen == []


def test_chunk_path_rejects_malformed_recording_and_negative_index() -> None:
    rid = "rec_0123456789abcdef0123456789abcdef"
    assert not probe.is_canonical_chunk_path("chunks/folder/sub/0003.wav", "folder/sub", 3, 1)
    assert not probe.is_canonical_chunk_path(f"chunks/{rid}/-001.wav", rid, -1, 1)
