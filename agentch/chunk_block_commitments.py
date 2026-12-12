"""Stored block commitments of streamed speech chunks (Issue #66 slice after #73; opt-in, default off).

Why: :mod:`agentch.wav_block_commitments` can prove that bytes read later equal the bytes committed to, but only if
the commitments were made from the bytes the worker actually wrote and are kept where a stale or replaced worker
cannot write. This module is that bookkeeping:

* :class:`ChunkCommitmentContext` names exactly one streamed chunk file (recording, claim generation, chunk index,
  original-timeline offsets, total sample count and generation path) and encodes it as the commitment *context*:
  versioned, fixed-width integers and length-prefixed strings, so two different chunks never share an encoding.
  It deliberately holds no database ids: the ``audio_files`` and ``chunks`` ids are assigned only when the chunk is
  registered, after its bytes were written and committed to, so the context must not depend on them. The row
  binds the ids instead, and the guard trigger checks them against these fields.
* :func:`insert_chunk_commitments` stores one chunk's commitments. The caller (the worker) must hold the
  lease-fenced registration transaction and must have inserted the chunk and its file row in it.
* :func:`load_chunk_commitments` reads them back after a restart, re-derives the context from the live chunk and
  file rows, and refuses any disagreement. It returns ``None`` for a chunk without commitments, which a later
  enrollment step must treat as unattested (fail closed): every chunk written before schema 19, while the capture
  was off, by the in-memory worker path, or whose capture failed.

Only the streaming worker's generation layout (``chunks/<recording>/generation-<n>/<index>.wav``) is accepted. The
in-memory path writes into a shared directory that a later attempt deletes and rewrites, so it cannot give the
same one-writer guarantee, and it is never attested.

Privacy: commitments are digests of private audio. They are never logged, returned by an API, CLI or MCP tool, or
used as an identity (two recordings of the same audio still get unrelated rows because the context differs). They
are deleted with their audio (see the schema 19 comment in :mod:`agentch.db`). ``repr`` hides them.
"""

from __future__ import annotations

import re
import sqlite3
import struct
from dataclasses import dataclass, field

from agentch.audio import TARGET_SAMPLE_RATE, ms_to_sample
from agentch.storage import AudioStore
from agentch.wav_block_commitments import (
    MAX_COMMITTED_SAMPLES,
    MAX_CONTEXT_BYTES,
    BlockCommitmentError,
    BlockCommitments,
)

CONTEXT_VERSION = 1
# Different from every other magic and domain in Agentch, so this encoding is never confused with another.
_CONTEXT_MAGIC = b"ACKC"
_RECORDING_ID = re.compile(r"rec_[0-9a-f]{32}")
_MAX_U32 = 2**32 - 1
_MAX_SQLITE_INT = 2**63 - 1
# Layout, little-endian: magic, version, recording id (u16 length + UTF-8), generation u64, chunk index u32,
# start_ms u64, end_ms u64, total samples u64, relative path (u16 length + UTF-8).
_HEAD = struct.Struct("<4sH")
_LENGTH = struct.Struct("<H")
_NUMBERS = struct.Struct("<QIQQQ")


@dataclass(frozen=True)
class ChunkCommitmentContext:
    """Identity of one streamed chunk file, encoded as the commitment context. Validated on construction."""

    recording_id: str
    lease_generation: int
    chunk_index: int
    start_ms: int
    end_ms: int
    relative_path: str

    def __post_init__(self) -> None:
        if type(self.recording_id) is not str or not _RECORDING_ID.fullmatch(self.recording_id):
            raise BlockCommitmentError("invalid_request", "context needs a canonical recording id")
        for value, high in ((self.lease_generation, _MAX_SQLITE_INT), (self.chunk_index, _MAX_U32),
                            (self.start_ms, _MAX_SQLITE_INT), (self.end_ms, _MAX_SQLITE_INT)):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= high:
                raise BlockCommitmentError("invalid_request", "context numbers are out of range")
        if self.end_ms <= self.start_ms:
            raise BlockCommitmentError("invalid_request", "context chunk is empty")
        if not 1 <= self.expected_samples <= MAX_COMMITTED_SAMPLES:
            raise BlockCommitmentError("invalid_request", "context chunk length is out of range")
        expected_path = AudioStore.generation_chunk_relpath(self.recording_id, self.lease_generation, self.chunk_index)
        if self.relative_path != expected_path:
            raise BlockCommitmentError("invalid_request", "context path is not this chunk's generation path")

    @property
    def expected_samples(self) -> int:
        """The chunk's sample count, computed as the chunk writers do (integer ms to samples at 16 kHz)."""
        return ms_to_sample(self.end_ms, TARGET_SAMPLE_RATE) - ms_to_sample(self.start_ms, TARGET_SAMPLE_RATE)

    def encode(self) -> bytes:
        recording = self.recording_id.encode("ascii")
        path = self.relative_path.encode("ascii")  # built from the canonical id and integers only
        encoded = b"".join((
            _HEAD.pack(_CONTEXT_MAGIC, CONTEXT_VERSION),
            _LENGTH.pack(len(recording)), recording,
            _NUMBERS.pack(self.lease_generation, self.chunk_index, self.start_ms, self.end_ms, self.expected_samples),
            _LENGTH.pack(len(path)), path,
        ))
        if len(encoded) > MAX_CONTEXT_BYTES:
            raise BlockCommitmentError("invalid_request", "context does not fit the commitment format")
        return encoded


@dataclass(frozen=True)
class StoredChunkCommitments:
    """Commitments of one chunk as stored, with the context re-derived from the live rows. Digests hidden."""

    chunk_id: int
    audio_file_id: int
    context: ChunkCommitmentContext
    commitments: BlockCommitments = field(repr=False)

    @property
    def expected_samples(self) -> int:
        return self.context.expected_samples

    @property
    def context_bytes(self) -> bytes:
        return self.context.encode()


def insert_chunk_commitments(
    conn: sqlite3.Connection, *, chunk_id: int, audio_file_id: int, context: ChunkCommitmentContext,
    commitments: BlockCommitments, now_ms: int,
) -> None:
    """Stores one chunk's commitments. Caller holds the fenced registration transaction (see agentch.worker).

    Raises :class:`BlockCommitmentError` when the commitments do not describe this context's length, and
    ``sqlite3.IntegrityError`` when the guard trigger refuses the row (another chunk, file, path or generation, a
    deleted file, a purged or erased recording, or a claim that is no longer running).
    """
    if not isinstance(context, ChunkCommitmentContext) or not isinstance(commitments, BlockCommitments):
        raise BlockCommitmentError("invalid_request", "insert needs a chunk context and block commitments")
    if commitments.total_samples != context.expected_samples:
        raise BlockCommitmentError("layout_mismatch", "commitments describe a chunk of another length")
    conn.execute(
        """INSERT INTO chunk_block_commitments (chunk_id, audio_file_id, recording_id, chunk_index, start_ms, end_ms,
               lease_generation, relative_path, context_version, total_samples, block_samples, commitments,
               created_at_ms)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (chunk_id, audio_file_id, context.recording_id, context.chunk_index, context.start_ms, context.end_ms,
         context.lease_generation, context.relative_path, CONTEXT_VERSION, commitments.total_samples,
         commitments.block_samples, commitments.encode(), now_ms),
    )


def load_chunk_commitments(
    conn: sqlite3.Connection, chunk_id: int, *, now_ms: int
) -> StoredChunkCommitments | None:
    """Returns live commitments of ``chunk_id``, or ``None`` when unattested or audio has expired.

    The context is rebuilt from the live ``chunks`` and ``audio_files`` rows plus the stored generation, and must
    equal every stored copy; the file must not be deleted and the recording's audio must not be purged. Any
    disagreement raises :class:`BlockCommitmentError` (``layout_mismatch``, or ``malformed_commitments`` for a
    blob that does not decode to the stored geometry). Reading does not touch audio. Run it inside one read
    snapshot together with whatever opens the file.
    """
    row = conn.execute(
        """SELECT b.chunk_id, b.audio_file_id, b.recording_id, b.chunk_index, b.start_ms, b.end_ms,
                  b.lease_generation, b.relative_path, b.context_version, b.total_samples, b.block_samples,
                  b.commitments,
                  c.recording_id AS live_recording_id, c.chunk_index AS live_chunk_index,
                  c.start_ms AS live_start_ms, c.end_ms AS live_end_ms, c.audio_file_id AS live_audio_file_id,
                  f.recording_id AS file_recording_id, f.kind, f.relative_path AS live_relative_path,
                  f.deleted_at_ms, r.audio_purged_at_ms
           FROM chunk_block_commitments AS b
                JOIN chunks AS c ON c.id = b.chunk_id
                JOIN audio_files AS f ON f.id = c.audio_file_id
                JOIN recordings AS r ON r.id = c.recording_id
           WHERE b.chunk_id = ? AND r.audio_expires_at_ms > ? AND f.expires_at_ms > ?""",
        (chunk_id, now_ms, now_ms),
    ).fetchone()
    if row is None:
        return None
    if (
        row["context_version"] != CONTEXT_VERSION
        or row["live_audio_file_id"] != row["audio_file_id"]
        or row["live_recording_id"] != row["recording_id"]
        or row["file_recording_id"] != row["recording_id"]
        or row["kind"] != "chunk"
        or row["deleted_at_ms"] is not None
        or row["audio_purged_at_ms"] is not None
        or row["live_relative_path"] != row["relative_path"]
    ):
        raise BlockCommitmentError("layout_mismatch", "stored commitments no longer match the live chunk")
    try:
        context = ChunkCommitmentContext(
            recording_id=row["live_recording_id"], lease_generation=row["lease_generation"],
            chunk_index=row["live_chunk_index"], start_ms=row["live_start_ms"], end_ms=row["live_end_ms"],
            relative_path=row["live_relative_path"],
        )
    except BlockCommitmentError:
        raise BlockCommitmentError("layout_mismatch", "stored commitments no longer match the live chunk") from None
    if (row["chunk_index"], row["start_ms"], row["end_ms"]) != (context.chunk_index, context.start_ms, context.end_ms):
        raise BlockCommitmentError("layout_mismatch", "stored commitments no longer match the live chunk")
    blob = row["commitments"]
    commitments = BlockCommitments.decode(blob if type(blob) is bytes else b"")
    if (commitments.total_samples, commitments.block_samples) != (context.expected_samples, row["block_samples"]) \
            or row["total_samples"] != context.expected_samples:
        raise BlockCommitmentError("malformed_commitments", "stored commitments do not match the chunk geometry")
    return StoredChunkCommitments(
        chunk_id=row["chunk_id"], audio_file_id=row["audio_file_id"], context=context, commitments=commitments,
    )
