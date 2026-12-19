"""Library-only probe: can the span of one active voice reference intent be embedded right now? (Issue #66)

Nothing in the worker, API, MCP server or scheduler calls this module (the default-off operator pilot reaches it only
through enrollment and agentch.voice_query_span, which reuses its chunk reader), and it adds no setting, migration,
download or persistence. A caller (today: tests only) passes an open database connection, the settings, the exact
``intent_id`` of an intent granted under :mod:`agentch.voice_reference_intents`, an
:class:`~agentch.voice_embedding.EmbeddingBackend` and a clock. The answer is a :class:`ProbeResult` that holds only
``succeeded`` and one fixed ``code``. The vector, the PCM samples, paths, ids and timings are never returned,
stored, logged or put into an error, and nothing is written to the database or the filesystem.

:func:`derive_reference_embedding` runs exactly the same steps and, only when all of them pass, also returns the
verified vector. Its one caller is the enrollment library (``agentch.voice_reference_enrollment``), which seals the
vector into the encrypted store in the same operation; nothing in the service calls either of them.

Order of steps (each failure ends the probe with its code):

1. ``AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED`` must be on. With the setting off (including an intent granted
   while it was on), nothing is read: no database row, no file and no backend call.
2. In one read snapshot (no write lock), the intent is read by its exact id and must pass
   :func:`agentch.voice_reference_intents.fresh_check` at the current clock (active, unexpired, request still
   eligible, bound facts unchanged). The bound chunk row and its ``audio_files`` row must belong to the same
   recording, be the chunk and file the intent names, be retained with the intent's deadline, and contain the
   span. The stored ``relative_path`` must be exactly one of the two layouts the worker writes for that recording
   and chunk index (see :func:`is_canonical_chunk_path`); anything else is refused. The original upload is
   never opened.
3. The stored ``byte_size`` must equal the documented chunk size: ``WAV_HEADER_BYTES + 2 * samples``, where the
   chunk holds samples ``[start_ms * 16, end_ms * 16)`` of the original timeline (``write_wav_slice`` and
   ``write_planned_chunks`` both floor ``ms * rate // 1000``, which is exact at 16 kHz).
4. Still in the same snapshot and at the same clock reading,
   :func:`agentch.chunk_block_commitments.load_chunk_commitments` reads the block commitments the streaming worker
   stored when it wrote the chunk. No live commitments is ``source_unattested``: every in-memory chunk, every chunk
   written before schema 19 or with the capture off or failed, and every expired, deleted, purged or erased chunk.
   Commitments that do not decode, no longer match the live rows, or do not name exactly the grant's chunk, file,
   recording, chunk index, offsets, path and a generation no later than the job's are ``commitments_invalid``.
   The probe never computes commitments itself, so nothing written earlier is attested after the fact.
5. Outside the snapshot, the file is opened by walking from the audio root one component at a time with
   directory descriptors and ``O_NOFOLLOW`` (no ``Path.resolve`` followed by a reopen, so a symlinked component
   cannot redirect the read). The opened descriptor must be a regular file with one link whose size equals the stored size.
   The span is read through that same descriptor with :func:`agentch.wav_block_commitments.read_committed_span`:
   the header must be the canonical header for the chunk's sample count, each block that overlaps the span is
   read once and compared with its commitment, and the samples handed on are cut from those same checked bytes.
   A same-size canonical WAV installed in place of the chunk before the open is ``source_content_mismatch``. There
   is no second read, no reopen and no fallback to unverified bytes. The span offset inside the chunk is
   ``intent start_ms - chunk start_ms``, an exact integer; nothing is clamped and the whole recording is never
   decoded.
6. The backend runs with no database transaction open and receives only those verified samples.
7. Afterwards the same descriptor and a fresh walk of the path must show the same file (device, inode, size,
   mtime, ctime, mode, link count); a replaced, removed or modified file is ``source_changed``. Then, with a new
   reading of the clock, steps 2 to 4 run again in a new snapshot and must produce exactly the same binding,
   commitments included; a revoke, an automatic end, the audio deadline passing, any change of the intent, chunk
   or file row, or commitments removed by deletion, purge or erasure is ``authorization_changed``. In every such
   case the computed vector is discarded.

Refusal codes are fixed strings. Neither the result nor any exception message carries a digest, the commitment
context, a path, an id or audio values.

Limitations: the probe asserts ``SpanQuality(speech_ms=span length, overlap=False, noisy=False)`` from the grant
itself (the admin confirmed a single speaker for the whole span, and the preflight excluded overlapping segments).
No noise detector exists; the extractor's silence guard still applies. Commitments prove only that the overlapped
blocks equal the bytes the streaming worker wrote; blocks outside the span are not read.
"""

from __future__ import annotations

import os
import re
import sqlite3
import stat
from dataclasses import dataclass, field
from typing import Any

from agentch import voice_reference_intents as intents
from agentch.audio import PcmAudio, ms_to_sample
from agentch.chunk_block_commitments import StoredChunkCommitments, load_chunk_commitments
from agentch.config import Settings
from agentch.db import read_snapshot
from agentch.storage import AudioStore
from agentch.streaming_chunks import BYTES_PER_SAMPLE, WAV_HEADER_BYTES
from agentch.timeutil import Clock, to_ms
from agentch.voice_embedding import (
    EmbeddingBackend,
    SpanEmbedding,
    VoiceEmbeddingError,
    embed_wav_span,
    require_backend_spec,
)
from agentch.voice_match_preview import SpanQuality
from agentch.voice_screen import TurnDetector, screen_span
from agentch.wav_block_commitments import BlockCommitmentError, read_committed_span
from agentch.wav_span import SAMPLE_RATE, WavSpan

SUCCEEDED = "succeeded"
# Fixed, non-identifying outcome codes, in the order the steps above can produce them.
FAILURE_CODES = (
    "feature_disabled",        # the setting is off; nothing was read
    "invalid_backend",         # the backend exposes no valid ExtractorSpec; nothing was read
    "intent_not_found",        # no intent with this exact id
    "intent_not_usable",       # ended, expired, no longer eligible, or its bound facts changed
    "source_not_canonical",    # the chunk or file row is not the exact retained chunk of this intent
    "source_size_mismatch",    # stored or on-disk size differs from the documented chunk size
    "source_unattested",       # no live writer-issued block commitments for this chunk (never backfilled)
    "commitments_invalid",     # stored commitments are malformed or do not name exactly the grant's source
    "source_unavailable",      # missing, linked, not a regular file, or unreadable
    "source_layout_mismatch",  # the WAV is not the canonical layout or not the chunk's sample count
    "source_content_mismatch",  # an overlapped block differs from its commitment (e.g. a same-size substitute)
    "extraction_refused",      # silence, a backend failure or an invalid vector
    "source_changed",          # the file was replaced, removed or modified during the probe
    "authorization_changed",   # the intent or its source rows changed, ended or expired during the probe
)

_REQUIRED_OPEN_FLAGS = ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK")
# Exact integer timeline mapping needs a whole number of samples per millisecond (16 at 16 kHz).
if SAMPLE_RATE % 1000:
    raise RuntimeError("voice reference probe needs a sample rate that is a whole number of samples per ms")


@dataclass(frozen=True)
class ProbeResult:
    """Only whether the probe succeeded and why not. Never a vector, samples, path, id or timing."""

    succeeded: bool
    code: str


class _Refused(Exception):
    """Internal: ends the probe with one fixed code."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class _Binding:
    """Everything the probe read in one snapshot; compared whole before and after the extraction."""

    # The rows that authorize this read: the intent row here, the query facts in agentch.voice_query_span.
    authority: tuple[tuple[str, Any], ...] = field(repr=False)
    source: tuple[tuple[str, Any], ...] = field(repr=False)
    path_parts: tuple[str, ...] = field(repr=False)
    byte_size: int
    chunk_samples: int
    local_start_ms: int  # span offsets on the chunk file's own timeline
    local_end_ms: int
    # Compared whole (digests included) before and after the extraction; kept out of repr so that no digest,
    # context or path can reach a log through this object.
    commitments: StoredChunkCommitments = field(repr=False)


@dataclass(frozen=True)
class _FileIdentity:
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int
    mode: int
    links: int

    @classmethod
    def of(cls, info: os.stat_result) -> _FileIdentity:
        return cls(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode,
                   info.st_nlink)


@dataclass(frozen=True)
class DerivedReferenceEmbedding:
    """A vector derived under every probe check, plus the intent facts it was derived for.

    Returned only by :func:`derive_reference_embedding`, whose one caller is the enrollment library
    (``agentch.voice_reference_enrollment``). The vector stays out of repr; nothing here is persisted.
    """

    person_id: str
    recording_id: str
    audio_deadline_ms: int  # the intent's audio_expires_at_ms
    embedding: SpanEmbedding = field(repr=False)


def probe_reference_extraction(
    conn: sqlite3.Connection, settings: Settings, intent_id: str, backend: EmbeddingBackend, *, clock: Clock,
) -> ProbeResult:
    """Runs the steps in the module docstring. Read-only; must not be called inside a transaction.

    ``clock`` is read once before and once after the extraction, so an intent that expires while the backend
    runs is refused. Returns a ProbeResult for every refusal; only database errors and BaseException (for
    example KeyboardInterrupt) propagate.
    """
    try:
        _, embedding = _derive(conn, settings, intent_id, backend, clock)
    except _Refused as refused:
        return ProbeResult(succeeded=False, code=refused.code)
    del embedding  # only "could it be computed" leaves this function
    return ProbeResult(succeeded=True, code=SUCCEEDED)


def derive_reference_embedding(
    conn: sqlite3.Connection, settings: Settings, intent_id: str, backend: EmbeddingBackend, *, clock: Clock,
) -> tuple[ProbeResult, DerivedReferenceEmbedding | None]:
    """The same steps as :func:`probe_reference_extraction`, but the verified vector is returned on success.

    Only for the enrollment library, which seals the vector into the encrypted store in the same operation. The
    vector is returned only after the file identity and the second snapshot (steps 10 and 11) passed; on any
    refusal the second element is None. Read-only; must not be called inside a transaction.
    """
    try:
        binding, embedding = _derive(conn, settings, intent_id, backend, clock)
    except _Refused as refused:
        return ProbeResult(succeeded=False, code=refused.code), None
    intent = dict(binding.authority)
    derived = DerivedReferenceEmbedding(person_id=intent["person_id"], recording_id=intent["recording_id"],
                                        audio_deadline_ms=intent["audio_expires_at_ms"], embedding=embedding)
    return ProbeResult(succeeded=True, code=SUCCEEDED), derived


def _derive(conn: sqlite3.Connection, settings: Settings, intent_id: str, backend: EmbeddingBackend,
            clock: Clock) -> tuple[_Binding, SpanEmbedding]:
    """Runs every probe step and returns the binding and the vector only if all of them passed."""
    if settings.voice_reference_intents_enabled is not True:
        raise _Refused("feature_disabled")
    try:
        require_backend_spec(backend)
    except VoiceEmbeddingError:
        raise _Refused("invalid_backend") from None
    if not isinstance(intent_id, str) or not re.fullmatch(intents.INTENT_ID_PATTERN, intent_id):
        raise _Refused("intent_not_found")
    _require_platform_support()

    with read_snapshot(conn):
        binding = _load_binding(conn, intent_id, now_ms=to_ms(clock()))
    embedding = _embed_bound_span(settings.audio_dir, binding, backend)

    try:
        with read_snapshot(conn):
            after = _load_binding(conn, intent_id, now_ms=to_ms(clock()))
    except _Refused:
        raise _Refused("authorization_changed") from None
    if after != binding:
        raise _Refused("authorization_changed")
    return binding, embedding


def _require_platform_support() -> None:
    if any(not hasattr(os, flag) for flag in _REQUIRED_OPEN_FLAGS) or os.open not in os.supports_dir_fd:
        raise _Refused("source_unavailable")  # this platform cannot open beneath a directory without links


def _embed_bound_span(root: os.PathLike[str] | str, binding: _Binding, backend: EmbeddingBackend, *,
                      detector: TurnDetector | None = None) -> SpanEmbedding:
    """Steps 5 to 7 up to the file identity check: opens, verifies, embeds and re-checks the bound chunk file.

    Runs with no database transaction open. The caller re-reads its binding afterwards in a new snapshot.
    """
    fd = _open_beneath(root, binding.path_parts)
    try:
        opened = _FileIdentity.of(os.fstat(fd))
        if not stat.S_ISREG(opened.mode) or opened.links != 1:
            raise _Refused("source_unavailable")
        if opened.size != binding.byte_size:
            raise _Refused("source_size_mismatch")
        pcm = _read_verified_span(fd, binding)

        span_ms = binding.local_end_ms - binding.local_start_ms
        if detector is None:
            # Only the original operator-selected spans rely on an explicit clean-span assertion.
            quality = SpanQuality(speech_ms=span_ms, overlap=False, noisy=False)
        else:
            decision = screen_span(PcmAudio(pcm.samples, pcm.sample_rate), detector)
            if decision.quality is None:
                if decision.code in {"detector_failed", "invalid_turns", "invalid_audio"}:
                    raise _Refused("screen_unavailable")
                raise _Refused("query_not_eligible")
            quality = decision.quality
        try:
            embedding = embed_wav_span(pcm, binding.local_start_ms, binding.local_end_ms, quality, backend)
        except VoiceEmbeddingError:
            raise _Refused("extraction_refused") from None
        finally:
            del pcm

        _require_same_file(fd, root, binding.path_parts, opened)
    finally:
        os.close(fd)
    return embedding


# read_committed_span error code -> probe code. Any other code (an invalid span request, a file of another length
# or a non-canonical header) is a layout refusal.
_READ_REFUSALS = {
    "content_mismatch": "source_content_mismatch",
    "source_unavailable": "source_unavailable",
    "malformed_commitments": "commitments_invalid",
}


def _read_verified_span(fd: int, binding: _Binding) -> WavSpan:
    """The span's samples, cut from blocks of this same descriptor that matched the writer's commitments."""
    stored = binding.commitments
    try:
        pcm = read_committed_span(
            fd, stored.commitments, expected_samples=stored.expected_samples, context=stored.context_bytes,
            start_ms=binding.local_start_ms, end_ms=binding.local_end_ms,
        )
    except BlockCommitmentError as exc:
        raise _Refused(_READ_REFUSALS.get(exc.code, "source_layout_mismatch")) from None
    if pcm.source_samples != binding.chunk_samples:
        raise _Refused("source_layout_mismatch")
    return pcm


# --- database binding ------------------------------------------------------------------------------------------


def _load_binding(conn: sqlite3.Connection, intent_id: str, *, now_ms: int) -> _Binding:
    """Reads and checks the intent and its chunk source. Run inside one read snapshot."""
    row = intents.get(conn, intent_id)
    if row is None:
        raise _Refused("intent_not_found")
    if not intents.fresh_check(conn, row, now_ms=now_ms)["usable"]:
        raise _Refused("intent_not_usable")
    return _load_chunk_source(
        conn, authority=tuple(sorted(dict(row).items())), recording_id=row["recording_id"],
        chunk_id=row["chunk_id"], chunk_audio_file_id=row["chunk_audio_file_id"],
        audio_expires_at_ms=row["audio_expires_at_ms"], span_start_ms=row["start_cs"] * intents.MS_PER_CS,
        span_end_ms=row["end_cs"] * intents.MS_PER_CS, now_ms=now_ms,
    )


def _load_chunk_source(
    conn: sqlite3.Connection, *, authority: tuple[tuple[str, Any], ...], recording_id: str, chunk_id: int,
    chunk_audio_file_id: int, audio_expires_at_ms: int, span_start_ms: int, span_end_ms: int, now_ms: int,
) -> _Binding:
    """Steps 2 to 4 for one already authorized span: the retained, canonical, attested chunk that holds it.

    The caller has checked its own authority (an intent, or a query slot) in the same read snapshot and passes
    those rows as ``authority`` so that the whole binding is compared before and after the extraction.
    """
    source = conn.execute(
        """SELECT c.id AS chunk_id, c.recording_id AS chunk_recording_id, c.chunk_index, c.start_ms, c.end_ms,
                  c.audio_file_id, f.id AS file_id, f.recording_id AS file_recording_id, f.kind, f.relative_path,
                  f.byte_size, f.expires_at_ms, f.deleted_at_ms, j.lease_generation
           FROM chunks AS c JOIN audio_files AS f ON f.id = c.audio_file_id
                LEFT JOIN jobs AS j ON j.recording_id = c.recording_id
           WHERE c.id = ?""",
        (chunk_id,),
    ).fetchone()
    if (
        source is None
        or source["chunk_recording_id"] != recording_id
        or source["file_recording_id"] != recording_id
        or source["file_id"] != chunk_audio_file_id
        or source["kind"] != "chunk"
        or source["deleted_at_ms"] is not None
        or source["expires_at_ms"] != audio_expires_at_ms
        or source["lease_generation"] is None
    ):
        raise _Refused("source_not_canonical")

    if not source["start_ms"] <= span_start_ms < span_end_ms <= source["end_ms"]:
        raise _Refused("source_not_canonical")  # never clamped into the chunk
    relative_path = source["relative_path"]
    if not is_canonical_chunk_path(relative_path, recording_id, source["chunk_index"], source["lease_generation"]):
        raise _Refused("source_not_canonical")

    chunk_samples = ms_to_sample(source["end_ms"], SAMPLE_RATE) - ms_to_sample(source["start_ms"], SAMPLE_RATE)
    if source["byte_size"] != WAV_HEADER_BYTES + BYTES_PER_SAMPLE * chunk_samples:
        raise _Refused("source_size_mismatch")
    commitments = _load_attestation(conn, source, recording_id, chunk_samples, now_ms=now_ms)
    return _Binding(
        authority=authority,
        source=tuple(sorted(dict(source).items())),
        path_parts=tuple(relative_path.split("/")),
        byte_size=source["byte_size"],
        chunk_samples=chunk_samples,
        local_start_ms=span_start_ms - source["start_ms"],
        local_end_ms=span_end_ms - source["start_ms"],
        commitments=commitments,
    )


def _load_attestation(
    conn: sqlite3.Connection, source: sqlite3.Row, recording_id: str, chunk_samples: int, *, now_ms: int,
) -> StoredChunkCommitments:
    """The writer-issued commitments of exactly the grant's source. Run in the snapshot that checked the intent."""
    try:
        stored = load_chunk_commitments(conn, source["chunk_id"], now_ms=now_ms)
    except BlockCommitmentError:
        raise _Refused("commitments_invalid") from None
    if stored is None:
        raise _Refused("source_unattested")
    context = stored.context
    names_grant_source = (
        stored.chunk_id == source["chunk_id"]
        and stored.audio_file_id == source["file_id"]
        and context.recording_id == recording_id
        and context.chunk_index == source["chunk_index"]
        and (context.start_ms, context.end_ms) == (source["start_ms"], source["end_ms"])
        and context.relative_path == source["relative_path"]
        and context.lease_generation <= source["lease_generation"]
        and stored.expected_samples == chunk_samples
    )
    if not names_grant_source:
        raise _Refused("commitments_invalid")
    return stored


_RECORDING_ID = re.compile(r"rec_[0-9a-f]{32}")
_GENERATION_DIGITS = re.compile(r"0|[1-9][0-9]{0,18}")


def is_canonical_chunk_path(relative_path: str, recording_id: str, chunk_index: int, lease_generation: int) -> bool:
    """True only if ``relative_path`` is one of the two layouts the worker writes for this recording's chunk.

    * in-memory worker: ``chunks/<recording_id>/<index:04d>.wav`` (AudioStore.chunk_relpath);
    * streaming worker: ``chunks/<recording_id>/generation-<n>/<index:04d>.wav``
      (AudioStore.generation_chunk_relpath), where ``n`` has no leading zeros and does not exceed the job's
      ``lease_generation``, the last generation any worker could have claimed.

    Any other path, including one that names another recording or chunk index, is False.
    """
    if not _RECORDING_ID.fullmatch(recording_id) or chunk_index < 0 or lease_generation < 0:
        return False
    if relative_path == AudioStore.chunk_relpath(recording_id, chunk_index):
        return True
    prefix = f"chunks/{recording_id}/generation-"
    suffix = f"/{chunk_index:04d}.wav"
    if not (relative_path.startswith(prefix) and relative_path.endswith(suffix)):
        return False
    digits = relative_path[len(prefix):len(relative_path) - len(suffix)]
    if not _GENERATION_DIGITS.fullmatch(digits) or int(digits) > lease_generation:
        return False
    return relative_path == AudioStore.generation_chunk_relpath(recording_id, int(digits), chunk_index)


# --- filesystem ------------------------------------------------------------------------------------------------


def _open_beneath(root: os.PathLike[str] | str, parts: tuple[str, ...]) -> int:
    """Opens ``root/parts...`` read-only, one component at a time, never following a link below ``root``.

    The audio root itself may be a link the operator placed (as in AudioStore). Each directory component is
    opened with O_DIRECTORY | O_NOFOLLOW relative to the previous descriptor, and the file with O_NOFOLLOW |
    O_NONBLOCK (a FIFO cannot block the probe). Returns the file descriptor; the caller closes it.
    """
    if len(parts) < 2 or any(part in ("", ".", "..") or "\\" in part or "\x00" in part for part in parts):
        raise _Refused("source_not_canonical")
    try:
        dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        raise _Refused("source_unavailable") from None
    try:
        for part in parts[:-1]:
            try:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
            except OSError:
                raise _Refused("source_unavailable") from None
            os.close(dir_fd)
            dir_fd = next_fd
        try:
            return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
        except OSError:
            raise _Refused("source_unavailable") from None
    finally:
        os.close(dir_fd)


def _require_same_file(fd: int, root: os.PathLike[str] | str, parts: tuple[str, ...], opened: _FileIdentity) -> None:
    """The held descriptor is unchanged, and the path still names that same file."""
    try:
        if _FileIdentity.of(os.fstat(fd)) != opened:
            raise _Refused("source_changed")
    except OSError:
        raise _Refused("source_changed") from None
    try:
        again = _open_beneath(root, parts)
    except _Refused:
        raise _Refused("source_changed") from None
    try:
        if _FileIdentity.of(os.fstat(again)) != opened:
            raise _Refused("source_changed")
    except OSError:
        raise _Refused("source_changed") from None
    finally:
        os.close(again)
