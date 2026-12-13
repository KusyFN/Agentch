"""Bounded, writer-attested embedding of one operator-chosen query span of a diarized slot (Issue #66).

Only the default-off operator pilot (``agentch voice-reference-pilot candidate``, see
``agentch.voice_reference_pilot``) calls this module. It adds no setting, route, schema or default, writes nothing
and never links, names or relabels a speaker.

:func:`derive_query_embedding` embeds ONE span ``[start_cs, end_cs)`` of ONE recording that the operator names
together with the slot letter it belongs to. The result is the query side of
:func:`agentch.voice_speaker_candidate.propose_speaker_candidate`; it is never stored.

Checks, in one read snapshot of the main database at one clock reading:

1. ``AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED`` must be on and the backend must expose a valid extractor.
2. The recording exists, is transcribed, its job finished, its transcript is not erased, and its audio is neither
   purged nor past its deadline.
3. The slot (recording, label) exists. Exactly one transcript segment attributed to that label contains the whole
   span, and no other segment, and no erased segment, overlaps the span. An erased segment of unknown extent
   refuses. The span length lies within the extractor bounds (3-15 s); this is checked on input.
4. The chunk that holds the segment is the retained, canonical, writer-attested chunk, checked with the same
   function the intent probe uses (``agentch.voice_reference_probe._load_chunk_source``).

The file is then read and embedded through the probe's verified path (block commitments, ``O_NOFOLLOW`` walk, file
identity re-check). Afterwards every check runs again in a new snapshot with a new clock reading, and any difference
refuses with ``authorization_changed``.

Limitation: as in the probe, the span quality is asserted as ``SpanQuality(speech_ms=span length, overlap=False,
noisy=False)``. The transcript rules out overlapping segments, but no detector proves a single clean speaker. The
candidate that results is a proposal for a human to check, never a link.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from agentch import voice_reference_intents as intents
from agentch.config import Settings
from agentch.db import read_snapshot
from agentch.timeutil import Clock, to_ms
from agentch.voice_embedding import EmbeddingBackend, SpanEmbedding, VoiceEmbeddingError, require_backend_spec
from agentch.voice_reference_eligibility import RECORDING_ID_PATTERN
from agentch.voice_reference_probe import (
    _Binding,
    _embed_bound_span,
    _load_chunk_source,
    _Refused,
    _require_platform_support,
)
from agentch.voice_speaker_candidate import SLOT_LABEL_PATTERN

SUCCEEDED = "succeeded"
# Codes this module adds; every other refusal code is one of the probe's source codes.
QUERY_CODES = (
    "feature_disabled",          # the setting is off; nothing was read
    "invalid_backend",           # the backend exposes no valid ExtractorSpec
    "recording_not_found",       # no recording with this id
    "recording_not_ready",       # not transcribed, job not finished, or transcript erased
    "audio_expired",             # audio purged or past its deadline
    "slot_not_found",            # the recording has no slot with this label
    "span_not_in_slot_segment",  # no single segment of this label contains the whole span
    "span_overlapped",           # another (or an erased) segment overlaps the span
    "authorization_changed",     # any checked row changed, ended or expired while the span was embedded
)

_RECORDING_ID = re.compile(RECORDING_ID_PATTERN)
_SLOT_LABEL = re.compile(SLOT_LABEL_PATTERN)


class QuerySpanInputError(ValueError):
    """The query is malformed. Messages name fields and bounds, never values."""


@dataclass(frozen=True)
class QuerySpan:
    """The span an operator asks to compare. Offsets are centiseconds on the recording timeline."""

    recording_id: str
    label: str
    start_cs: int
    end_cs: int


@dataclass(frozen=True)
class QueryEmbeddingResult:
    """One fixed code; the slot's speaker id and the embedding only when ``code == "succeeded"``."""

    code: str
    speaker_id: str | None = None
    embedding: SpanEmbedding | None = field(default=None, repr=False)


def check_query_span(query: object) -> QuerySpan:
    """Validates the shape of ``query`` and returns it. Raises QuerySpanInputError."""
    if not isinstance(query, QuerySpan):
        raise QuerySpanInputError("query must be a QuerySpan")
    if not isinstance(query.recording_id, str) or not _RECORDING_ID.fullmatch(query.recording_id):
        raise QuerySpanInputError(f"recording_id must match {RECORDING_ID_PATTERN}")
    if not isinstance(query.label, str) or not _SLOT_LABEL.fullmatch(query.label):
        raise QuerySpanInputError(f"label must match {SLOT_LABEL_PATTERN}")
    for name in ("start_cs", "end_cs"):
        value = getattr(query, name)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= intents.MAX_OFFSET_CS:
            raise QuerySpanInputError(f"{name} must be an integer in [0, {intents.MAX_OFFSET_CS}]")
    if not intents.MIN_SPAN_CS <= query.end_cs - query.start_cs <= intents.MAX_SPAN_CS:
        raise QuerySpanInputError(
            f"the span must be {intents.MIN_SPAN_CS} to {intents.MAX_SPAN_CS} centiseconds long")
    return query


def derive_query_embedding(
    conn: sqlite3.Connection, settings: Settings, query: QuerySpan, backend: EmbeddingBackend, *, clock: Clock,
) -> QueryEmbeddingResult:
    """Runs the checks in the module docstring. Read-only; ``conn`` must be outside a transaction.

    Malformed input raises QuerySpanInputError before anything is read. Database errors propagate.
    """
    check_query_span(query)
    if conn.in_transaction:
        raise ValueError("the query span requires a connection outside a transaction")
    try:
        speaker_id, embedding = _derive(conn, settings, query, backend, clock)
    except _Refused as refused:
        return QueryEmbeddingResult(code=refused.code)
    return QueryEmbeddingResult(code=SUCCEEDED, speaker_id=speaker_id, embedding=embedding)


def _derive(conn: sqlite3.Connection, settings: Settings, query: QuerySpan, backend: EmbeddingBackend,
            clock: Clock) -> tuple[str, SpanEmbedding]:
    if settings.voice_reference_intents_enabled is not True:
        raise _Refused("feature_disabled")
    try:
        require_backend_spec(backend)
    except VoiceEmbeddingError:
        raise _Refused("invalid_backend") from None
    _require_platform_support()

    with read_snapshot(conn):
        speaker_id, binding = _load_query_binding(conn, query, now_ms=to_ms(clock()))
    embedding = _embed_bound_span(settings.audio_dir, binding, backend)
    try:
        with read_snapshot(conn):
            after = _load_query_binding(conn, query, now_ms=to_ms(clock()))
    except _Refused:
        raise _Refused("authorization_changed") from None
    if after != (speaker_id, binding):
        raise _Refused("authorization_changed")
    return speaker_id, embedding


def _load_query_binding(conn: sqlite3.Connection, query: QuerySpan, *, now_ms: int) -> tuple[str, _Binding]:
    """Checks 2 to 4 for ``query``. Run inside one read snapshot."""
    rid = query.recording_id
    recording, job = load_ready_recording(conn, rid, now_ms=now_ms)

    slot =conn.execute("SELECT speaker_id FROM recording_speakers WHERE recording_id = ? AND label = ?",
                        (rid, query.label)).fetchone()
    if slot is None:
        raise _Refused("slot_not_found")

    start_ms, end_ms = query.start_cs * intents.MS_PER_CS, query.end_cs * intents.MS_PER_CS
    segments = conn.execute(
        """SELECT s.id, s.chunk_id, s.start_ms, s.end_ms, s.speaker_label, c.audio_file_id
           FROM segments AS s JOIN chunks AS c ON c.id = s.chunk_id AND c.recording_id = s.recording_id
           WHERE s.recording_id = ? AND s.speaker_label = ? AND s.start_ms <= ? AND s.end_ms >= ? LIMIT 2""",
        (rid, query.label, start_ms, end_ms),
    ).fetchall()
    if len(segments) != 1:
        raise _Refused("span_not_in_slot_segment")
    segment = segments[0]
    if span_overlapped(conn, rid, segment_id=segment["id"], start_ms=start_ms, end_ms=end_ms):
        raise _Refused("span_overlapped")

    authority: tuple[tuple[str, Any], ...] = (
        ("recording", tuple(recording)),
        ("job", tuple(job)),
        ("speaker_id", slot["speaker_id"]),
        ("segment", tuple(segment)),
        # Grows on every transcript change of the recording (revision, speaker change, erasure).
        ("transcript_mutations", intents._mutation_counter(conn, rid)),
    )
    binding = _load_chunk_source(
        conn, authority=authority, recording_id=rid, chunk_id=segment["chunk_id"],
        chunk_audio_file_id=segment["audio_file_id"], audio_expires_at_ms=recording["audio_expires_at_ms"],
        span_start_ms=start_ms, span_end_ms=end_ms, now_ms=now_ms,
    )
    return slot["speaker_id"], binding


def load_ready_recording(conn: sqlite3.Connection, recording_id: str, *, now_ms: int) -> tuple[sqlite3.Row, sqlite3.Row]:
    """Check 2: the recording and job rows of a finished, unerased transcript whose audio is still retained.

    Also used by ``agentch.voice_chunk_hint_span``. Run inside the caller's read snapshot. Raises _Refused with
    ``recording_not_found``, ``recording_not_ready`` or ``audio_expired``.
    """
    recording = conn.execute(
        "SELECT id, status, content_sha256, audio_expires_at_ms, audio_purged_at_ms FROM recordings WHERE id = ?",
        (recording_id,),
    ).fetchone()
    if recording is None:
        raise _Refused("recording_not_found")
    job = conn.execute("SELECT status, inflight_chunk_id FROM jobs WHERE recording_id = ?", (recording_id,)).fetchone()
    transcript_erased = conn.execute(
        "SELECT 1 FROM transcript_erasures WHERE recording_id = ?", (recording_id,)).fetchone() is not None
    if (recording["status"] != "transcribed" or job is None or job["status"] != "succeeded"
            or job["inflight_chunk_id"] is not None or transcript_erased):
        raise _Refused("recording_not_ready")
    # The same boundary as intents and retention: audio is expired at the deadline itself.
    if recording["audio_purged_at_ms"] is not None or recording["audio_expires_at_ms"] <= now_ms:
        raise _Refused("audio_expired")
    return recording, job


def span_overlapped(conn: sqlite3.Connection, recording_id: str, *, segment_id: int, start_ms: int,
                    end_ms: int) -> bool:
    """True if a segment other than ``segment_id``, or an erased segment, overlaps ``[start_ms, end_ms)``.

    An erased segment of unknown extent counts as overlapping. Also used by ``agentch.voice_chunk_hint_span``.
    """
    return conn.execute(
        "SELECT 1 FROM segments WHERE recording_id = ? AND id <> ? AND start_ms < ? AND end_ms > ? LIMIT 1",
        (recording_id, segment_id, end_ms, start_ms),
    ).fetchone() is not None or conn.execute(
        """SELECT 1 FROM segment_erasures WHERE recording_id = ? AND (start_ms IS NULL OR end_ms IS NULL
               OR (start_ms < ? AND end_ms > ?)) LIMIT 1""",
        (recording_id, end_ms, start_ms),
    ).fetchone() is not None
