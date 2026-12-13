"""Bounded, writer-attested embedding of one span under ONE exact chunk-local provider speaker hint (Issue #66).

Only the default-off operator pilot (``agentch voice-reference-pilot chunk-hint-candidate``, see
``agentch.voice_reference_pilot``) calls this module. It adds no setting, route, schema or default, writes nothing
and never links, names or relabels a speaker.

What a chunk-local hint is
--------------------------
The opt-in ``gpt-4o-transcribe-diarize`` mode stores, per transcript segment, the provider's speaker grouping as an
ordinal (1, 2, ...) by first appearance in that ONE chunk's response (``segment_chunk_speakers``, schema 16,
docs/cloud-speaker-hints.md). Ordinal 1 of chunk 0 and ordinal 1 of chunk 1 are unrelated: the provider labels each
request independently, so equal labels, equal ordinals or equal first-speaker order across chunks say nothing about
identity. This module therefore addresses a hint only by the exact triple (recording, chunk index, ordinal) and
embeds ONE span of ONE segment carrying it. It never groups segments, never looks at another chunk's hints, and
never reads or compares segment text: the provider reports the speaker grouping and the words separately, and only
the grouping (with the segment's times) selects the audio.

Checks, in one read snapshot of the main database at one clock reading:

1. ``AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED`` must be on and the backend must expose a valid extractor.
2. The recording exists, is transcribed, its job finished, its transcript is not erased, and its audio is neither
   purged nor past its deadline (the same check as ``agentch.voice_query_span``).
3. The chunk ``(recording, chunk_index)`` exists and is transcribed.
4. The chunk has at least one hint with this ordinal from the diarized provider. Exactly one segment of this chunk
   that carries this ordinal contains the whole span; the hint row and the segment agree on recording and chunk.
   No other segment (attributed, unattributed or of another chunk), and no erased segment, overlaps the span. The
   provider leaves overlapping speech unattributed, and an unattributed neighbour that overlaps the span refuses
   here too. The span length lies within the extractor bounds (3-15 s); this is checked on input.
5. The chunk is the retained, canonical, writer-attested chunk, checked with the function the intent probe uses
   (``agentch.voice_reference_probe._load_chunk_source``); a span outside the chunk's attested bounds refuses.

The file is then read and embedded through the probe's verified path. Afterwards every check runs again in a new
snapshot with a new clock reading. Any difference refuses with ``authorization_changed``: an erased or added hint
or segment, a speaker assignment, a text revision, a transcript erasure (all of them move the recording's
``transcript_mutations`` counter), or a changed chunk, file or attestation.

Limitations: as in the probe, the span quality is asserted as ``SpanQuality(speech_ms=span length, overlap=False,
noisy=False)``. The provider's grouping is unverified evidence and no local detector proves a single clean speaker.
The candidate that results is a proposal for a human to check, never a link.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from agentch import voice_reference_intents as intents
from agentch.config import Settings
from agentch.db import CHUNK_SPEAKER_SOURCE_OPENAI, read_snapshot
from agentch.timeutil import Clock, to_ms
from agentch.voice_embedding import EmbeddingBackend, SpanEmbedding, VoiceEmbeddingError, require_backend_spec
from agentch.voice_query_span import load_ready_recording, span_overlapped
from agentch.voice_reference_eligibility import RECORDING_ID_PATTERN
from agentch.voice_reference_probe import (
    _Binding,
    _embed_bound_span,
    _load_chunk_source,
    _Refused,
    _require_platform_support,
)
from agentch.voice_speaker_candidate import MAX_HINT_CHUNK_INDEX, MAX_HINT_ORDINAL

SUCCEEDED = "succeeded"
# Codes this module adds; every other refusal code is one of voice_query_span's or the probe's source codes.
CHUNK_HINT_CODES = (
    "chunk_not_found",           # the recording has no transcribed chunk with this index
    "hint_not_found",            # the chunk has no hint with this ordinal from the diarized provider
    "span_not_in_hint_segment",  # no segment carrying this hint contains the whole span
    "hint_segment_ambiguous",    # more than one segment carrying this hint contains the span
    "span_overlapped",           # another (or an erased) segment overlaps the span
)

_RECORDING_ID = re.compile(RECORDING_ID_PATTERN)


class ChunkHintInputError(ValueError):
    """The query is malformed. Messages name fields and bounds, never values."""


@dataclass(frozen=True)
class ChunkHintSpan:
    """One span under one exact chunk-local hint. Offsets are centiseconds on the recording timeline.

    ``chunk_index`` and ``ordinal`` are the two numbers of the hint key ``c<chunk_index>-s<ordinal>`` shown in read
    views; together with ``recording_id`` they name one provider grouping inside one request, nothing more.
    """

    recording_id: str
    chunk_index: int
    ordinal: int
    start_cs: int
    end_cs: int

    @property
    def hint_key(self) -> str:
        return f"c{self.chunk_index}-s{self.ordinal}"


@dataclass(frozen=True)
class ChunkHintEmbeddingResult:
    """One fixed code; the hinted segment's id and the embedding only when ``code == "succeeded"``."""

    code: str
    segment_id: int | None = None
    embedding: SpanEmbedding | None = field(default=None, repr=False)
    _binding: _Binding | None = field(default=None, repr=False, compare=False)


def check_chunk_hint_span(query: object) -> ChunkHintSpan:
    """Validates the shape of ``query`` and returns it. Raises ChunkHintInputError."""
    if not isinstance(query, ChunkHintSpan):
        raise ChunkHintInputError("query must be a ChunkHintSpan")
    if not isinstance(query.recording_id, str) or not _RECORDING_ID.fullmatch(query.recording_id):
        raise ChunkHintInputError(f"recording_id must match {RECORDING_ID_PATTERN}")
    bounds = {"chunk_index": (0, MAX_HINT_CHUNK_INDEX), "ordinal": (1, MAX_HINT_ORDINAL),
              "start_cs": (0, intents.MAX_OFFSET_CS), "end_cs": (0, intents.MAX_OFFSET_CS)}
    for name, (low, high) in bounds.items():
        value = getattr(query, name)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ChunkHintInputError(f"{name} must be an integer in [{low}, {high}]")
    if not intents.MIN_SPAN_CS <= query.end_cs - query.start_cs <= intents.MAX_SPAN_CS:
        raise ChunkHintInputError(
            f"the span must be {intents.MIN_SPAN_CS} to {intents.MAX_SPAN_CS} centiseconds long")
    return query


def derive_chunk_hint_embedding(
    conn: sqlite3.Connection, settings: Settings, query: ChunkHintSpan, backend: EmbeddingBackend, *, clock: Clock,
) -> ChunkHintEmbeddingResult:
    """Runs the checks in the module docstring. Read-only; ``conn`` must be outside a transaction.

    Malformed input raises ChunkHintInputError before anything is read. Database errors propagate.
    """
    check_chunk_hint_span(query)
    if conn.in_transaction:
        raise ValueError("the chunk hint span requires a connection outside a transaction")
    try:
        segment_id, embedding, binding = _derive(conn, settings, query, backend, clock)
    except _Refused as refused:
        return ChunkHintEmbeddingResult(code=refused.code)
    return ChunkHintEmbeddingResult(code=SUCCEEDED, segment_id=segment_id, embedding=embedding, _binding=binding)


def chunk_hint_binding_is_current(
    conn: sqlite3.Connection, query: ChunkHintSpan, result: ChunkHintEmbeddingResult, *, clock: Clock,
) -> bool:
    """Recheck the exact queried span after reference matching, without rereading or embedding audio."""
    if result.code != SUCCEEDED or result._binding is None:
        return False
    try:
        with read_snapshot(conn):
            return _load_hint_binding(conn, query, now_ms=to_ms(clock())) == (result.segment_id, result._binding)
    except _Refused:
        return False


def _derive(conn: sqlite3.Connection, settings: Settings, query: ChunkHintSpan, backend: EmbeddingBackend,
            clock: Clock) -> tuple[int, SpanEmbedding, _Binding]:
    if settings.voice_reference_intents_enabled is not True:
        raise _Refused("feature_disabled")
    try:
        require_backend_spec(backend)
    except VoiceEmbeddingError:
        raise _Refused("invalid_backend") from None
    _require_platform_support()

    with read_snapshot(conn):
        before = _load_hint_binding(conn, query, now_ms=to_ms(clock()))
    embedding = _embed_bound_span(settings.audio_dir, before[1], backend)
    try:
        with read_snapshot(conn):
            after = _load_hint_binding(conn, query, now_ms=to_ms(clock()))
    except _Refused:
        raise _Refused("authorization_changed") from None
    if after != before:
        raise _Refused("authorization_changed")
    return before[0], embedding, before[1]


def _load_hint_binding(conn: sqlite3.Connection, query: ChunkHintSpan, *, now_ms: int) -> tuple[int, _Binding]:
    """Checks 2 to 5 for ``query``. Run inside one read snapshot."""
    rid = query.recording_id
    recording, job = load_ready_recording(conn, rid, now_ms=now_ms)

    chunk = conn.execute(
        "SELECT id, chunk_index, start_ms, end_ms, audio_file_id, status FROM chunks WHERE recording_id = ? "
        "AND chunk_index = ?",
        (rid, query.chunk_index),
    ).fetchone()
    if chunk is None or chunk["status"] != "transcribed":
        raise _Refused("chunk_not_found")

    hint_exists = conn.execute(
        """SELECT 1 FROM segment_chunk_speakers WHERE recording_id = ? AND chunk_id = ? AND ordinal = ? AND source = ?
           LIMIT 1""",
        (rid, chunk["id"], query.ordinal, CHUNK_SPEAKER_SOURCE_OPENAI),
    ).fetchone() is not None
    if not hint_exists:
        raise _Refused("hint_not_found")

    start_ms, end_ms = query.start_cs * intents.MS_PER_CS, query.end_cs * intents.MS_PER_CS
    # The hint row's own recording and chunk must equal the segment's (the insert trigger enforces it; it is
    # re-checked here so the query never trusts a row it cannot tie to this chunk).
    segments = conn.execute(
        """SELECT s.id, s.recording_id, s.chunk_id, s.start_ms, s.end_ms, s.speaker_label,
                  k.segment_id AS hint_segment_id, k.recording_id AS hint_recording_id, k.chunk_id AS hint_chunk_id,
                  k.ordinal, k.source
           FROM segment_chunk_speakers AS k JOIN segments AS s ON s.id = k.segment_id
           WHERE k.recording_id = ?1 AND k.chunk_id = ?2 AND k.ordinal = ?3 AND k.source = ?4
                 AND s.recording_id = ?1 AND s.chunk_id = ?2 AND s.start_ms <= ?5 AND s.end_ms >= ?6
           LIMIT 2""",
        (rid, chunk["id"], query.ordinal, CHUNK_SPEAKER_SOURCE_OPENAI, start_ms, end_ms),
    ).fetchall()
    if not segments:
        raise _Refused("span_not_in_hint_segment")
    if len(segments) > 1:
        raise _Refused("hint_segment_ambiguous")
    segment = segments[0]
    if span_overlapped(conn, rid, segment_id=segment["id"], start_ms=start_ms, end_ms=end_ms):
        raise _Refused("span_overlapped")

    authority: tuple[tuple[str, Any], ...] = (
        ("recording", tuple(recording)),
        ("job", tuple(job)),
        ("chunk", tuple(chunk)),
        # The segment's times, its recording-level label (only compared, never used) and the immutable hint row.
        ("hinted_segment", tuple(segment)),
        # Grows on every transcript change of the recording (revision, speaker change, hint or segment erasure).
        ("transcript_mutations", intents._mutation_counter(conn, rid)),
    )
    binding = _load_chunk_source(
        conn, authority=authority, recording_id=rid, chunk_id=chunk["id"],
        chunk_audio_file_id=chunk["audio_file_id"], audio_expires_at_ms=recording["audio_expires_at_ms"],
        span_start_ms=start_ms, span_end_ms=end_ms, now_ms=now_ms,
    )
    return segment["id"], binding
