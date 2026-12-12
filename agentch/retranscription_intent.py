"""Admin re-transcription intent for ONE segment (FR-03.4, intent slice; FR-03.4 stays PARTIAL).

An administrator explicitly records that a second transcription of one existing, intact source segment
is wanted. This is a record of a decision only, never an execution: Agentch has no re-transcription path.
Recording an intent enqueues nothing, starts no worker, calls no provider, never opens or reads audio
bytes, writes no audio, and changes no recording, segment, revision, comparison, task, ledger entry or
job. There is no runnable queue, no retry, no result and nothing is ever adopted. ``execution_supported``
and ``executed`` are always False. A recorded intent is not an approval: any future execution would have
to revalidate everything itself (``recheck_required``).

Request (POST, admin scope only): ``Idempotency-Key`` header (KEY_PATTERN, 32-128 chars of base64url /
hex / UUID characters, i.e. a high-entropy client-generated value) plus a body repeating the recording
and segment ids and the strict ``expected_revision`` (the segment's latest revision version the admin
saw; 0 = never revised). Only SHA-256(domain || key) is stored; the raw key is never stored or returned.

One BEGIN IMMEDIATE transaction with one ``now_ms``, sampled only after the write reservation is held
(a request that waited behind another writer is judged at its real check time). Deterministic order,
first failure wins:

1. key conflict: the key hash exists with a different (recording, segment, expected_revision)
   -> 409 idempotency_key_conflict (checked first: it is a client error independent of state).
2. recording missing -> 404 recording_not_found.
3. the read-only preflight (agentch.retranscription_preflight.build, same now_ms) reports any blocker
   -> 409 retranscription_blocked with the blocker list (erasure, expiry at the exact deadline, job,
   provider uncertainty, original metadata/storage). Storage is lstat metadata only, never bytes.
4. segment missing or of another recording -> 404 segment_not_found.
5. revision mismatch -> 409 revision_conflict.
6. segment offsets outside the guard (start >= 0, end > start, end - start <= MAX_SEGMENT_MS,
   end <= recording duration, and inside the parent chunk's recording-timeline span) -> 409
   segment_offsets_unsupported. A segment whose chunk is missing or belongs to another recording is
   segment_not_found (step 4). Then the single live original row must be pinnable (exactly one, byte
   size equal to the recording's) -> otherwise 409 original_evidence_unavailable (fail closed; normally
   already a preflight blocker).
7. key replay (same key, same target): the stored pinned evidence must equal the current evidence,
   else 409 intent_stale; on equality the same intent is returned with changed=False. A replay is
   rechecked in full (steps 2-6) first, so it never hands back an authorization that is no longer true.
8. another intent already exists for this segment revision (any other key) -> 409 intent_exists.
9. insert one immutable row (the database guard repeats the essential checks).

Pinned source evidence (enough for a future exact revalidation; ids, offsets and hashes only): the
segment's revision version, chunk index and recording-timeline offsets, the recording duration, the
original audio_files row id and its recorded byte size, the recording's intake content SHA-256 and the
audio deadline. The content hash is what intake computed; this slice never re-reads or verifies bytes
(``bytes_verified`` is always False).

Rows are inert metadata. They are never updated. They are deleted only with their segment: per-segment
erasure, recording-wide erasure and the offline erasure manifest delete them explicitly (ON DELETE CASCADE
is a backstop) and every insert/delete bumps the recording's transcript_mutations counter, so an earlier
erasure preview goes stale. After expiry, purge, a source correction, a sibling erasure or any evidence
change the row stays but GET reports ``eligible_now: false`` with reasons; nothing is ever marked approved.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import uuid
from dataclasses import astuple, dataclass
from typing import Any

from agentch import queries
from agentch import retranscription_preflight as preflight
from agentch.storage import AudioStore
from agentch.timeutil import iso_from_ms

KIND = "retranscription_intent"
MAX_SEGMENT_MS = 120_000
KEY_PATTERN = r"^[A-Za-z0-9_-]{32,128}$"
_KEY_RE = re.compile(KEY_PATTERN)
_KEY_DOMAIN = b"agentch-retranscription-intent-key-v1\x1f"
NOTICE = (
    "Intent record only. Agentch cannot run a second transcription: nothing was queued, sent, read or "
    "changed, and this record grants no approval. Any future action must check everything again."
)

# Fixed order of GET ineligibility reasons after the preflight blockers.
REASON_SEGMENT_MISSING = "segment_missing"
REASON_SOURCE_REVISED = "source_revised"
REASON_OFFSETS = "segment_offsets_unsupported"
REASON_EVIDENCE_CHANGED = "pinned_evidence_changed"
REASON_ORIGINAL = "original_evidence_unavailable"


class IntentError(Exception):
    def __init__(self, status: int, code: str, message: str, blockers: list[str] | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.blockers = blockers


@dataclass(frozen=True)
class Evidence:
    """Current immutable-source facts of one segment; compared field by field with the pinned row."""

    source_revision_version: int
    chunk_index: int
    start_ms: int
    end_ms: int
    recording_duration_ms: int
    original_audio_file_id: int
    original_byte_size: int
    content_sha256: str
    audio_expires_at_ms: int


@dataclass(frozen=True)
class Recorded:
    row: sqlite3.Row
    changed: bool


def valid_key(key: object) -> bool:
    return isinstance(key, str) and _KEY_RE.fullmatch(key) is not None


def key_hash(key: str) -> str:
    if not valid_key(key):
        raise ValueError("invalid idempotency key")
    return hashlib.sha256(_KEY_DOMAIN + key.encode("ascii")).hexdigest()


def offsets_supported(start_ms: int, end_ms: int, duration_ms: int | None) -> bool:
    return (
        duration_ms is not None and 0 <= start_ms < end_ms <= duration_ms and end_ms - start_ms <= MAX_SEGMENT_MS
    )


def assess(
    conn: sqlite3.Connection, store: AudioStore, recording_id: str, segment_id: int, revision: int, now_ms: int
) -> tuple[list[str], Evidence | None]:
    """Returns (reasons in fixed order, current evidence or None). Reads only; no audio bytes.

    Reasons: 'recording_not_found' alone, or preflight blockers, then segment_missing / source_revised /
    segment_offsets_unsupported. Evidence is returned only when there is no reason at all.
    """
    try:
        report = preflight.build(conn, store, recording_id, now_ms)
    except preflight.RecordingNotFound:
        return ["recording_not_found"], None
    reasons = list(report["blockers"])
    segment = conn.execute(
        """SELECT s.start_ms, s.end_ms, c.chunk_index, c.recording_id AS chunk_recording_id,
                  c.start_ms AS chunk_start_ms, c.end_ms AS chunk_end_ms
           FROM segments AS s LEFT JOIN chunks AS c ON c.id = s.chunk_id WHERE s.id = ? AND s.recording_id = ?""",
        (segment_id, recording_id),
    ).fetchone()
    if segment is None or segment["chunk_recording_id"] != recording_id:
        return [*reasons, REASON_SEGMENT_MISSING], None
    current = queries.latest_revision_version(conn, segment_id)
    if current != revision:
        reasons.append(REASON_SOURCE_REVISED)
    recording = conn.execute(
        "SELECT duration_ms, byte_size, content_sha256, audio_expires_at_ms FROM recordings WHERE id = ?", (recording_id,)
    ).fetchone()
    if not offsets_supported(segment["start_ms"], segment["end_ms"], recording["duration_ms"]) or not (
        segment["chunk_start_ms"] <= segment["start_ms"] and segment["end_ms"] <= segment["chunk_end_ms"]
    ):
        # Also outside its parent chunk: an inconsistent row must never widen a future audio span.
        reasons.append(REASON_OFFSETS)
    if reasons:
        return reasons, None
    original = conn.execute(
        """SELECT id, byte_size FROM audio_files WHERE recording_id = ? AND kind = 'original'
           AND deleted_at_ms IS NULL ORDER BY id LIMIT 2""",
        (recording_id,),
    ).fetchall()
    # Normally implied by an empty preflight blocker list; still fail closed instead of asserting.
    if len(original) != 1 or original[0]["byte_size"] != recording["byte_size"] or not recording["byte_size"]:
        return [REASON_ORIGINAL], None
    return [], Evidence(
        source_revision_version=current, chunk_index=segment["chunk_index"], start_ms=segment["start_ms"],
        end_ms=segment["end_ms"], recording_duration_ms=recording["duration_ms"],
        original_audio_file_id=original[0]["id"], original_byte_size=original[0]["byte_size"],
        content_sha256=recording["content_sha256"], audio_expires_at_ms=recording["audio_expires_at_ms"],
    )


def pinned(row: sqlite3.Row) -> Evidence:
    return Evidence(
        source_revision_version=row["source_revision_version"], chunk_index=row["chunk_index"],
        start_ms=row["start_ms"], end_ms=row["end_ms"], recording_duration_ms=row["recording_duration_ms"],
        original_audio_file_id=row["original_audio_file_id"], original_byte_size=row["original_byte_size"],
        content_sha256=row["content_sha256"], audio_expires_at_ms=row["audio_expires_at_ms"],
    )


def _raise_for(reasons: list[str], expected_revision: int) -> None:
    first = reasons[0]
    if first == "recording_not_found":
        raise IntentError(404, "recording_not_found", "No recording with this id.")
    blockers = [r for r in reasons if r in preflight.BLOCKER_CODES]
    if blockers:
        raise IntentError(
            409, "retranscription_blocked",
            "The retranscription preflight reports blockers; no intent was recorded.", blockers,
        )
    if first == REASON_SEGMENT_MISSING:
        raise IntentError(404, "segment_not_found", "This recording has no segment with that id.")
    if first == REASON_SOURCE_REVISED:
        raise IntentError(
            409, "revision_conflict", f"The segment is not at history version {expected_revision}; read it again."
        )
    if first == REASON_ORIGINAL:
        raise IntentError(409, REASON_ORIGINAL, "The single original audio record could not be pinned; nothing recorded.")
    raise IntentError(
        409, "segment_offsets_unsupported",
        f"Only a segment inside its chunk with 0 <= start < end <= recording duration and at most "
        f"{MAX_SEGMENT_MS} ms is supported.",
    )


def record(
    conn: sqlite3.Connection, store: AudioStore, recording_id: str, segment_id: int, *, expected_revision: int,
    idempotency_key: str, now_ms: int, token_id: int | None,
) -> Recorded:
    """Must run inside db.transaction() (BEGIN IMMEDIATE). Writes at most one intent row and nothing else."""
    if type(expected_revision) is not int or expected_revision < 0:
        raise ValueError("expected_revision must be a non-negative integer")
    digest = key_hash(idempotency_key)
    by_key = conn.execute("SELECT * FROM retranscription_intents WHERE key_sha256 = ?", (digest,)).fetchone()
    if by_key is not None and (by_key["recording_id"], by_key["segment_id"], by_key["source_revision_version"]) != (
        recording_id, segment_id, expected_revision
    ):
        raise IntentError(
            409, "idempotency_key_conflict", "This Idempotency-Key was already used for a different intent request."
        )
    reasons, evidence = assess(conn, store, recording_id, segment_id, expected_revision, now_ms)
    if reasons:
        _raise_for(reasons, expected_revision)
    assert evidence is not None
    if by_key is not None:
        if pinned(by_key) != evidence:
            raise IntentError(
                409, "intent_stale", "The source evidence pinned by this intent changed; it cannot be replayed."
            )
        return Recorded(by_key, False)
    if conn.execute(
        "SELECT 1 FROM retranscription_intents WHERE segment_id = ? AND source_revision_version = ?",
        (segment_id, evidence.source_revision_version),
    ).fetchone() is not None:
        raise IntentError(
            409, "intent_exists", "An intent is already recorded for this segment at this history version."
        )
    intent_id = f"rti_{uuid.uuid4().hex}"
    conn.execute(
        """INSERT INTO retranscription_intents (intent_id, key_sha256, recording_id, segment_id,
               source_revision_version, chunk_index, start_ms, end_ms, recording_duration_ms,
               original_audio_file_id, original_byte_size, content_sha256, audio_expires_at_ms,
               created_at_ms, created_by_token_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (intent_id, digest, recording_id, segment_id, *astuple(evidence), now_ms, token_id),
    )
    row = get(conn, intent_id)
    assert row is not None
    return Recorded(row, True)


def get(conn: sqlite3.Connection, intent_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM retranscription_intents WHERE intent_id = ?", (intent_id,)).fetchone()


def view(conn: sqlite3.Connection, store: AudioStore, row: sqlite3.Row, now_ms: int) -> dict[str, Any]:
    """Recomputed on every read (never persisted). Ids, offsets, hashes and codes only: no text, paths or keys."""
    rid, sid = row["recording_id"], row["segment_id"]
    reasons, evidence = assess(conn, store, rid, sid, row["source_revision_version"], now_ms)
    if not reasons and evidence != pinned(row):
        reasons = [REASON_EVIDENCE_CHANGED]
    return {
        "kind": KIND,
        "intent_id": row["intent_id"],
        "recording_id": rid,
        "segment_id": sid,
        "recorded_at": iso_from_ms(row["created_at_ms"]),
        "pinned_source": {
            "source_revision_version": row["source_revision_version"],
            "chunk_index": row["chunk_index"],
            "start_ms": row["start_ms"],
            "end_ms": row["end_ms"],
            "recording_duration_ms": row["recording_duration_ms"],
            "original_audio_file_id": row["original_audio_file_id"],
            "original_byte_size": row["original_byte_size"],
            "content_sha256_at_intake": row["content_sha256"],
            "bytes_verified": False,
            "audio_expires_at": iso_from_ms(row["audio_expires_at_ms"]),
        },
        "checked_at": iso_from_ms(now_ms),
        "eligible_now": not reasons,
        "ineligible_reasons": reasons,
        "execution_supported": False,
        "executed": False,
        "recheck_required": True,
        "notice": NOTICE,
    }
