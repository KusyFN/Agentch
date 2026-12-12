"""Admin-granted, revocable intents to use one human-confirmed speaker span as a future voice reference.

Schema 18, Issue #66 (a narrow slice; it does not deliver automatic person tagging). An intent records only
that an admin explicitly authorized ONE exact span of ONE segment, spoken by ONE confirmed person in ONE linked
slot, as a possible later enrollment reference. Nothing here extracts, computes, stores or compares a voice
vector, opens or reads audio, names a speaker, links a slot, or is visible to read scope or MCP. The library-only
probe in agentch.voice_reference_probe runs a fresh check before and after a trial extraction and refuses anything
that is not usable; nothing in the service calls it, and no vector is stored.

Lifecycle:

1. preflight (read-only): checks the live database state for the requested person, slot link, recording,
   segment, span and audio retention, and returns blockers or an opaque ``preflight_token``. The token is a
   SHA-256 fingerprint over the request and every fact the intent depends on, plus the recording's
   ``transcript_mutations`` counter (which only grows), so an unlink + relink or any other change of the
   recording, even within one millisecond, makes the token stale. It contains no time, so an unchanged
   state keeps the same token.
2. grant: inside one BEGIN IMMEDIATE transaction the preflight is recomputed; a different token is 409
   ``stale_preflight`` and nothing is written. The token is stored (UNIQUE), so replaying a successful grant
   returns the same intent (``changed`` false), and replaying it after a revoke or an invalidation is refused:
   an ended intent is never reactivated. A new grant needs a new preflight.
3. fresh check (read-only): re-checks a stored intent against the current state.
4. revoke: ends an active intent. Ending is terminal.

Database triggers (db.VOICE_REFERENCE_INTENT_SCHEMA) end an active intent when something it depends on changes:
the slot's person link is removed (unlink, correction, slot erasure), the person is updated (rename or attributes),
the segment gets a transcript revision, its speaker assignment changes, a new segment overlaps the span, or the
recording's audio is purged, deleted or its expiry changes. Only intents bound to that link, person, segment or
recording end; other spans and recordings are unaffected. Deleting the person, erasing the segment or the whole
transcript deletes the intents (they then cannot be listed or replayed, and every id involved is random or
AUTOINCREMENT and is never issued again). The span and every identity are immutable.

Every write must run inside db.transaction(). Intents hold ids, offsets, revisions and timestamps only: no audio,
text, names, attributes or vectors.
"""

from __future__ import annotations

import hashlib
import hmac
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from agentch import people
from agentch.db import VOICE_REFERENCE_ENDED_REASONS
from agentch.timeutil import iso_from_ms
from agentch.voice_embedding import MIN_SPAN_MS
from agentch.wav_span import MAX_SPAN_MS, SAMPLE_RATE

KIND = "voice_reference_intent"
INTENT_ID_PATTERN = r"^vri_[0-9a-f]{32}$"
PREFLIGHT_TOKEN_PATTERN = r"^vrp_[0-9a-f]{64}$"
FINGERPRINT_VERSION = b"agentch-voice-reference-intent-v1"
MS_PER_CS = 10
SAMPLES_PER_CS = SAMPLE_RATE // 100  # 160 at 16 kHz: every centisecond is a whole number of samples
# The span bounds of the bounded extractor (agentch.voice_embedding), in centiseconds. The schema CHECK repeats
# 300..1500 literally; a test pins that they agree.
MIN_SPAN_CS = MIN_SPAN_MS // MS_PER_CS
MAX_SPAN_CS = MAX_SPAN_MS // MS_PER_CS
# An 18 h recording is 6_480_000 cs; this bound only keeps request integers small.
MAX_OFFSET_CS = 18 * 60 * 60 * 100
MAX_PAGE = 100

REVOKED = "revoked"
ENDED_REASONS = VOICE_REFERENCE_ENDED_REASONS  # the explicit revoke plus the trigger-set reasons

# Fixed order: blockers are always reported in this order, each at most once.
BLOCKER_CODES = (
    "recording_not_transcribed",
    "job_not_finished",
    "transcript_erased",
    "person_revision_mismatch",
    "speaker_slot_mismatch",
    "slot_not_linked_to_person",
    "segment_revision_mismatch",
    "segment_speaker_unknown",
    "segment_speaker_mismatch",
    "segment_overlap",
    "erased_segment_extent_unknown",
    "span_not_in_segment",
    "span_length_out_of_bounds",
    "span_not_in_chunk",
    "recording_duration_unknown",
    "span_not_in_recording",
    "audio_purged",
    "audio_expired",
    "original_audio_missing",
    "original_audio_conflict",
    "chunk_audio_missing",
    "segment_has_active_intent",
)

NOTICE = (
    "Authorization metadata only. Nothing reads audio, extracts or stores a voice vector, or links or names a "
    "speaker. A later use must run a fresh check; an ended intent is never reactivated."
)


class IntentError(Exception):
    """A refused intent operation; status/code/message map directly to the API error."""

    def __init__(self, status: int, code: str, message: str, blockers: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.blockers = blockers


@dataclass(frozen=True)
class SpanRequest:
    """What an admin asks to authorize. expected_* repeat what the admin read and verified."""

    person_id: str
    expected_person_revision: int
    recording_id: str
    label: str
    speaker_id: str
    segment_id: int
    expected_segment_revision_version: int
    start_cs: int
    end_cs: int


@dataclass(frozen=True)
class Snapshot:
    """The live facts an intent is bound to; stored with the intent and hashed into the token."""

    person_revision: int
    content_sha256: str
    link_linked_at_ms: int
    chunk_id: int
    segment_start_ms: int
    segment_end_ms: int
    source_revision_version: int
    original_audio_file_id: int
    chunk_audio_file_id: int
    audio_expires_at_ms: int


@dataclass(frozen=True)
class Preflight:
    blockers: tuple[str, ...]
    snapshot: Snapshot | None
    token: str | None


def new_intent_id() -> str:
    return f"vri_{uuid.uuid4().hex}"


def span_view(start_cs: int, end_cs: int) -> dict[str, int]:
    """The same span in every unit a later step may need; all exact integers (no float arithmetic)."""
    return {
        "start_cs": start_cs, "end_cs": end_cs,
        "start_ms": start_cs * MS_PER_CS, "end_ms": end_cs * MS_PER_CS,
        "start_sample": start_cs * SAMPLES_PER_CS, "end_sample": end_cs * SAMPLES_PER_CS,
        "sample_rate": SAMPLE_RATE,
    }


def _require_entities(conn: sqlite3.Connection, req: SpanRequest) -> tuple[sqlite3.Row, sqlite3.Row, sqlite3.Row]:
    """Returns (person, recording, segment); 404 when one of them, or the slot, does not exist."""
    person = people.get(conn, req.person_id)
    if person is None:
        raise IntentError(404, "person_not_found", "No confirmed person with this id.")
    recording = conn.execute(
        """SELECT id, status, content_sha256, duration_ms, audio_expires_at_ms, audio_purged_at_ms
           FROM recordings WHERE id = ?""",
        (req.recording_id,),
    ).fetchone()
    if recording is None:
        raise IntentError(404, "recording_not_found", "No recording with this id.")
    segment = conn.execute(
        """SELECT s.id, s.chunk_id, s.start_ms, s.end_ms, s.speaker_label, c.start_ms AS chunk_start_ms,
                  c.end_ms AS chunk_end_ms, c.audio_file_id AS chunk_audio_file_id
           FROM segments AS s JOIN chunks AS c ON c.id = s.chunk_id AND c.recording_id = s.recording_id
           WHERE s.id = ? AND s.recording_id = ?""",
        (req.segment_id, req.recording_id),
    ).fetchone()
    if segment is None:
        raise IntentError(404, "segment_not_found", "This recording has no segment with that id.")
    if conn.execute(
        "SELECT 1 FROM recording_speakers WHERE recording_id = ? AND label = ?", (req.recording_id, req.label)
    ).fetchone() is None:
        raise IntentError(404, "speaker_not_found", "This recording has no speaker with that label.")
    return person, recording, segment


def _latest_revision_version(conn: sqlite3.Connection, segment_id: int) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(version), 0) FROM segment_revisions WHERE segment_id = ?", (segment_id,)
    ).fetchone()
    return int(row[0])


def preflight(
    conn: sqlite3.Connection, req: SpanRequest, *, now_ms: int, ignore_intent_id: str | None = None,
) -> Preflight:
    """Checks the live state for `req`. Read-only; run it inside one snapshot or transaction.

    Raises IntentError 404 for an unknown person, recording, segment or slot. Every other problem is a
    blocker. The token is issued only when there is no blocker. `ignore_intent_id` lets the fresh check of
    an existing intent skip the "segment already has an active intent" blocker caused by that intent itself.
    """
    person, recording, segment = _require_entities(conn, req)
    found: set[str] = set()
    rid = req.recording_id

    if recording["status"] != "transcribed":
        found.add("recording_not_transcribed")
    job = conn.execute("SELECT status, inflight_chunk_id FROM jobs WHERE recording_id = ?", (rid,)).fetchone()
    if job is None or job["status"] != "succeeded" or job["inflight_chunk_id"] is not None:
        found.add("job_not_finished")
    if conn.execute("SELECT 1 FROM transcript_erasures WHERE recording_id = ?", (rid,)).fetchone() is not None:
        found.add("transcript_erased")

    if person["revision"] != req.expected_person_revision:
        found.add("person_revision_mismatch")
    slot = conn.execute(
        "SELECT speaker_id FROM recording_speakers WHERE recording_id = ? AND label = ?", (rid, req.label)
    ).fetchone()
    if slot["speaker_id"] != req.speaker_id:
        found.add("speaker_slot_mismatch")
    link = people.current_link(conn, rid, req.label)
    if link is None or link["person_id"] != req.person_id or link["speaker_id"] != req.speaker_id:
        found.add("slot_not_linked_to_person")

    source_version = _latest_revision_version(conn, req.segment_id)
    if source_version != req.expected_segment_revision_version:
        found.add("segment_revision_mismatch")
    if segment["speaker_label"] is None:
        found.add("segment_speaker_unknown")
    elif segment["speaker_label"] != req.label:
        found.add("segment_speaker_mismatch")
    # Single speaker: no other transcript segment of this recording may overlap the chosen segment at all
    # (touching end-to-start is not an overlap). An erased neighbour counts by its recorded extent; a tombstone
    # without an extent (manifest reservation) cannot be ruled out and blocks.
    if conn.execute(
        "SELECT 1 FROM segments WHERE recording_id = ? AND id <> ? AND start_ms < ? AND end_ms > ? LIMIT 1",
        (rid, req.segment_id, segment["end_ms"], segment["start_ms"]),
    ).fetchone() is not None or conn.execute(
        """SELECT 1 FROM segment_erasures WHERE recording_id = ? AND segment_id <> ? AND start_ms IS NOT NULL
               AND end_ms IS NOT NULL AND start_ms < ? AND end_ms > ? LIMIT 1""",
        (rid, req.segment_id, segment["end_ms"], segment["start_ms"]),
    ).fetchone() is not None:
        found.add("segment_overlap")
    if conn.execute(
        "SELECT 1 FROM segment_erasures WHERE recording_id = ? AND (start_ms IS NULL OR end_ms IS NULL) LIMIT 1",
        (rid,),
    ).fetchone() is not None:
        found.add("erased_segment_extent_unknown")

    # All span arithmetic is in integers: 1 cs = 10 ms = 160 samples.
    start_ms, end_ms = req.start_cs * MS_PER_CS, req.end_cs * MS_PER_CS
    if not (segment["start_ms"] <= start_ms and end_ms <= segment["end_ms"]):
        found.add("span_not_in_segment")
    if not MIN_SPAN_CS <= req.end_cs - req.start_cs <= MAX_SPAN_CS:
        found.add("span_length_out_of_bounds")
    if not (segment["chunk_start_ms"] <= start_ms and end_ms <= segment["chunk_end_ms"]):
        found.add("span_not_in_chunk")
    if recording["duration_ms"] is None:
        found.add("recording_duration_unknown")
    elif end_ms > recording["duration_ms"]:
        found.add("span_not_in_recording")

    expires_at_ms = recording["audio_expires_at_ms"]
    if recording["audio_purged_at_ms"] is not None:
        found.add("audio_purged")
    if expires_at_ms <= now_ms:  # same boundary as the worker and retention: expired at the deadline itself
        found.add("audio_expired")
    originals = conn.execute(
        """SELECT id, expires_at_ms FROM audio_files WHERE recording_id = ? AND kind = 'original'
               AND deleted_at_ms IS NULL ORDER BY id LIMIT 2""",
        (rid,),
    ).fetchall()
    if not originals:
        found.add("original_audio_missing")
    elif len(originals) > 1 or originals[0]["expires_at_ms"] != expires_at_ms:
        found.add("original_audio_conflict")
    if conn.execute(
        """SELECT 1 FROM audio_files WHERE id = ? AND recording_id = ? AND kind = 'chunk' AND deleted_at_ms IS NULL
               AND expires_at_ms = ?""",
        (segment["chunk_audio_file_id"], rid, expires_at_ms),
    ).fetchone() is None:
        found.add("chunk_audio_missing")

    if conn.execute(
        """SELECT 1 FROM voice_reference_intents WHERE segment_id = ? AND ended_reason IS NULL
               AND intent_id IS NOT ? LIMIT 1""",
        (req.segment_id, ignore_intent_id),
    ).fetchone() is not None:
        found.add("segment_has_active_intent")

    blockers = tuple(code for code in BLOCKER_CODES if code in found)
    if blockers:
        return Preflight(blockers=blockers, snapshot=None, token=None)
    snapshot = Snapshot(
        person_revision=person["revision"], content_sha256=recording["content_sha256"],
        link_linked_at_ms=link["linked_at_ms"], chunk_id=segment["chunk_id"],
        segment_start_ms=segment["start_ms"], segment_end_ms=segment["end_ms"],
        source_revision_version=source_version, original_audio_file_id=originals[0]["id"],
        chunk_audio_file_id=segment["chunk_audio_file_id"], audio_expires_at_ms=expires_at_ms,
    )
    return Preflight(blockers=(), snapshot=snapshot, token=_token(conn, req, snapshot))


def _mutation_counter(conn: sqlite3.Connection, recording_id: str) -> int:
    row = conn.execute("SELECT counter FROM transcript_mutations WHERE recording_id = ?", (recording_id,)).fetchone()
    return row["counter"] if row else 0


def _token(conn: sqlite3.Connection, req: SpanRequest, snapshot: Snapshot) -> str:
    digest = hashlib.sha256()
    digest.update(FINGERPRINT_VERSION)
    parts = [*asdict(req).items(), *asdict(snapshot).items(),
             ("transcript_mutations", _mutation_counter(conn, req.recording_id))]
    for name, value in parts:
        digest.update(b"\x1f" + name.encode() + b"=" + str(value).encode())
    return "vrp_" + digest.hexdigest()


def get(conn: sqlite3.Connection, intent_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM voice_reference_intents WHERE intent_id = ?", (intent_id,)).fetchone()


def require(conn: sqlite3.Connection, intent_id: str) -> sqlite3.Row:
    row = get(conn, intent_id)
    if row is None:
        raise IntentError(404, "intent_not_found", "No voice reference intent with this id.")
    return row


def _request_of(row: sqlite3.Row) -> SpanRequest:
    return SpanRequest(
        person_id=row["person_id"], expected_person_revision=row["person_revision"],
        recording_id=row["recording_id"], label=row["label"], speaker_id=row["speaker_id"],
        segment_id=row["segment_id"], expected_segment_revision_version=row["source_revision_version"],
        start_cs=row["start_cs"], end_cs=row["end_cs"],
    )


def _snapshot_of(row: sqlite3.Row) -> Snapshot:
    return Snapshot(**{name: row[name] for name in Snapshot.__dataclass_fields__})


def state(row: sqlite3.Row, now_ms: int) -> str:
    """'active', 'expired' (the audio deadline passed; computed, never stored) or 'ended'."""
    if row["ended_reason"] is not None:
        return "ended"
    if row["audio_expires_at_ms"] <= now_ms:
        return "expired"
    return "active"


def _refuse_replay_of_ended(row: sqlite3.Row, now_ms: int) -> None:
    current = state(row, now_ms)
    if current == "ended" and row["ended_reason"] == REVOKED:
        raise IntentError(409, "intent_revoked",
                          "This grant was revoked; a revoked intent is never reactivated. Run a new preflight.")
    if current == "ended":
        raise IntentError(409, "intent_invalidated",
                          f"This intent ended ({row['ended_reason']}); it is never reactivated. Run a new preflight.")
    if current == "expired":
        raise IntentError(409, "intent_expired", "The recording's audio retention for this intent has expired.")


def grant(
    conn: sqlite3.Connection, req: SpanRequest, preflight_token: str, *, now_ms: int, token_id: int | None,
) -> tuple[sqlite3.Row, bool]:
    """Stores one active intent for `req` if the live state still matches `preflight_token`.

    Returns (row, changed). Must run inside db.transaction(). A replay of a successful grant returns the same
    row with changed False; a replay after the intent ended is 409 and writes nothing.
    """
    existing = conn.execute(
        "SELECT * FROM voice_reference_intents WHERE preflight_token = ?", (preflight_token,)
    ).fetchone()
    if existing is not None:
        if _request_of(existing) != req:
            raise IntentError(409, "preflight_token_mismatch",
                              "This preflight_token belongs to a different request; run a new preflight.")
        _refuse_replay_of_ended(existing, now_ms)
        return existing, False
    result = preflight(conn, req, now_ms=now_ms)
    if result.blockers:
        raise IntentError(409, "preflight_blocked", "The span cannot be authorized now; see blockers.",
                          result.blockers)
    assert result.token is not None and result.snapshot is not None
    if not hmac.compare_digest(result.token, preflight_token):
        raise IntentError(409, "stale_preflight",
                          "The person, link, recording, segment or audio changed since the preflight; run it again.")
    snap = result.snapshot
    intent_id = new_intent_id()
    conn.execute(
        """INSERT INTO voice_reference_intents (intent_id, preflight_token, person_id, person_revision, recording_id,
               content_sha256, label, speaker_id, link_linked_at_ms, segment_id, chunk_id, segment_start_ms,
               segment_end_ms, source_revision_version, original_audio_file_id, chunk_audio_file_id, start_cs, end_cs,
               audio_expires_at_ms, granted_at_ms, granted_by_token_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (intent_id, preflight_token, req.person_id, snap.person_revision, req.recording_id, snap.content_sha256,
         req.label, req.speaker_id, snap.link_linked_at_ms, req.segment_id, snap.chunk_id, snap.segment_start_ms,
         snap.segment_end_ms, snap.source_revision_version, snap.original_audio_file_id, snap.chunk_audio_file_id,
         req.start_cs, req.end_cs, snap.audio_expires_at_ms, now_ms, token_id),
    )
    return require(conn, intent_id), True


def revoke(conn: sqlite3.Connection, intent_id: str, *, now_ms: int, token_id: int | None) -> tuple[sqlite3.Row, bool]:
    """Ends an active (or time-expired) intent. An already ended intent is returned unchanged (changed False).

    Must run inside db.transaction().
    """
    row = require(conn, intent_id)
    if row["ended_reason"] is not None:
        return row, False
    conn.execute(
        """UPDATE voice_reference_intents SET ended_reason = ?, revoked_at_ms = ?, revoked_by_token_id = ?
           WHERE intent_id = ? AND ended_reason IS NULL""",
        (REVOKED, now_ms, token_id, intent_id),
    )
    return require(conn, intent_id), True


def fresh_check(conn: sqlite3.Connection, row: sqlite3.Row, *, now_ms: int) -> dict[str, Any]:
    """Re-checks a stored intent against the live state. Read-only; run inside one snapshot.

    usable is True only for an active intent whose request still passes the preflight and whose bound facts
    (person revision, link, recording content, segment, revision, audio files, audio deadline) are unchanged.
    """
    current = state(row, now_ms)
    if current != "active":
        return {"usable": False, "blockers": [], "bound_facts_unchanged": False}
    try:
        result = preflight(conn, _request_of(row), now_ms=now_ms, ignore_intent_id=row["intent_id"])
    except IntentError as exc:  # a 404 here means the person, recording, segment or slot is gone
        return {"usable": False, "blockers": [exc.code], "bound_facts_unchanged": False}
    unchanged = result.snapshot is not None and result.snapshot == _snapshot_of(row)
    return {"usable": not result.blockers and unchanged, "blockers": list(result.blockers),
            "bound_facts_unchanged": unchanged}


def list_intents(
    conn: sqlite3.Connection, *, person_id: str | None, recording_id: str | None, limit: int, offset: int,
) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT * FROM voice_reference_intents WHERE (?1 IS NULL OR person_id = ?1) AND (?2 IS NULL OR recording_id = ?2)
           ORDER BY id DESC LIMIT ?3 OFFSET ?4""",
        (person_id, recording_id, limit, offset),
    ).fetchall()


def delete_for_person(conn: sqlite3.Connection, person_id: str) -> int:
    """Deletes every intent of a person being deleted (explicit; ON DELETE CASCADE is a backstop)."""
    return conn.execute("DELETE FROM voice_reference_intents WHERE person_id = ?", (person_id,)).rowcount


def admin_view(row: sqlite3.Row, now_ms: int) -> dict[str, Any]:
    """Admin scope only. Ids, offsets, revisions and timestamps; never audio, text, names or vectors."""
    return {
        "kind": KIND,
        "intent_id": row["intent_id"],
        "state": state(row, now_ms),
        "ended_reason": row["ended_reason"],
        "person_id": row["person_id"],
        "person_revision": row["person_revision"],
        "recording_id": row["recording_id"],
        "label": row["label"],
        "speaker_id": row["speaker_id"],
        "segment_id": row["segment_id"],
        "source_revision_version": row["source_revision_version"],
        "span": span_view(row["start_cs"], row["end_cs"]),
        "audio_expires_at": iso_from_ms(row["audio_expires_at_ms"]),
        "granted_at": iso_from_ms(row["granted_at_ms"]),
        "revoked_at": iso_from_ms(row["revoked_at_ms"]) if row["revoked_at_ms"] is not None else None,
    }
