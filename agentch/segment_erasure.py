"""Per-segment transcript erasure (FR-07): an explicit admin deletion of ONE segment's text.

Builds on agentch.transcript_erasure (recording-wide) and shares its eligibility rule, error type and
transcript_mutations counter. Two admin POST steps, never a GET:

1. preview (exact recording id + segment id, repeated in the body): counts what would be deleted and
   returns an opaque preview_token ("tse_" + SHA-256). The fingerprint covers the recording/job
   status, the recording's transcript_mutations counter, and the ids/versions/states (never text,
   notes or names) of the target segment, its revisions, tasks, due revalidations and the speaker
   slots that would be removed. Any change to ANY transcript row of the recording (also a sibling,
   also a note-only edit in the same millisecond) bumps the counter and makes the preview stale.
2. confirm (preview_token + JSON true): inside one BEGIN IMMEDIATE transaction the plan is rebuilt
   and compared; a mismatch is 409 stale_preview and nothing changes. On match the rows below are
   deleted and one tombstone row is inserted into segment_erasures. Any failure rolls back.

Deleted: the segment (machine text and text_norm), its segment_revisions (corrections, admin notes),
its task_candidates (task text, review/completion notes), their task_due_revalidations and
task_cancellation_events (schema 12; private cancel/restore reasons, counted with the tasks) and
follow_up_ledger entries (schema 13; ids/keys only, counted with the tasks), its transcript_comparisons
(schema 14; admin-entered alternate text and notes, reported as comparison_artifacts in the preview), its
segment_chunk_speakers row (schema 16; ids and a chunk-local ordinal only, not reported), and a
recording_speakers slot only when no surviving segment or task of the recording still uses its label
(the admin display name is manual text that may identify the speaker of the erased segment).

Kept: the recording, audio files/audio on disk and their unchanged deadline, chunks, jobs,
usage_events, clock revisions, every other segment (offsets untouched), its revisions, tasks and the
speaker slots survivors use.

The tombstone holds recording id, segment id, erasure id, the chunk index and original offsets
(immutable provenance, no text) and counts. A repeated confirm returns it with changed: false.
segments ids are AUTOINCREMENT (schema 10), so an erased id is never allocated again; triggers
refuse any later insert or citation of a tombstoned segment id, and any new segment of a recording
with a tombstone (no reprocessing can republish the erased text). A later recording-wide erasure
still works and leaves the tombstones in place.

Erasure manifest (offline): export_manifest()/apply_manifest() carry recording and segment erasures
(identity only, no text) plus id high-water marks to a restored backup; see docs/security.md.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from typing import Any

from agentch import transcript_erasure
from agentch.db import AUTOINCREMENT_TABLES
from agentch.timeutil import iso_from_ms
from agentch.transcript_erasure import ErasureError

FINGERPRINT_VERSION = b"agentch-segment-erasure-v1"
TOKEN_PREFIX = "tse_"
ORIGIN_ADMIN = "admin_api"
ORIGIN_RESERVATION = "manifest_reservation"


@dataclass(frozen=True)
class SegmentErasurePlan:
    recording_id: str
    segment_id: int
    preview_token: str
    chunk_index: int
    start_ms: int
    end_ms: int
    revisions: int
    tasks: int
    due_revalidations: int
    speaker_labels: tuple[str, ...] = field(default=())
    # Schema 12: cancel/restore events of the erased tasks (deleted with them, reported under "tasks").
    cancellation_events: int = 0
    # Schema 13: follow-up ledger entries of the erased tasks (deleted with them, reported under "tasks").
    ledger_entries: int = 0
    # Schema 14: admin comparison artifacts of the segment (deleted with it; reported separately).
    comparisons: int = 0
    # Schema 16: the segment's chunk-local provider speaker row, 0 or 1 (deleted with it; ids only, not reported).
    chunk_speakers: int = 0

    def counts(self) -> dict[str, int]:
        return {
            "segments": 1,
            "segment_revisions": self.revisions,
            "tasks": self.tasks,
            "task_due_revalidations": self.due_revalidations,
            "speakers": len(self.speaker_labels),
        }


def tombstone(conn: sqlite3.Connection, segment_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM segment_erasures WHERE segment_id = ?", (segment_id,)).fetchone()


def tombstone_view(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "erasure_id": row["erasure_id"],
        "recording_id": row["recording_id"],
        "segment_id": row["segment_id"],
        "origin": row["origin"],
        "erased_at": iso_from_ms(row["erased_at_ms"]),
        # Original citation provenance (offsets in the recording timeline); never text.
        "provenance": {"chunk_index": row["chunk_index"], "start_ms": row["start_ms"], "end_ms": row["end_ms"]},
        "erased_counts": {
            "segments": 1 if row["origin"] == ORIGIN_ADMIN else 0,
            "segment_revisions": row["revisions_erased"],
            "tasks": row["tasks_erased"],
            "task_due_revalidations": row["due_revalidations_erased"],
            "speakers": row["speakers_erased"],
        },
    }


def list_tombstones(conn: sqlite3.Connection, recording_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM segment_erasures WHERE recording_id = ? ORDER BY segment_id", (recording_id,)
    ).fetchall()


def _not_found() -> ErasureError:
    return ErasureError(404, "segment_not_found", "This recording has no segment with that id.")


def _inconsistent() -> ErasureError:
    return ErasureError(
        409, "inconsistent_transcript_links",
        "Rows of this segment are linked to another recording (or its chunk is missing or belongs to another "
        "recording); nothing was erased. Repair the inconsistent rows first.",
    )


def build_plan(conn: sqlite3.Connection, recording_id: str, segment_id: int) -> SegmentErasurePlan:
    """Raises ErasureError for a missing/foreign segment, an already erased one, an unsafe recording
    state or inconsistent links. Reads ids and states only, never text."""
    existing = tombstone(conn, segment_id)
    if existing is not None:
        if existing["recording_id"] == recording_id:
            raise ErasureError(409, "segment_already_erased", "This segment is already erased.")
        raise _not_found()
    recording_status, job_status = transcript_erasure.require_erasable_recording(conn, recording_id)
    segment = conn.execute(
        """SELECT s.id, s.recording_id, s.chunk_id, s.start_ms, s.end_ms, s.speaker_label,
                  c.recording_id AS chunk_recording_id, c.chunk_index
           FROM segments AS s LEFT JOIN chunks AS c ON c.id = s.chunk_id WHERE s.id = ?""",
        (segment_id,),
    ).fetchone()
    if segment is None or segment["recording_id"] != recording_id:
        raise _not_found()  # a segment of another recording is never selected (nor revealed)
    if segment["chunk_recording_id"] != recording_id:
        raise _inconsistent()
    for table in ("segment_revisions", "task_candidates"):
        if conn.execute(
            f"SELECT 1 FROM {table} WHERE segment_id = ? AND recording_id IS NOT ? LIMIT 1", (segment_id, recording_id)
        ).fetchone() is not None:
            raise _inconsistent()
    # Schema 12: an event of these tasks labelled with another recording is a corrupt cross-link.
    if conn.execute(
        """SELECT 1 FROM task_cancellation_events AS e JOIN task_candidates AS t ON t.id = e.task_id
           WHERE t.segment_id = ? AND e.recording_id IS NOT ? LIMIT 1""",
        (segment_id, recording_id),
    ).fetchone() is not None:
        raise _inconsistent()
    # Schema 13: a ledger entry of these tasks labelled with another recording/segment is a corrupt link.
    if conn.execute(
        """SELECT 1 FROM follow_up_ledger AS f JOIN task_candidates AS t ON t.id = f.task_id
           WHERE (t.segment_id = ?1 OR f.segment_id = ?1)
                 AND (f.recording_id IS NOT ?2 OR f.segment_id IS NOT t.segment_id) LIMIT 1""",
        (segment_id, recording_id),
    ).fetchone() is not None:
        raise _inconsistent()
    for table in ("transcript_comparisons", "segment_chunk_speakers"):
        if conn.execute(
            f"SELECT 1 FROM {table} WHERE segment_id = ? AND recording_id IS NOT ? LIMIT 1",
            (segment_id, recording_id),
        ).fetchone() is not None:
            raise _inconsistent()

    revisions =conn.execute(
        "SELECT id, version, action FROM segment_revisions WHERE segment_id = ? ORDER BY id", (segment_id,)
    ).fetchall()
    tasks = conn.execute(
        """SELECT id, owner_label, review_state, reviewed_at_ms, completed_at_ms, review_evidence_version,
                  due_clock_revision FROM task_candidates WHERE segment_id = ? ORDER BY id""",
        (segment_id,),
    ).fetchall()
    due = conn.execute(
        """SELECT v.id, v.task_id FROM task_due_revalidations AS v JOIN task_candidates AS t ON t.id = v.task_id
           WHERE t.segment_id = ? ORDER BY v.id""",
        (segment_id,),
    ).fetchall()
    cancellations = conn.execute(
        """SELECT e.id, e.task_id, e.revision, e.action FROM task_cancellation_events AS e
           JOIN task_candidates AS t ON t.id = e.task_id WHERE t.segment_id = ? ORDER BY e.id""",
        (segment_id,),
    ).fetchall()
    ledger = conn.execute(
        """SELECT f.id, f.task_id, f.evidence_key, f.suppression_reason FROM follow_up_ledger AS f
           JOIN task_candidates AS t ON t.id = f.task_id WHERE t.segment_id = ? ORDER BY f.id""",
        (segment_id,),
    ).fetchall()
    comparisons = conn.execute(
        "SELECT id, source_revision_version FROM transcript_comparisons WHERE segment_id = ? ORDER BY id", (segment_id,)
    ).fetchall()
    chunk_speakers = conn.execute(
        "SELECT segment_id, chunk_id, ordinal FROM segment_chunk_speakers WHERE segment_id = ?", (segment_id,)
    ).fetchall()
    labels = sorted({segment["speaker_label"], *(t["owner_label"] for t in tasks)} - {None})
    removable: list[sqlite3.Row] = []
    for label in labels:
        used_by_survivor = conn.execute(
            """SELECT 1 FROM segments WHERE recording_id = ?1 AND id <> ?2 AND speaker_label = ?3
               UNION ALL SELECT 1 FROM task_candidates WHERE recording_id = ?1 AND segment_id <> ?2 AND owner_label = ?3
               LIMIT 1""",
            (recording_id, segment_id, label),
        ).fetchone()
        if used_by_survivor is None:
            slot = conn.execute(
                """SELECT label, speaker_id, is_self, name_updated_at_ms FROM recording_speakers
                   WHERE recording_id = ? AND label = ?""",
                (recording_id, label),
            ).fetchone()
            if slot is not None:
                removable.append(slot)

    digest = hashlib.sha256()
    digest.update(FINGERPRINT_VERSION)
    for part in (recording_id, str(segment_id), recording_status, job_status,
                 str(transcript_erasure.mutation_counter(conn, recording_id))):
        digest.update(b"\x1f" + part.encode())
    for name, rows in (
        ("segment", [(segment["id"], segment["chunk_id"], segment["start_ms"], segment["end_ms"],
                      segment["speaker_label"])]),
        ("revisions", [tuple(r) for r in revisions]),
        ("tasks", [tuple(t) for t in tasks]),
        ("due_revalidations", [tuple(v) for v in due]),
        ("speakers", [tuple(s) for s in removable]),
        ("task_cancellations", [tuple(e) for e in cancellations]),
        ("follow_up_ledger", [tuple(f) for f in ledger]),
        ("transcript_comparisons", [tuple(c) for c in comparisons]),
        ("chunk_speakers", [tuple(k) for k in chunk_speakers]),
    ):
        digest.update(b"\x1e" + name.encode())
        for row in rows:
            digest.update(repr(row).encode() + b"\n")
    return SegmentErasurePlan(
        recording_id=recording_id, segment_id=segment_id, preview_token=TOKEN_PREFIX + digest.hexdigest(),
        chunk_index=segment["chunk_index"], start_ms=segment["start_ms"], end_ms=segment["end_ms"],
        revisions=len(revisions), tasks=len(tasks), due_revalidations=len(due),
        speaker_labels=tuple(s["label"] for s in removable), cancellation_events=len(cancellations),
        ledger_entries=len(ledger), comparisons=len(comparisons), chunk_speakers=len(chunk_speakers),
    )


def _erase(
    conn: sqlite3.Connection, plan: SegmentErasurePlan, *, now_ms: int, token_id: int | None,
    erasure_id: str | None = None,
) -> sqlite3.Row:
    """Deletes exactly the planned rows (keyed by recording AND segment) and inserts the tombstone.

    Every statement is checked against the plan's counts; a difference raises, which rolls the
    caller's transaction back. Must run inside db.transaction().
    """
    rid, sid = plan.recording_id, plan.segment_id

    def delete(sql: str, params: tuple[Any, ...], expected: int) -> None:
        if conn.execute(sql, params).rowcount != expected:
            raise ErasureError(409, "stale_preview", "The segment changed during erasure; nothing was erased.")

    delete(
        """DELETE FROM task_due_revalidations WHERE task_id IN
               (SELECT id FROM task_candidates WHERE segment_id = ? AND recording_id = ?)""",
        (sid, rid), plan.due_revalidations,
    )
    delete(
        """DELETE FROM task_cancellation_events WHERE task_id IN
               (SELECT id FROM task_candidates WHERE segment_id = ? AND recording_id = ?)""",
        (sid, rid), plan.cancellation_events,
    )
    delete(
        """DELETE FROM follow_up_ledger WHERE task_id IN
               (SELECT id FROM task_candidates WHERE segment_id = ? AND recording_id = ?)""",
        (sid, rid), plan.ledger_entries,
    )
    delete("DELETE FROM task_candidates WHERE segment_id = ? AND recording_id = ?", (sid, rid), plan.tasks)
    delete("DELETE FROM transcript_comparisons WHERE segment_id = ? AND recording_id = ?", (sid, rid),
           plan.comparisons)
    delete("DELETE FROM segment_revisions WHERE segment_id = ? AND recording_id = ?", (sid, rid), plan.revisions)
    delete("DELETE FROM segment_chunk_speakers WHERE segment_id = ? AND recording_id = ?", (sid, rid),
           plan.chunk_speakers)
    # Schema 18: voice reference intents of this segment go with it (explicit; CASCADE is a backstop). Not
    # counted: any intent change bumps the mutation counter, which the preview token covers.
    conn.execute("DELETE FROM voice_reference_intents WHERE segment_id = ?", (sid,))
    delete("DELETE FROM segments WHERE id = ? AND recording_id = ?", (sid, rid), 1)
    for label in plan.speaker_labels:
        # Schema 17: a removed slot's confirmed-person link goes with it (explicit; CASCADE is a backstop). The
        # link count is not checked: any link change bumps the mutation counter, which the preview token covers.
        conn.execute("DELETE FROM recording_speaker_people WHERE recording_id = ? AND label = ?", (rid, label))
        delete("DELETE FROM recording_speakers WHERE recording_id = ? AND label = ?", (rid, label), 1)
    conn.execute(
        """INSERT INTO segment_erasures (segment_id, recording_id, erasure_id, origin, chunk_index, start_ms, end_ms,
               erased_at_ms, revisions_erased, tasks_erased, due_revalidations_erased, speakers_erased,
               created_by_token_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (sid, rid, erasure_id or f"ser_{uuid.uuid4().hex}", ORIGIN_ADMIN, plan.chunk_index, plan.start_ms, plan.end_ms, now_ms,
         plan.revisions, plan.tasks, plan.due_revalidations, len(plan.speaker_labels), token_id),
    )
    row = tombstone(conn, sid)
    assert row is not None
    return row


def confirm(
    conn: sqlite3.Connection, recording_id: str, segment_id: int, preview_token: str, *,
    now_ms: int, token_id: int | None,
) -> tuple[sqlite3.Row, bool]:
    """Must run inside db.transaction(). Returns (tombstone row, changed)."""
    existing = tombstone(conn, segment_id)
    if existing is not None:
        if existing["recording_id"] != recording_id:
            raise _not_found()
        return existing, False  # safe retry, also after a later recording-wide erasure
    plan = build_plan(conn, recording_id, segment_id)
    if not hmac.compare_digest(plan.preview_token, preview_token):
        raise ErasureError(
            409, "stale_preview", "The recording or segment changed since the preview (or the token is wrong); "
            "preview again.",
        )
    return _erase(conn, plan, now_ms=now_ms, token_id=token_id), True


# --- Erasure manifest (offline, for restored backups) ---------------------------------------------

MANIFEST_FORMAT = "agentch-erasure-manifest"
MANIFEST_VERSION = 1
_RECORDING_ID = re.compile(r"^rec_[0-9a-f]{32}$")
_RECORDING_ERASURE_ID = re.compile(r"^era_[0-9a-f]{32}$")
_ERASURE_ID = re.compile(r"^ser_[0-9a-f]{32}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MAX_SQLITE_INT = 2**63 - 1
MAX_MANIFEST_ENTRIES = 1_000_000
MAX_MANIFEST_BYTES = 64 * 1024 * 1024


class ManifestError(Exception):
    """The manifest is malformed, of an unknown version, or cannot be applied without guessing."""

    def __init__(self, problems: list[dict[str, Any]]) -> None:
        super().__init__(f"{len(problems)} manifest problem(s)")
        self.problems = problems


def export_manifest(conn: sqlite3.Connection) -> dict[str, Any]:
    """Identity-only record of every erasure in this database (no text, notes or names)."""
    recordings = [
        {"recording_id": r["recording_id"], "erasure_id": r["erasure_id"], "content_sha256": r["content_sha256"]}
        for r in conn.execute(
            """SELECT te.recording_id, te.erasure_id, r.content_sha256 FROM transcript_erasures AS te
               JOIN recordings AS r ON r.id = te.recording_id ORDER BY te.recording_id"""
        )
    ]
    segments = [
        {"recording_id": s["recording_id"], "segment_id": s["segment_id"], "erasure_id": s["erasure_id"],
         "chunk_index": s["chunk_index"], "start_ms": s["start_ms"], "end_ms": s["end_ms"]}
        for s in conn.execute("SELECT * FROM segment_erasures ORDER BY segment_id")
    ]
    floors = {row["name"]: row["seq"] for row in conn.execute("SELECT name, seq FROM sqlite_sequence")
              if row["name"] in AUTOINCREMENT_TABLES}
    return {"format": MANIFEST_FORMAT, "version": MANIFEST_VERSION, "id_floors": floors,
            "recordings": recordings, "segments": segments}


def _migrate_manifest(doc: Any) -> dict[str, Any]:
    """Validates a manifest and upgrades it to MANIFEST_VERSION. Unknown or newer versions are refused."""
    if not isinstance(doc, dict) or doc.get("format") != MANIFEST_FORMAT:
        raise ManifestError([{"problem": "not_an_erasure_manifest"}])
    version = doc.get("version")
    if version != MANIFEST_VERSION:  # only version 1 exists; future versions add their upgrade here
        raise ManifestError([{"problem": "unsupported_manifest_version", "version": version}])

    def bad(what: str) -> ManifestError:
        return ManifestError([{"problem": "malformed_manifest", "field": what}])

    def is_int(value: Any, minimum: int = 0) -> bool:  # SQLite INTEGER range; never an OverflowError later
        return isinstance(value, int) and not isinstance(value, bool) and minimum <= value <= _MAX_SQLITE_INT

    def matches(pattern: re.Pattern[str], value: Any) -> bool:
        return isinstance(value, str) and pattern.fullmatch(value) is not None

    if set(doc) - {"format", "version", "id_floors", "recordings", "segments"}:
        raise bad("top_level")
    floors = doc.get("id_floors", {})
    if not isinstance(floors, dict) or any(k not in AUTOINCREMENT_TABLES or not is_int(v) for k, v in floors.items()):
        raise bad("id_floors")
    recordings, segments = doc.get("recordings"), doc.get("segments")
    if not isinstance(recordings, list) or not isinstance(segments, list):
        raise bad("recordings/segments")
    if len(recordings) > MAX_MANIFEST_ENTRIES or len(segments) > MAX_MANIFEST_ENTRIES:
        raise bad("too_many_entries")
    for r in recordings:
        if (not isinstance(r, dict) or set(r) != {"recording_id", "erasure_id", "content_sha256"}
                or not matches(_RECORDING_ID, r["recording_id"])
                or not matches(_RECORDING_ERASURE_ID, r["erasure_id"])
                or not matches(_SHA256, r["content_sha256"])):
            raise bad("recordings[]")
    for s in segments:
        if (not isinstance(s, dict)
                or set(s) != {"recording_id", "segment_id", "erasure_id", "chunk_index", "start_ms", "end_ms"}
                or not matches(_RECORDING_ID, s["recording_id"]) or not matches(_ERASURE_ID, s["erasure_id"])
                or not is_int(s["segment_id"], 1) or not is_int(s["chunk_index"])
                or not is_int(s["start_ms"]) or not is_int(s["end_ms"]) or s["end_ms"] < s["start_ms"]):
            raise bad("segments[]")
    # Each identity appears once: a duplicate would make the result depend on entry order.
    for field, values in (
        ("recordings[].recording_id", [r["recording_id"] for r in recordings]),
        ("recordings[].erasure_id", [r["erasure_id"] for r in recordings]),
        ("segments[].segment_id", [s["segment_id"] for s in segments]),
        ("segments[].erasure_id", [s["erasure_id"] for s in segments]),
    ):
        if len(set(values)) != len(values):
            raise bad(f"duplicate {field}")
    return {"id_floors": floors, "recordings": recordings, "segments": segments}


def _raise_sequence_floor(conn: sqlite3.Connection, table: str, floor: int) -> None:
    if conn.execute("UPDATE sqlite_sequence SET seq = ? WHERE name = ? AND seq < ?", (floor, table, floor)).rowcount:
        return
    if conn.execute("SELECT 1 FROM sqlite_sequence WHERE name = ?", (table,)).fetchone() is None:
        conn.execute("INSERT INTO sqlite_sequence (name, seq) VALUES (?, ?)", (table, floor))


def apply_manifest(conn: sqlite3.Connection, doc: Any, *, now_ms: int) -> dict[str, Any]:
    """Re-applies a manifest to this (restored) database. Must run inside db.transaction().

    All or nothing: any entry whose identity does not match exactly, or that cannot be erased now,
    raises ManifestError (the caller's transaction rolls back) instead of guessing. Id high-water
    marks are raised first so no erased id is handed out again. A segment absent from this database
    gets a 'manifest_reservation' tombstone: its id stays reserved and its recording is never
    transcribed again. Returns a report of counts and ids (no text).
    """
    manifest = _migrate_manifest(doc)
    problems: list[dict[str, Any]] = []
    report: dict[str, Any] = {"segments_erased": [], "segments_reserved": [], "segments_already_erased": [],
                              "recordings_erased": [], "recordings_already_erased": [], "recordings_absent": []}
    # Segments are only ever deleted by an erasure, so an id this database already allocated must
    # still exist, be tombstoned, or belong to a recording-wide erasure. Anything else means the
    # manifest is not from this database's lineage: refuse rather than reserve.
    seq_row = conn.execute("SELECT seq FROM sqlite_sequence WHERE name = 'segments'").fetchone()
    allocated = max(seq_row[0] if seq_row else 0, conn.execute("SELECT COALESCE(MAX(id), 0) FROM segments").fetchone()[0])
    floors = dict(manifest["id_floors"])
    for s in manifest["segments"]:
        floors["segments"] = max(floors.get("segments", 0), s["segment_id"])
    for table, floor in floors.items():
        _raise_sequence_floor(conn, table, floor)

    for s in manifest["segments"]:
        rid, sid = s["recording_id"], s["segment_id"]
        ref = {"recording_id": rid, "segment_id": sid}
        existing = tombstone(conn, sid)
        if existing is not None:
            if existing["recording_id"] == rid:
                report["segments_already_erased"].append(ref)
            else:
                problems.append({**ref, "problem": "segment_id_tombstoned_for_other_recording"})
            continue
        row = conn.execute(
            """SELECT s.recording_id, s.start_ms, s.end_ms, c.chunk_index FROM segments AS s
               LEFT JOIN chunks AS c ON c.id = s.chunk_id WHERE s.id = ?""",
            (sid,),
        ).fetchone()
        if row is None:
            if conn.execute("SELECT 1 FROM transcript_erasures WHERE recording_id = ?", (rid,)).fetchone() is not None:
                report["segments_already_erased"].append(ref)
                continue
            lookalike = conn.execute(
                """SELECT 1 FROM segments AS x JOIN chunks AS c ON c.id = x.chunk_id
                   WHERE x.recording_id = ? AND c.chunk_index = ? AND x.start_ms = ? AND x.end_ms = ? LIMIT 1""",
                (rid, s["chunk_index"], s["start_ms"], s["end_ms"]),
            ).fetchone()
            if lookalike is not None:
                # Same place, different id: maybe the same words, maybe not. Never guess; an admin decides.
                problems.append({**ref, "problem": "segment_id_missing_but_offsets_match_another_segment"})
                continue
            if sid <= allocated:
                problems.append({**ref, "problem": "segment_id_allocated_here_but_missing"})
                continue
            conn.execute(  # backup predates the segment: reserve the id, hold the recording
                """INSERT INTO segment_erasures (segment_id, recording_id, erasure_id, origin, chunk_index,
                       start_ms, end_ms, erased_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (sid, rid, s["erasure_id"], ORIGIN_RESERVATION, s["chunk_index"], s["start_ms"], s["end_ms"], now_ms),
            )
            report["segments_reserved"].append(ref)
            continue
        if (row["recording_id"], row["chunk_index"], row["start_ms"], row["end_ms"]) != (
            rid, s["chunk_index"], s["start_ms"], s["end_ms"]
        ):
            problems.append({**ref, "problem": "segment_identity_mismatch"})  # never guess another row
            continue
        try:
            plan = build_plan(conn, rid, sid)
            _erase(conn, plan, now_ms=now_ms, token_id=None, erasure_id=s["erasure_id"])
        except ErasureError as exc:
            problems.append({**ref, "problem": exc.code})
            continue
        report["segments_erased"].append(ref)

    for r in manifest["recordings"]:
        rid = r["recording_id"]
        if transcript_erasure.erasure_marker(conn, rid) is not None:
            report["recordings_already_erased"].append(rid)
            continue
        row = conn.execute("SELECT content_sha256 FROM recordings WHERE id = ?", (rid,)).fetchone()
        if row is None:
            if conn.execute(
                "SELECT 1 FROM recordings WHERE content_sha256 = ? LIMIT 1", (r["content_sha256"],)
            ).fetchone() is not None:
                problems.append({"recording_id": rid, "problem": "content_matches_another_recording"})
            else:
                report["recordings_absent"].append(rid)
            continue
        if row["content_sha256"] != r["content_sha256"]:
            problems.append({"recording_id": rid, "problem": "recording_identity_mismatch"})
            continue
        try:
            plan = transcript_erasure.build_plan(conn, rid)
            transcript_erasure.confirm(conn, rid, plan.preview_token, now_ms=now_ms, token_id=None)
        except ErasureError as exc:
            problems.append({"recording_id": rid, "problem": exc.code})
            continue
        report["recordings_erased"].append(rid)

    if problems:
        raise ManifestError(problems)
    return report
