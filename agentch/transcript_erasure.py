"""Recording-wide transcript erasure (FR-07): an explicit admin text deletion, not audio deletion.

Two steps, both admin scope and both POST (no GET ever deletes):

1. preview: counts what would be deleted and returns an opaque preview_token. The token is a
   SHA-256 fingerprint over the recording id, its status, its job state, the recording's
   transcript_mutations counter and the ids/versions (never the text, notes or names) of every
   row that would be deleted. The counter is bumped by triggers on every insert, update or delete
   of a deletable row, so a note-only or name-only edit within the same millisecond still yields
   a different token; it never decreases, so an earlier token cannot become valid again by
   reverting a value. It contains no time, so an unchanged recording keeps the same token.
   Rows of this recording linked to a segment of another recording (or vice versa) are refused
   with 409 inconsistent_transcript_links; neither recording is changed.
2. confirm: inside one BEGIN IMMEDIATE transaction the fingerprint is recomputed and compared;
   a mismatch is 409 and nothing is deleted. On match the rows are deleted and one marker row
   is inserted into transcript_erasures. Any failure rolls the whole transaction back.

A repeated confirm for an already erased recording returns the existing marker (changed: false).
There is no restore operation. Database triggers (db.SCHEMA) refuse any later insert of segments,
revisions, tasks or speaker slots for an erased recording, so no worker, retry, dedup or admin
route can repopulate it.

Only recordings with status 'transcribed' whose job (if any) is 'succeeded' are eligible: such a
job is never claimed again and /jobs/{id}/retry refuses transcribed recordings. Queued, processing
and failed recordings are refused (failed jobs can be retried and could republish text).

Deleted per recording: task_due_revalidations and task_cancellation_events (incl. private cancel
/restore reasons; schema 12, counted with their tasks) and follow_up_ledger entries (schema 13, ids and
keys only, counted with their tasks) of its tasks, transcript_comparisons (schema 14; admin-entered
alternate text and notes, in the fingerprint but not in the reported counts), task_candidates (incl. review and
completion notes), segment_revisions (incl. admin notes), segment_chunk_speakers (schema 16; ids and
chunk-local ordinals, in the fingerprint but not in the reported counts), segments, recording_speakers (labels
and admin-entered display names). Kept: the recordings row, audio_files and audio on disk with
their unchanged retention deadlines, chunks, jobs, usage_events, recording_clock_revisions
(its private reason is clock metadata, not transcript text), api_tokens and segment_erasures
tombstones of earlier per-segment erasures (agentch.segment_erasure; identity only, no text).
"""

from __future__ import annotations

import hashlib
import hmac
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any

from agentch.timeutil import iso_from_ms

FINGERPRINT_VERSION = b"agentch-transcript-erasure-v2"  # v2 adds the mutation counter
ELIGIBLE_RECORDING_STATUS = "transcribed"
ELIGIBLE_JOB_STATUS = "succeeded"


class ErasureError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ErasurePlan:
    recording_id: str
    preview_token: str
    segments: int
    revisions: int
    tasks: int
    due_revalidations: int
    speakers: int

    def counts(self) -> dict[str, int]:
        return {
            "segments": self.segments,
            "segment_revisions": self.revisions,
            "tasks": self.tasks,
            "task_due_revalidations": self.due_revalidations,
            "speakers": self.speakers,
        }


# Each query streams (id-like, state-like) tuples in a fixed order; text columns are never read.
_FINGERPRINT_QUERIES = (
    ("segments", "SELECT id, chunk_id, start_ms, end_ms, speaker_label FROM segments WHERE recording_id = ? ORDER BY id"),
    ("revisions", "SELECT id, segment_id, version, action FROM segment_revisions WHERE recording_id = ? ORDER BY id"),
    ("tasks", """SELECT id, segment_id, review_state, reviewed_at_ms, completed_at_ms, review_evidence_version,
                        due_clock_revision FROM task_candidates WHERE recording_id = ? ORDER BY id"""),
    ("due_revalidations", """SELECT v.id, v.task_id FROM task_due_revalidations AS v
                             JOIN task_candidates AS t ON t.id = v.task_id WHERE t.recording_id = ? ORDER BY v.id"""),
    ("speakers", """SELECT label, speaker_id, is_self, name_updated_at_ms FROM recording_speakers
                    WHERE recording_id = ? ORDER BY label"""),
    # Schema 12: cancel/restore events (with private reasons) of this recording's tasks.
    ("task_cancellations", """SELECT e.id, e.task_id, e.revision, e.action FROM task_cancellation_events AS e
                              WHERE e.recording_id = ?1 OR e.task_id IN
                                  (SELECT id FROM task_candidates WHERE recording_id = ?1) ORDER BY e.id"""),
    # Schema 13: follow-up ledger entries (ids/keys only) of this recording's tasks.
    ("follow_up_ledger", """SELECT f.id, f.task_id, f.evidence_key, f.suppression_reason FROM follow_up_ledger AS f
                            WHERE f.recording_id = ?1 OR f.task_id IN
                                (SELECT id FROM task_candidates WHERE recording_id = ?1) ORDER BY f.id"""),
    # Schema 14: admin comparison artifacts (ids/versions only) of this recording's segments.
    ("transcript_comparisons", """SELECT c.id, c.segment_id, c.source_revision_version FROM transcript_comparisons AS c
                                  WHERE c.recording_id = ?1 OR c.segment_id IN
                                      (SELECT id FROM segments WHERE recording_id = ?1) ORDER BY c.id"""),
    # Schema 16: chunk-local provider speakers (ids/ordinals only) of this recording's segments.
    ("chunk_speakers", """SELECT k.segment_id, k.chunk_id, k.ordinal FROM segment_chunk_speakers AS k
                          WHERE k.recording_id = ?1 OR k.segment_id IN
                              (SELECT id FROM segments WHERE recording_id = ?1) ORDER BY k.segment_id"""),
    # Schema 17: confirmed-person links (ids only) of this recording's slots.
    ("person_links", """SELECT label, speaker_id, person_id, linked_at_ms FROM recording_speaker_people
                        WHERE recording_id = ? ORDER BY label"""),
)


# Logically inconsistent legacy links (never written by this codebase). Each returns a row when a
# revision or task labelled with one recording cites a segment of another, in either direction.
# Erasure refuses such a recording instead of deleting rows labelled with another recording.
_CROSS_LINK_QUERIES = (
    """SELECT 1 FROM segments AS s JOIN segment_revisions AS r ON r.segment_id = s.id
       WHERE s.recording_id = ?1 AND r.recording_id IS NOT s.recording_id LIMIT 1""",
    """SELECT 1 FROM segment_revisions AS r JOIN segments AS s ON s.id = r.segment_id
       WHERE r.recording_id = ?1 AND s.recording_id IS NOT r.recording_id LIMIT 1""",
    """SELECT 1 FROM segments AS s JOIN task_candidates AS t ON t.segment_id = s.id
       WHERE s.recording_id = ?1 AND t.recording_id IS NOT s.recording_id LIMIT 1""",
    """SELECT 1 FROM task_candidates AS t JOIN segments AS s ON s.id = t.segment_id
       WHERE t.recording_id = ?1 AND s.recording_id IS NOT t.recording_id LIMIT 1""",
    # Schema 12: a cancel/restore event whose copied recording_id differs from its task's recording.
    # Confirm deletes events by recording_id OR task, so such a row would make another recording's
    # task silently lose (or reopen from) its cancellation state.
    """SELECT 1 FROM task_cancellation_events AS e JOIN task_candidates AS t ON t.id = e.task_id
       WHERE e.recording_id = ?1 AND t.recording_id IS NOT ?1 LIMIT 1""",
    """SELECT 1 FROM task_cancellation_events AS e JOIN task_candidates AS t ON t.id = e.task_id
       WHERE t.recording_id = ?1 AND e.recording_id IS NOT ?1 LIMIT 1""",
    # Schema 13: a ledger entry whose copied recording/segment differs from its task's.
    """SELECT 1 FROM follow_up_ledger AS f JOIN task_candidates AS t ON t.id = f.task_id
       WHERE (f.recording_id = ?1 OR t.recording_id = ?1)
             AND (f.recording_id IS NOT t.recording_id OR f.segment_id IS NOT t.segment_id) LIMIT 1""",
    # Schema 14: a comparison whose copied recording differs from its segment's (the guard prevents it).
    """SELECT 1 FROM transcript_comparisons AS c JOIN segments AS s ON s.id = c.segment_id
       WHERE (c.recording_id = ?1 OR s.recording_id = ?1) AND c.recording_id IS NOT s.recording_id LIMIT 1""",
    # Schema 16: a chunk speaker whose copied recording differs from its segment's (the guard prevents it).
    """SELECT 1 FROM segment_chunk_speakers AS k JOIN segments AS s ON s.id = k.segment_id
       WHERE (k.recording_id = ?1 OR s.recording_id = ?1) AND k.recording_id IS NOT s.recording_id LIMIT 1""",
)


def erasure_marker(conn: sqlite3.Connection, recording_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM transcript_erasures WHERE recording_id = ?", (recording_id,)).fetchone()


def marker_view(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "erasure_id": row["erasure_id"],
        "erased_at": iso_from_ms(row["erased_at_ms"]),
        "erased_counts": {
            "segments": row["segments_erased"],
            "segment_revisions": row["revisions_erased"],
            "tasks": row["tasks_erased"],
            "task_due_revalidations": row["due_revalidations_erased"],
            "speakers": row["speakers_erased"],
        },
    }


def require_erasable_recording(conn: sqlite3.Connection, recording_id: str) -> tuple[str, str]:
    """Shared eligibility of recording-wide and per-segment erasure.

    Returns (recording status, job status or '-'). Raises ErasureError when the recording is missing,
    its whole transcript is already erased, or its job may still publish or be retried.
    """
    recording = conn.execute("SELECT status FROM recordings WHERE id = ?", (recording_id,)).fetchone()
    if recording is None:
        raise ErasureError(404, "recording_not_found", "No recording with this id.")
    if erasure_marker(conn, recording_id) is not None:
        raise ErasureError(409, "transcript_already_erased", "The transcript of this recording is already erased.")
    job = conn.execute(
        "SELECT status, inflight_chunk_id FROM jobs WHERE recording_id = ?", (recording_id,)
    ).fetchone()
    if recording["status"] != ELIGIBLE_RECORDING_STATUS or (
        job is not None and (job["status"] != ELIGIBLE_JOB_STATUS or job["inflight_chunk_id"] is not None)
    ):
        raise ErasureError(
            409, "recording_not_erasable",
            "Only successfully transcribed recordings whose job has finished can be erased; queued, processing "
            "and failed recordings (whose jobs may still publish or be retried) are refused.",
        )
    return recording["status"], job["status"] if job else "-"


def mutation_counter(conn: sqlite3.Connection, recording_id: str) -> int:
    row = conn.execute("SELECT counter FROM transcript_mutations WHERE recording_id = ?", (recording_id,)).fetchone()
    return row["counter"] if row else 0


def build_plan(conn: sqlite3.Connection, recording_id: str) -> ErasurePlan:
    """Raises ErasureError when the recording is missing, already erased or not in a safe state."""
    recording_status, job_status = require_erasable_recording(conn, recording_id)
    for sql in _CROSS_LINK_QUERIES:
        if conn.execute(sql, (recording_id,)).fetchone() is not None:
            raise ErasureError(
                409, "inconsistent_transcript_links",
                "Some transcript rows of this recording are linked to another recording; nothing was "
                "erased. Repair the inconsistent rows first.",
            )
    digest = hashlib.sha256()
    digest.update(FINGERPRINT_VERSION)
    for part in (recording_id, recording_status, job_status, str(mutation_counter(conn, recording_id))):
        digest.update(b"\x1f" + part.encode())
    counts: dict[str, int] = {}
    for name, sql in _FINGERPRINT_QUERIES:
        digest.update(b"\x1e" + name.encode())
        count = 0
        for row in conn.execute(sql, (recording_id,)):  # streamed, never materialized
            digest.update(repr(tuple(row)).encode() + b"\n")
            count += 1
        counts[name] = count
    return ErasurePlan(
        recording_id=recording_id, preview_token="tep_" + digest.hexdigest(), segments=counts["segments"],
        revisions=counts["revisions"], tasks=counts["tasks"], due_revalidations=counts["due_revalidations"],
        speakers=counts["speakers"],
    )


def confirm(
    conn: sqlite3.Connection, recording_id: str, preview_token: str, *, now_ms: int, token_id: int | None
) -> tuple[sqlite3.Row, bool]:
    """Must run inside db.transaction(). Returns (marker row, changed)."""
    existing = erasure_marker(conn, recording_id)
    if existing is not None:
        return existing, False
    plan = build_plan(conn, recording_id)
    if not hmac.compare_digest(plan.preview_token, preview_token):
        raise ErasureError(
            409, "stale_preview", "The recording changed since the preview (or the token is wrong); preview again."
        )
    conn.execute(
        """DELETE FROM task_due_revalidations WHERE task_id IN
               (SELECT id FROM task_candidates WHERE recording_id = ?)""",
        (recording_id,),
    )
    # Explicit, before the tasks (ON DELETE CASCADE is only a backstop): cancel/restore events and
    # their private reasons go with the tasks they belong to.
    conn.execute(
        """DELETE FROM task_cancellation_events WHERE recording_id = ?1 OR task_id IN
               (SELECT id FROM task_candidates WHERE recording_id = ?1)""",
        (recording_id,),
    )
    # Schema 13: staged follow-up ledger entries go with their tasks (explicit; CASCADE is a backstop).
    conn.execute(
        """DELETE FROM follow_up_ledger WHERE recording_id = ?1 OR task_id IN
               (SELECT id FROM task_candidates WHERE recording_id = ?1)""",
        (recording_id,),
    )
    conn.execute("DELETE FROM task_candidates WHERE recording_id = ?", (recording_id,))
    # Schema 14: admin comparison text and notes go with their segments (explicit; CASCADE is a backstop).
    conn.execute(
        """DELETE FROM transcript_comparisons WHERE recording_id = ?1 OR segment_id IN
               (SELECT id FROM segments WHERE recording_id = ?1)""",
        (recording_id,),
    )
    conn.execute("DELETE FROM segment_revisions WHERE recording_id = ?", (recording_id,))
    # Schema 16: chunk-local provider speakers go with their segments (explicit; CASCADE is a backstop).
    conn.execute(
        """DELETE FROM segment_chunk_speakers WHERE recording_id = ?1 OR segment_id IN
               (SELECT id FROM segments WHERE recording_id = ?1)""",
        (recording_id,),
    )
    # Schema 18: voice reference intents go with their segments (explicit; CASCADE is a backstop). They hold ids
    # and offsets only; any intent change bumps the mutation counter, which the preview token covers.
    conn.execute(
        """DELETE FROM voice_reference_intents WHERE recording_id = ?1 OR segment_id IN
               (SELECT id FROM segments WHERE recording_id = ?1)""",
        (recording_id,),
    )
    # Rows of another recording that point at these segments were refused by build_plan, so a
    # remaining foreign key reference here fails the statement and rolls everything back.
    conn.execute("DELETE FROM segments WHERE recording_id = ?", (recording_id,))
    # Schema 17: confirmed-person links of these slots go with the slots (explicit; CASCADE is a backstop).
    # The people themselves are not transcript-derived and stay in the registry.
    conn.execute("DELETE FROM recording_speaker_people WHERE recording_id = ?", (recording_id,))
    conn.execute("DELETE FROM recording_speakers WHERE recording_id = ?", (recording_id,))
    conn.execute(
        """INSERT INTO transcript_erasures (recording_id, erasure_id, erased_at_ms, segments_erased, revisions_erased,
               tasks_erased, due_revalidations_erased, speakers_erased, created_by_token_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (recording_id, f"era_{uuid.uuid4().hex}", now_ms, plan.segments, plan.revisions, plan.tasks,
         plan.due_revalidations, plan.speakers, token_id),
    )
    marker = erasure_marker(conn, recording_id)
    assert marker is not None
    return marker, True
