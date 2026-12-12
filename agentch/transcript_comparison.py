"""Admin transcript comparison artifacts (FR-03.4 comparison slice; FR-03.4 stays PARTIAL).

An administrator explicitly registers alternate text for ONE existing segment and reads it side by side
with that segment's immutable machine text and its current (machine or human-corrected) text. This is NOT
a re-transcription: Agentch never produced the alternate text, calls no provider, starts no worker, reads
no audio, records no cost and notifies nobody. The alternate text is never adopted: segments, revisions,
tasks, search, follow-ups, read-scope views and MCP never see it. Its name ("label") is whatever the admin
typed; the kind is always ``admin_supplied_alternate_text`` and nothing marks it as AI output or verified.

Snapshot policy: a comparison records the segment's latest revision version at registration. A request
must name that version (``expected_revision_version``); a mismatch is 409 and nothing is written. At most
one comparison exists per (segment, revision version): an identical replay returns it with changed=False,
a different body is 409 ``comparison_exists``. When the segment is corrected or a correction is cleared
later, the comparison is shown as stale (``stale_reason: source_revised``) and a new one may be registered
for the new version. Rows are immutable and are deleted only with their segment (per-segment, recording-wide
or manifest erasure); an erased segment or recording refuses new rows (database guard).
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass

from agentch import queries

KIND = "transcript_comparison"
CANDIDATE_KIND = "admin_supplied_alternate_text"
MAX_PAGE = 20
NOTICE = (
    "Comparison artifact only. The alternate text was entered by an administrator; Agentch did not "
    "re-transcribe anything, did not verify it, and never uses it for search, tasks, follow-ups or citations. "
    "The original and current texts are unchanged."
)


class ComparisonError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Registration:
    row: sqlite3.Row
    changed: bool


def _erased(conn: sqlite3.Connection, recording_id: str, segment_id: int) -> bool:
    return (
        conn.execute("SELECT 1 FROM transcript_erasures WHERE recording_id = ?", (recording_id,)).fetchone() is not None
        or conn.execute("SELECT 1 FROM segment_erasures WHERE segment_id = ?", (segment_id,)).fetchone() is not None
    )


def _require_segment(conn: sqlite3.Connection, recording_id: str, segment_id: int) -> None:
    if conn.execute("SELECT 1 FROM recordings WHERE id = ?", (recording_id,)).fetchone() is None:
        raise ComparisonError(404, "recording_not_found", "No recording with this id.")
    if _erased(conn, recording_id, segment_id):
        # An erased segment's (or recording's) id stays erased; nothing is ever attached to it again.
        tomb = conn.execute("SELECT recording_id FROM segment_erasures WHERE segment_id = ?", (segment_id,)).fetchone()
        if tomb is None or tomb["recording_id"] == recording_id:
            raise ComparisonError(409, "segment_erased", "This segment (or its recording's transcript) was erased.")
    if conn.execute(
        "SELECT 1 FROM segments WHERE id = ? AND recording_id = ?", (segment_id, recording_id)
    ).fetchone() is None:
        raise ComparisonError(404, "segment_not_found", "This recording has no segment with that id.")


def register(
    conn: sqlite3.Connection, recording_id: str, segment_id: int, *, label: str, text: str, note: str | None,
    expected_revision_version: int, now_ms: int, token_id: int | None,
) -> Registration:
    """Must run inside db.transaction(). Writes at most one transcript_comparisons row and nothing else."""
    if type(expected_revision_version) is not int or expected_revision_version < 0:
        raise ValueError("expected_revision_version must be a non-negative integer")
    _require_segment(conn, recording_id, segment_id)
    if conn.execute(
        "SELECT 1 FROM segment_erasures WHERE recording_id = ? LIMIT 1", (recording_id,)
    ).fetchone() is not None:
        # Recording-wide recomputation hold: once any segment is erased, no new alternate text is attached
        # to this recording. Existing comparisons of unaffected segments stay readable.
        raise ComparisonError(
            409, "segment_erasure_hold", "A segment of this recording was erased; no new comparison is registered."
        )
    current = queries.latest_revision_version(conn, segment_id)
    if expected_revision_version != current:
        raise ComparisonError(
            409, "revision_conflict",
            f"The segment is at history version {current}, not {expected_revision_version}; read it again.",
        )
    existing = conn.execute(
        "SELECT * FROM transcript_comparisons WHERE segment_id = ? AND source_revision_version = ?",
        (segment_id, current),
    ).fetchone()
    if existing is not None:
        if (existing["recording_id"], existing["label"], existing["text"], existing["note"]) == (
            recording_id, label, text, note
        ):
            return Registration(existing, False)  # identical replay
        raise ComparisonError(
            409, "comparison_exists",
            "A different comparison is already registered for this segment at this history version; "
            "only one comparison per source version is kept.",
        )
    comparison_id = f"tcm_{uuid.uuid4().hex}"
    conn.execute(
        """INSERT INTO transcript_comparisons (comparison_id, recording_id, segment_id, source_revision_version,
               label, text, note, created_at_ms, created_by_token_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (comparison_id, recording_id, segment_id, current, label, text, note, now_ms, token_id),
    )
    row = get(conn, comparison_id)
    assert row is not None
    return Registration(row, True)


def get(conn: sqlite3.Connection, comparison_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM transcript_comparisons WHERE comparison_id = ?", (comparison_id,)).fetchone()


def list_for_segment(
    conn: sqlite3.Connection, recording_id: str, segment_id: int, *, after_id: int | None, limit: int
) -> list[sqlite3.Row]:
    """Oldest first, keyset-paginated by the internal row id. Raises ComparisonError when the segment is gone."""
    _require_segment(conn, recording_id, segment_id)
    return conn.execute(
        """SELECT * FROM transcript_comparisons WHERE recording_id = ? AND segment_id = ? AND id > ?
           ORDER BY id LIMIT ?""",
        (recording_id, segment_id, after_id or 0, limit),
    ).fetchall()
