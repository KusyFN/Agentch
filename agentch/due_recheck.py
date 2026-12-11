"""Operator-run correction of due dates extracted before schema version 4.

Before schema 4, "明日" and "12月15日" were resolved against the local date of the
recording START, even for speech in a chunk spoken after local midnight. Those rows
have task_candidates.due_date_reference = NULL and are excluded from the follow-up
queue until this correction re-derives them with the same per-chunk rule the worker
now uses (agentch.task_extraction.chunk_reference_date).

The correction is separate from the schema migration because it needs the configured
timezone (AGENTCH_TIMEZONE), which the migration does not have.

Only the derived columns due_date, due_date_basis and due_date_reference change. The
row id, text, due_text, citation, owner, review state and completion are never
touched, and rows with an explicit ISO date or no recording-date dependency are left
as they are. Rows already rechecked (due_date_reference IS NOT NULL) are skipped, so
running it again changes nothing.
"""

from __future__ import annotations

import logging
import sqlite3
import unicodedata
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from agentch.db import transaction
from agentch.task_extraction import DueReference, chunk_reference_date, find_due

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DueRecheckReport:
    examined: int
    unchanged_date: int
    changed_date: int
    cleared_date: int
    skipped: int  # due expression no longer re-detected identically; left untouched for review


def recheck_legacy_due_dates(conn: sqlite3.Connection, tz: ZoneInfo) -> DueRecheckReport:
    rows = conn.execute(
        """SELECT t.id, t.text, t.due_text, t.due_date, r.occurred_at_ms, r.recorded_at_trusted,
                  c.start_ms AS chunk_start_ms, c.end_ms AS chunk_end_ms
           FROM task_candidates AS t
           JOIN segments AS s ON s.id = t.segment_id
           JOIN chunks AS c ON c.id = s.chunk_id
           JOIN recordings AS r ON r.id = t.recording_id
           WHERE t.due_date_reference IS NULL AND t.due_text IS NOT NULL
             AND t.due_date_basis IN ('relative_to_recording_time', 'month_day_year_inferred')
           ORDER BY t.id"""
    ).fetchall()
    unchanged = changed = cleared = skipped = 0
    with transaction(conn):
        for row in rows:
            reference = DueReference(row["occurred_at_ms"], bool(row["recorded_at_trusted"]), tz)
            reference_date = chunk_reference_date(reference, row["chunk_start_ms"], row["chunk_end_ms"])
            due = find_due(unicodedata.normalize("NFKC", row["text"]), reference_date)
            if due.reference is None:
                continue  # explicit ISO date, vague phrase: does not depend on the recording date
            if due.text != row["due_text"]:
                skipped += 1
                logger.warning("task %s: due expression not re-detected; left unchanged", row["id"])
                continue
            new_date = due.date.isoformat() if due.date else None
            if new_date is None and row["due_date"] is not None:
                cleared += 1
            elif new_date != row["due_date"]:
                changed += 1
            else:
                unchanged += 1
            if new_date != row["due_date"]:
                logger.info("task %s: due_date %s -> %s (%s)", row["id"], row["due_date"], new_date, due.reference)
            conn.execute(
                """UPDATE task_candidates SET due_date = ?, due_date_basis = ?, due_date_reference = ?
                   WHERE id = ? AND due_date_reference IS NULL""",
                (new_date, due.basis, due.reference, row["id"]),
            )
    return DueRecheckReport(
        examined=len(rows), unchanged_date=unchanged, changed_date=changed, cleared_date=cleared, skipped=skipped
    )
