"""Opaque follow-up evidence key (schema 13). Neutral module: imported by the polling view and the ledger,
and imports neither, so there is no import cycle.

The key is an optimistic snapshot of everything a follow-up's validity depends on. Polling returns it
(additive ``evidence_key`` field; ``change_key`` and its dedupe meaning are unchanged) and staging
recomputes and compares it inside the write transaction.

Monotonic parts make ABA sequences visible: ``follow_up_generation`` (bumped by a trigger on every
actual change of review state, completion, review evidence version, commitment, owner label, due
fields or source; see db.LEDGER_SCHEMA), the cancellation revision and the source segment's latest
revision version. Ledger inserts and suppressions are deliberately not part of it, so an identical
replay right after staging still matches the entry it created.

Only ids, dates, enum values and counters are hashed; never text, notes, names or recipients. The
owner's label is covered through the generation counter, not hashed directly. The recording-level
"self" speaker marker is excluded on purpose: it relabels a speaker slot for the whole recording and
does not change who owns the task, the due date or the source citation.
"""

from __future__ import annotations

import hashlib
import sqlite3

from agentch.recording_clock import due_depends_on_clock

EVIDENCE_VERSION = b"agentch-follow-up-evidence-v2"


def evidence_key(task: sqlite3.Row) -> str:
    """'fev_' + SHA-256 for a queries._TASK_SELECT row (queries.get_task / list_follow_ups)."""
    basis = (
        task["id"], task["recording_id"], task["segment_id"], task["commitment"], task["due_date"],
        task["due_date_basis"], task["due_date_reference"], task["due_clock_revision"],
        task["clock_revision"] if due_depends_on_clock(task) else None,
        task["review_state"], task["review_evidence_version"], task["revision_version"] or 0,
        task["cancellation_revision"] or 0, task["completed_at_ms"] is None, task["follow_up_generation"],
    )
    return "fev_" + hashlib.sha256(EVIDENCE_VERSION + b"\x1f" + repr(basis).encode()).hexdigest()
