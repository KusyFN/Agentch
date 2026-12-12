"""Local follow-up dedupe ledger (FR-06.6 first slice, schema 13). Admin-only, local-only.

An admin explicitly *stages* one currently eligible follow-up so a later (not yet built, FR-06.7)
delivery step has a durable, deduplicated record to work from. This slice sends nothing: there is no
scheduler, adapter, channel, recipient, background service or "sent" status. GET /v1/follow-ups stays
read-only; it only gained the additive opaque ``evidence_key`` (change_key and dedupe are unchanged).

Stage (POST /v1/admin/tasks/{task_id}/follow-up-ledger), inside one BEGIN IMMEDIATE transaction:

1. The request repeats the task's current ``change_key``, ``evidence_key`` and source ``segment_id``
   as returned by GET /v1/follow-ups. The evidence key is recomputed in this transaction (see
   agentch.follow_up_evidence); it includes monotonic counters, so a poll taken before an ABA
   transition (complete -> reopen, cancel -> restore, review flip-flop, same-date due revalidation,
   owner reassignment) is refused even though its change_key and segment_id match again. Any
   difference is 409 ``stale_follow_up_key``; nothing is written.
2. The task must be ``accepted`` (409 ``task_not_accepted``) and must pass the exact polling gates
   (queries.list_follow_ups narrowed to this task) for the current local date in AGENTCH_TIMEZONE and
   the request's window (``overdue_days``/``due_within_days``, 0..30, default 7 like polling).
   Otherwise 409 ``follow_up_not_eligible`` with an advisory ``reason``.
3. The evidence key ('fev_' + SHA-256) covers task id, recording, source segment, due date/basis/
   reference, due clock revision (and the recording clock revision when the date depends on it),
   review state, reviewed revision version, the source segment's latest revision version, the
   cancellation revision and the task's follow-up generation counter. If the task's one unsuppressed entry has the same key and is not expired,
   it is returned unchanged (``changed: false``): repeats, retries and other connections never
   duplicate. Otherwise that entry is suppressed (``evidence_changed`` or ``expired``) and a new entry
   with a fresh random ``entry_id`` ('ful_' + 32 hex) is inserted.

Suppression is terminal and enforced by schema 13 triggers on the events themselves (see
db.LEDGER_SCHEMA), so a reopen, restore, re-accept or clear never reactivates an old entry.
Inspection (GET, admin scope) runs in db.read_snapshot (deferred, query_only, always rolled back: no
writer reservation) and rechecks every active entry against the current task, evidence key, gates and
date; it reports ``staged``, ``stale``, ``expired`` or ``suppressed``. ``expired`` is computed for the
current local date on every read and never persisted; only a later explicit stage suppresses the
expired entry (terminally) before inserting a new one.

Stored: ids, keys, dates, window sizes and revision numbers. Never task or transcript text, notes,
names, recipients, tokens (only the staging token's row id, never returned) or audio.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from agentch import queries
from agentch.follow_up_evidence import evidence_key as _evidence_key
from agentch.queries import follow_up_change_key
from agentch.recording_clock import due_needs_revalidation
from agentch.task_cancellation import is_canceled
from agentch.timeutil import iso_from_ms

DEFAULT_WINDOW_DAYS = 7
MAX_WINDOW_DAYS = 30
MAX_PAGE = 100

STATUS_STAGED = "staged"
STATUS_STALE = "stale"
STATUS_EXPIRED = "expired"
STATUS_SUPPRESSED = "suppressed"


class LedgerError(Exception):
    def __init__(self, status: int, code: str, message: str, reason: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.reason = reason


@dataclass(frozen=True)
class StageOutcome:
    entry: sqlite3.Row
    changed: bool


def _window(today: date, overdue_days: int, due_within_days: int) -> tuple[str, str]:
    return (today - timedelta(days=overdue_days)).isoformat(), (today + timedelta(days=due_within_days)).isoformat()


def _passes_gates(conn: sqlite3.Connection, task_id: int, today: date, overdue_days: int, due_within_days: int) -> bool:
    earliest, latest = _window(today, overdue_days, due_within_days)
    return bool(queries.list_follow_ups(conn, earliest_due=earliest, latest_due=latest, after=None, limit=1,
                                        task_id=task_id))


def _ineligible_reason(task: sqlite3.Row, today: date, overdue_days: int, due_within_days: int) -> str:
    """Advisory reason only; eligibility itself is always decided by the polling SQL gates."""
    from agentch.api.views import follow_up_hold  # deferred: agentch.api imports this module

    if is_canceled(task):
        return "canceled"
    if task["completed_at_ms"] is not None:
        return "completed"
    if task["review_state"] != "accepted":
        return "not_accepted"
    if task["commitment"] != "explicit":
        return "uncertain_commitment"
    hold = follow_up_hold(task)
    if hold is not None:
        return hold
    if task["due_date"] is None or task["due_date_basis"] not in queries.TRUSTED_DUE_BASES:
        return "untrusted_due_date"
    if task["due_date_basis"] == "relative_to_recording_time" and task["due_date_reference"] != "chunk_local_date":
        return "untrusted_due_date"
    if due_needs_revalidation(task):
        return "due_needs_revalidation"
    earliest, latest = _window(today, overdue_days, due_within_days)
    if not earliest <= task["due_date"] <= latest:
        return "outside_window"
    return "not_eligible"


def _is_expired(entry: sqlite3.Row, today: date) -> bool:
    return today > date.fromisoformat(entry["due_date"]) + timedelta(days=entry["overdue_days"])


def _active_entry(conn: sqlite3.Connection, task_id: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM follow_up_ledger WHERE task_id = ? AND suppression_reason IS NULL", (task_id,)
    ).fetchone()


def get_entry(conn: sqlite3.Connection, entry_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM follow_up_ledger WHERE entry_id = ?", (entry_id,)).fetchone()


def stage(
    conn: sqlite3.Connection,
    task_id: int,
    *,
    change_key: str,
    evidence_key: str,
    segment_id: int,
    today: date,
    overdue_days: int,
    due_within_days: int,
    now_ms: int,
    token_id: int | None,
) -> StageOutcome:
    """Must run inside db.transaction() (BEGIN IMMEDIATE): checks and the write commit together."""
    for value in (segment_id, overdue_days, due_within_days):
        if type(value) is not int:
            raise TypeError("segment_id and window sizes must be ints")
    if type(evidence_key) is not str:
        raise TypeError("evidence_key must be a str")
    if not (0 <= overdue_days <= MAX_WINDOW_DAYS and 0 <= due_within_days <= MAX_WINDOW_DAYS):
        raise ValueError("window sizes must be 0..30")
    task = queries.get_task(conn, task_id)
    if task is None:
        raise LedgerError(404, "task_not_found", "No task candidate with this id.")
    # Recomputed from this transaction's snapshot: the change_key alone can match again after an ABA
    # transition (cancel -> restore, complete -> reopen, review flip-flop), the evidence key cannot.
    key = _evidence_key(task)
    if segment_id != task["segment_id"] or change_key != follow_up_change_key(task) or evidence_key != key:
        raise LedgerError(
            409, "stale_follow_up_key",
            "change_key, evidence_key or segment_id is not the task's current value; poll /v1/follow-ups again.",
        )
    if task["review_state"] != "accepted":
        raise LedgerError(409, "task_not_accepted", "Only accepted tasks can be staged; accept the task first.")
    if not _passes_gates(conn, task_id, today, overdue_days, due_within_days):
        raise LedgerError(
            409, "follow_up_not_eligible", "The task is not a current follow-up; nothing was staged.",
            _ineligible_reason(task, today, overdue_days, due_within_days),
        )
    active = _active_entry(conn, task_id)
    if active is not None:
        if active["evidence_key"] == key and not _is_expired(active, today):
            return StageOutcome(entry=active, changed=False)
        reason = "expired" if active["evidence_key"] == key else "evidence_changed"
        conn.execute(
            "UPDATE follow_up_ledger SET suppression_reason = ? WHERE id = ? AND suppression_reason IS NULL",
            (reason, active["id"]),
        )
    conn.execute(
        """INSERT INTO follow_up_ledger (entry_id, task_id, recording_id, segment_id, evidence_key, change_key,
               due_date, staged_local_date, overdue_days, due_within_days, source_revision_version,
               cancellation_revision, due_clock_revision, staged_at_ms, staged_by_token_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (f"ful_{uuid.uuid4().hex}", task_id, task["recording_id"], task["segment_id"], key, change_key,
         task["due_date"], today.isoformat(), overdue_days, due_within_days, task["revision_version"] or 0,
         task["cancellation_revision"] or 0, task["due_clock_revision"], now_ms, token_id),
    )
    entry = _active_entry(conn, task_id)
    assert entry is not None
    return StageOutcome(entry=entry, changed=True)


def recheck(conn: sqlite3.Connection, entry: sqlite3.Row, today: date) -> tuple[str, str | None]:
    """Read-only recheck of one entry: (status, reason). Never writes."""
    if entry["suppression_reason"] is not None:
        return STATUS_SUPPRESSED, entry["suppression_reason"]
    if _is_expired(entry, today):
        return STATUS_EXPIRED, "expired"
    task = queries.get_task(conn, entry["task_id"])
    if task is None:  # unreachable while the foreign key cascades; fail closed anyway
        return STATUS_STALE, "task_missing"
    if _evidence_key(task) != entry["evidence_key"]:
        return STATUS_STALE, "evidence_changed"
    if not _passes_gates(conn, entry["task_id"], today, entry["overdue_days"], entry["due_within_days"]):
        return STATUS_STALE, _ineligible_reason(task, today, entry["overdue_days"], entry["due_within_days"])
    return STATUS_STAGED, None


def entry_view(conn: sqlite3.Connection, entry: sqlite3.Row, today: date) -> dict[str, Any]:
    """Admin-only view: ids, keys and bounded metadata. No text, notes, names or token."""
    status, reason = recheck(conn, entry, today)
    return {
        "entry_id": entry["entry_id"],
        "task_id": entry["task_id"],
        "source": {"recording_id": entry["recording_id"], "segment_id": entry["segment_id"]},
        "change_key": entry["change_key"],
        "evidence_key": entry["evidence_key"],
        "due_date": entry["due_date"],
        "staged": {
            "at": iso_from_ms(entry["staged_at_ms"]),
            "local_date": entry["staged_local_date"],
            "overdue_days": entry["overdue_days"],
            "due_within_days": entry["due_within_days"],
        },
        "basis": {
            "source_revision_version": entry["source_revision_version"],
            "cancellation_revision": entry["cancellation_revision"],
            "due_clock_revision": entry["due_clock_revision"],
        },
        # Rechecked on every read for the local date below.
        "status": status,
        "status_reason": reason,
        "checked_local_date": today.isoformat(),
        # This slice never sends anything (FR-06.7 is not implemented).
        "delivery": "not_implemented",
    }


def list_entries(
    conn: sqlite3.Connection, *, task_id: int | None, after_id: int | None, limit: int
) -> list[sqlite3.Row]:
    if not 1 <= limit <= MAX_PAGE + 1:
        raise ValueError("limit out of range")
    clauses, params = ["1 = 1"], []
    if task_id is not None:
        clauses.append("task_id = ?")
        params.append(task_id)
    if after_id is not None:
        clauses.append("id > ?")
        params.append(after_id)
    return conn.execute(
        f"SELECT * FROM follow_up_ledger WHERE {' AND '.join(clauses)} ORDER BY id LIMIT ?", [*params, limit]
    ).fetchall()
