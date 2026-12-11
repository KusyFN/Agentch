"""Explicit admin cancellation and restore of existing task candidates (FR-06.4 slice, schema 12).

Cancellation means "this candidate no longer needs doing" (plans changed, withdrawn, superseded). It
is not a review decision (dismissed = "this was never a real task") and not completion ("the work
was done"). It is an append-only event log, ``task_cancellation_events``; the latest event decides
the state: no event or 'restore' = active, 'cancel' = canceled. Nothing is ever automatic.

Transition rules (checked here inside the caller's BEGIN IMMEDIATE transaction and again by the
schema 12 guard trigger, so no other writer can bypass them):

- Every change carries the ``expected_revision`` the admin saw (``cancellation.revision`` of the
  task, 0 = never changed). A different value is 409 ``task_cancellation_conflict`` and nothing is
  written, so two admins can never both append from the same state.
- cancel: allowed for an open (not completed) task whose review state is pending or accepted.
  A completed task is refused (409 ``task_completed``: completed work is not canceled; reopen it
  first if it was not actually done) and a dismissed task is refused (409 ``task_dismissed``: it is
  already out of every open list). Cancelling an already canceled task appends nothing
  (``changed: false``).
- restore: only clears a cancellation. Restoring an active task appends nothing (``changed:
  false``). It does not touch review state, review notes, completion, due date, due clock revision,
  the reviewed transcript revision or the task text, so every other guard (needs_recheck,
  correction_in_force, due revalidation, trusted due basis, dismissed, completed) still applies and
  a restored task reappears in follow-ups only when it is valid on its own.
- While canceled, review (PATCH) and completion (PUT) are refused with 409 ``task_canceled``; the
  schema trigger task_cancellation_freezes_task also refuses changing review_state or
  completed_at_ms. Transcript corrections and due revalidation stay possible and never un-cancel.

Neither operation changes ``task_candidates``: original task wording, citation, due fields,
completion and the review evidence link are exactly as before, so stale or corrected evidence is
never treated as fresh by a cancel or restore.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from agentch.textutil import clean_text
from agentch.timeutil import iso_from_ms

ACTION_CANCEL = "cancel"
ACTION_RESTORE = "restore"
STATUS_ACTIVE = "active"
STATUS_CANCELED = "canceled"
MAX_REASON_CHARS = 500

# Filters of GET /v1/tasks (and the MCP tool). 'active' is the default; canceled tasks are excluded
# in SQL before LIMIT/OFFSET, so pages never come back short or shifted.
FILTER_ACTIVE = "active"
FILTER_CANCELED = "canceled"
FILTER_ALL = "all"

# Latest cancellation event of a task (alias ce), joined by every task query.
LATEST_CANCELLATION_JOIN = """
LEFT JOIN task_cancellation_events AS ce ON ce.id = (
    SELECT x.id FROM task_cancellation_events AS x WHERE x.task_id = t.id ORDER BY x.revision DESC LIMIT 1)
"""
CANCELLATION_COLUMNS = (
    "ce.revision AS cancellation_revision, ce.action AS cancellation_action, "
    "ce.created_at_ms AS cancellation_changed_at_ms"
)
TASK_ACTIVE_SQL = "ce.action IS NOT 'cancel'"
TASK_CANCELED_SQL = "ce.action IS 'cancel'"


class TaskCancellationError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class CancellationState:
    revision: int  # 0 = never canceled
    canceled: bool


@dataclass(frozen=True)
class CancellationOutcome:
    changed: bool
    revision: int


def state(conn: sqlite3.Connection, task_id: int) -> CancellationState:
    row = conn.execute(
        "SELECT revision, action FROM task_cancellation_events WHERE task_id = ? ORDER BY revision DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    if row is None:
        return CancellationState(revision=0, canceled=False)
    return CancellationState(revision=row["revision"], canceled=row["action"] == ACTION_CANCEL)


def is_canceled(row: sqlite3.Row) -> bool:
    """For rows from queries._TASK_SELECT."""
    return row["cancellation_action"] == ACTION_CANCEL


def cancellation_view(row: sqlite3.Row) -> dict[str, Any]:
    """Safe read-scope status. Never contains the admin's private reason or token."""
    return {
        "status": STATUS_CANCELED if is_canceled(row) else STATUS_ACTIVE,
        # Latest event revision (0 = never canceled); the expected_revision for the next admin change.
        "revision": row["cancellation_revision"] or 0,
        # Time of the latest cancel or restore event; null when never canceled.
        "changed_at": iso_from_ms(row["cancellation_changed_at_ms"]),
    }


def _validate_reason(reason: str | None) -> str | None:
    if reason is None:
        return None
    cleaned = clean_text(reason)
    return cleaned[:MAX_REASON_CHARS] if cleaned else None


def apply(
    conn: sqlite3.Connection,
    task_id: int,
    action: str,
    *,
    expected_revision: int,
    reason: str | None,
    now_ms: int,
    token_id: int | None,
) -> CancellationOutcome:
    """Cancels or restores one task. Must run inside db.transaction() (BEGIN IMMEDIATE), so the
    revision check, the rule checks and the append commit together or not at all."""
    if action not in (ACTION_CANCEL, ACTION_RESTORE):
        raise ValueError(action)
    if type(expected_revision) is not int:  # bool is an int subclass: True must never mean revision 1
        raise TypeError("expected_revision must be an int")
    task =conn.execute(
        "SELECT recording_id, review_state, completed_at_ms FROM task_candidates WHERE id = ?", (task_id,)
    ).fetchone()
    if task is None:
        raise TaskCancellationError(404, "task_not_found", "No task candidate with this id.")
    current = state(conn, task_id)
    if expected_revision != current.revision:
        raise TaskCancellationError(
            409, "task_cancellation_conflict",
            f"The task cancellation is at revision {current.revision}, not {expected_revision}; re-read the task.",
        )
    wants_canceled = action == ACTION_CANCEL
    if current.canceled == wants_canceled:
        return CancellationOutcome(changed=False, revision=current.revision)
    if wants_canceled:
        if task["completed_at_ms"] is not None:
            raise TaskCancellationError(
                409, "task_completed",
                "Completed work is not canceled; reopen it (DELETE .../completion) first if it was not done.",
            )
        if task["review_state"] == "dismissed":
            raise TaskCancellationError(
                409, "task_dismissed", "A dismissed candidate is not a task and cannot be canceled.",
            )
    revision = current.revision + 1
    conn.execute(
        """INSERT INTO task_cancellation_events (task_id, recording_id, revision, action, reason, created_at_ms,
               created_by_token_id) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (task_id, task["recording_id"], revision, action, _validate_reason(reason), now_ms, token_id),
    )
    return CancellationOutcome(changed=True, revision=revision)


def history(conn: sqlite3.Connection, task_id: int) -> list[dict[str, Any]]:
    """Admin-only: the full event history including private reasons (never the token id)."""
    return [
        {
            "revision": row["revision"],
            "action": row["action"],
            "reason": row["reason"],
            "created_at": iso_from_ms(row["created_at_ms"]),
        }
        for row in conn.execute(
            "SELECT revision, action, reason, created_at_ms FROM task_cancellation_events WHERE task_id = ? "
            "ORDER BY revision",
            (task_id,),
        )
    ]
