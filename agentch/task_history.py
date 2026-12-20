"""Local task counters, independent of the server, transcript replica and any actual delivery."""

from __future__ import annotations

from pathlib import Path
import re
import sqlite3
from typing import Any

import httpx

from agentch.db import transaction
from agentch.feed_reader import SyncError, private_connection
from agentch.task_progress import task_key

TASK_HISTORY_DB = "task-progress.sqlite3"
_SCHEMA = """CREATE TABLE IF NOT EXISTS observed (
    key TEXT PRIMARY KEY, generation INTEGER NOT NULL, cancellation INTEGER NOT NULL, state_id TEXT NOT NULL)"""
_PAGE_SIZE = 200
_MAX_ID = 2**63 - 1
_DIGEST = re.compile("[0-9a-f]{64}")
Row = dict[str, Any]


class TaskConflict(SyncError):
    """A known rollback needs reconciliation, not a retry against the same server."""


def _validate(row: Row) -> None:
    if not isinstance(row, dict) or set(row) != {"task_id", "key", "generation", "cancellation_revision", "state_id"}:
        raise SyncError("invalid task progress")
    for key in ("task_id", "generation", "cancellation_revision"):
        if type(row[key]) is not int or not 0 <= row[key] <= _MAX_ID:
            raise SyncError("invalid task counter")
    if row["task_id"] == 0 or any(not isinstance(row[k], str) or not _DIGEST.fullmatch(row[k])
                                  for k in ("key", "state_id")):
        raise SyncError("invalid task progress identity")


def _check(conn: sqlite3.Connection, row: Row) -> bool:
    """Return whether this observation advances either counter without decreasing the other."""
    previous = conn.execute("SELECT generation,cancellation,state_id FROM observed WHERE key=?", (row["key"],)).fetchone()
    if previous is None:
        return True
    generation, cancellation, state = previous
    if row["generation"] < generation or row["cancellation_revision"] < cancellation:
        raise TaskConflict("task history went backwards; reconcile the archive")
    if row["generation"] == generation and row["cancellation_revision"] == cancellation:
        if row["state_id"] != state:
            raise TaskConflict("task decisions disagree at the same counters; reconcile the archive")
        return False
    return True


def refresh_task_history(directory: Path, api: httpx.Client, token: str) -> None:
    """Remember task changes even when the task disappeared from every open list.

    Keep each verified page if a later request fails. Never treat omission as a
    deletion or reset. Do not hold a local writer lock while fetching the next page.
    """
    after = 0
    while True:
        try:
            response = api.get(
                "/v1/tasks/progress", params={"after_id": after, "limit": _PAGE_SIZE},
                headers={"Authorization": f"Bearer {token}"}, follow_redirects=False,
            )
            if response.status_code != 200:
                raise SyncError("task progress unavailable")
            body = response.json()
            rows, cursor = body["tasks"], body["next_after_id"]
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            raise SyncError("task progress unavailable") from None
        if not isinstance(rows, list) or len(rows) > _PAGE_SIZE:
            raise SyncError("invalid task progress page")
        for row in rows:
            _validate(row)
            if row["task_id"] <= after or not (row["generation"] or row["cancellation_revision"]):
                raise SyncError("task progress did not advance")
            after = row["task_id"]
        if cursor is not None and (type(cursor) is not int or not rows or cursor != after):
            raise SyncError("invalid task progress cursor")
        with private_connection(directory, TASK_HISTORY_DB) as conn, transaction(conn):
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if tables - {"observed"}:
                raise SyncError("not a task progress database")
            conn.execute(_SCHEMA)
            for row in rows:
                if _check(conn, row):
                    conn.execute("INSERT OR REPLACE INTO observed VALUES (?,?,?,?)",
                                 (row["key"], row["generation"], row["cancellation_revision"], row["state_id"]))
        if cursor is None:
            return


def check_task_page(directory: Path, page: Row, groups: tuple[str, ...]) -> None:
    """Require a matching live progress record for each task, even on an individual reread."""
    try:
        stamps = page["task_progress"]
        tasks = [item for group in groups for item in page[group]]
        if not isinstance(stamps, list) or len(stamps) != len(tasks):
            raise SyncError("incomplete task progress")
        expected = {t["task_id"]: task_key(t["source"]["recording_id"], t["task_id"]) for t in tasks}
        if len(expected) != len(tasks):
            raise SyncError("unexpected duplicate task")
        with private_connection(directory, TASK_HISTORY_DB, read_only=True) as conn:
            for row in stamps:
                _validate(row)
                if expected.pop(row["task_id"], None) != row["key"]:
                    raise SyncError("task progress does not match citation")
                _check(conn, row)
    except (KeyError, TypeError, ValueError):
        raise SyncError("invalid task page") from None
