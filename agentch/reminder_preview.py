"""Local-only reminder rehearsal for a read connector. No sender or delivery credentials.

Accepted, open owner promises remain the work list. Scan it on every pass, including
after a restart or a quiet hour. The separate mock recipient persists only idempotency
keys, so a lost response after its commit can be retried without a second receipt.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
from pathlib import Path
import sqlite3
from typing import Any, Iterator

import httpx

from agentch.daily_recall import JST
from agentch.feed_reader import FeedReader, SyncError, private_connection
from agentch.task_history import check_task_page, refresh_task_history
from agentch.timeutil import Clock, utc_now

Json = dict[str, Any]


@dataclass(frozen=True)
class Preview:
    recorded: int
    duplicates: int


def _tasks(client: httpx.Client, token: str, history: Path, **params: int) -> Json:
    try:
        response = client.get(
            "/v1/tasks/mine", params={**params, "include_task_progress": True}, follow_redirects=False,
            headers={"Authorization": f"Bearer {token}"},
        )
        if response.status_code != 200:
            raise SyncError(f"task read failed (HTTP {response.status_code})")
        body = response.json()
        if not isinstance(body["confirmed"], list) or not isinstance(body["needs_review"], list):
            raise SyncError("invalid task page")
        check_task_page(history, body, ("confirmed", "needs_review"))
        return body
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise SyncError("task read failed") from None


def _scan(client: httpx.Client, token: str, history: Path, limit: int) -> Iterator[Json]:
    after = 0
    while True:
        page = _tasks(client, token, history, after_id=after, limit=limit)
        ids = [t["task_id"] for t in page["confirmed"] + page["needs_review"]]
        if (len(ids) > limit or len(ids) != len(set(ids))
                or any(type(i) is not int or i <= after for i in ids)):
            raise SyncError("inconsistent task page")
        cursor = page["next_after_id"]
        if cursor is not None and (not ids or cursor != max(ids)):
            raise SyncError("invalid task cursor")
        yield from page["confirmed"]
        if cursor is None:
            return
        after = cursor


def _eligible(task: Json, today: date) -> bool:
    due = task["due"]
    return (
        task["reminder"] is not None and task["review"]["state"] == "accepted"
        and task["kind"] == "commitment" and task["commitment"] == "explicit"
        and task["owner_relation"] == task["source_speaker"]["relation_to_owner"] == "self"
        and due["date_status"] == "trusted" and due["withheld_reason"] is None
        and today <= date.fromisoformat(due["date"]) <= today + timedelta(days=1)
    )


def _matches_source(task: Json, recording: Json) -> bool:
    source = task["source"]
    if (source["recording_id"] != recording["recording_id"] or not source["recorded_at"]
            or source["recorded_at"] != recording["recording"]["recording_time"]["source_start"]):
        return False
    for segment in recording["segments"]:
        if segment["segment_id"] != source["segment_id"]:
            continue
        window = source["spoken_within"]
        return bool(
            segment["start_ms"] == source["start_ms"] and segment["end_ms"] == source["end_ms"]
            and window["start"] and window["end"] and window == segment["speech_time"]["spoken_within"]
            and segment["speaker"]["speaker_id"] and segment["speaker"] == task["source_speaker"] == task["owner"]
            and segment["transcript"]["kind"] == "machine_transcript"
            and segment["transcript"]["history_version"] == source["evidence"]["reviewed_revision_version"]
            and task["text"] and task["text"] in segment["text"]
        )
    return False


def _receive(conn: sqlite3.Connection, key: str) -> bool:
    # One autocommit statement is the simulated recipient's whole effect. No outbound channel.
    result = conn.execute("INSERT INTO receipts VALUES (?) ON CONFLICT(key) DO NOTHING", (key,))
    return result.rowcount == 1


def preview(
    client: httpx.Client, token: str, reader: FeedReader, recipient: Path, *,
    clock: Clock = utc_now, limit: int = 50, prepared_history: Path | None = None,
) -> Preview:
    """Rehearse one poll, in Japan time, on a separate local recipient after a successful sync.

    The caller supplies a dedicated read-scope client with a fixed base URL and finite timeouts.
    Supply prepared_history only after refreshing that directory in this poll. Standalone
    callers maintain the same checks in a separate file beside the mock receipts.
    A failed pass may have committed earlier receipts. Retry with the same recipient directory.
    """
    if not 1 <= limit <= 100:
        raise ValueError("invalid task page size")
    today = clock().astimezone(JST).date()
    recorded = duplicates = 0
    history = prepared_history if prepared_history is not None else recipient
    if prepared_history is None:
        refresh_task_history(history, client, token)
    with private_connection(recipient, "receipts.sqlite3") as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables - {"receipts"}:
            raise SyncError("not a mock recipient database")
        conn.execute("CREATE TABLE IF NOT EXISTS receipts (key TEXT PRIMARY KEY)")
        for task in _scan(client, token, history, limit):
            if not _eligible(task, today):
                continue
            recording = reader.validate_version(task["reminder"]["source_version"])
            if recording is None or not _matches_source(task, recording):
                continue
            # A completion, cancellation or reopen can change eligibility without a new
            # transcript version. Compare the full reread, including its evidence generation.
            latest = _tasks(client, token, history, task_id=task["task_id"])
            if latest["confirmed"] != [task] or not _eligible(task, clock().astimezone(JST).date()):
                continue
            # The random source id distinguishes a reused task id after a server restore.
            # A speaker rename or a subsequent poll must not create a new reminder.
            identity = f"{recording['source_id']}:{task['reminder']['change_key']}"
            key = hashlib.sha256(identity.encode("ascii")).hexdigest()
            if _receive(conn, key):
                recorded += 1
            else:
                duplicates += 1
    return Preview(recorded, duplicates)
