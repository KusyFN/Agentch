"""Non-text task progress for readers surviving an archive rollback.

The transcript feed deliberately ignores administrative task edits. Compare the
task generation and cancellation revision independently. A state id can detect
different decisions on two branches that reached the very same counters. None
of these values authenticates an archive or serves as a delivery receipt.
"""

import hashlib
import json
import sqlite3


def task_key(recording_id: str, task_id: int) -> str:
    """A task number can be reused by a different recording on a restored archive."""
    return hashlib.sha256(f"agentch:task:v1:{recording_id}:{task_id}".encode("ascii")).hexdigest()


def progress_view(row: sqlite3.Row) -> dict[str, str | int]:
    """Use only material task fields, never notes, names, text, tokens or derived transcript state."""
    key = task_key(row["recording_id"], row["id"])
    state = (
        key, row["segment_id"], row["review_state"], row["completed_at_ms"] is not None,
        row["review_evidence_version"], row["commitment"], row["owner_label"], row["due_date"],
        row["due_date_basis"], row["due_date_reference"], row["due_clock_revision"], row["cancellation_action"],
    )
    encoded = json.dumps(state, separators=(",", ":")).encode("ascii")
    return {
        "task_id": row["id"], "key": key, "generation": row["follow_up_generation"],
        "cancellation_revision": row["cancellation_revision"] or 0,
        "state_id": hashlib.sha256(b"agentch:task-state:v1:" + encoded).hexdigest(),
    }
