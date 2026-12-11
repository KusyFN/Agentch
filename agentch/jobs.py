"""Job state transitions shared by the worker and the retention purge."""

from __future__ import annotations

import sqlite3

AUDIO_EXPIRED_REASON = "audio expired before transcription completed"
_MAX_ERROR_LENGTH = 500


def mark_job_failed(conn: sqlite3.Connection, job_id: str, recording_id: str, reason: str, now_ms: int) -> None:
    """Marks a job and its recording failed. The caller must hold a transaction.

    `reason` must not contain transcript text or provider messages; callers pass
    fixed descriptions or error codes only.
    """
    conn.execute(
        "UPDATE jobs SET status = 'failed', lease_expires_at_ms = NULL, last_error = ?, updated_at_ms = ? WHERE id = ?",
        (reason[:_MAX_ERROR_LENGTH], now_ms, job_id),
    )
    conn.execute(
        "UPDATE recordings SET status = 'failed', failure_reason = ? WHERE id = ? AND status != 'transcribed'",
        (reason[:_MAX_ERROR_LENGTH], recording_id),
    )
