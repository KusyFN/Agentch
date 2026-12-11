"""Job state transitions shared by the worker and the retention purge."""

from __future__ import annotations

import sqlite3

AUDIO_EXPIRED_REASON = "audio expired before transcription completed"
# Set when a worker lost its lease while a provider request may have been sent.
# The request may have been received and billed, so the job is not resent
# automatically; an admin decides with POST /v1/admin/jobs/{id}/retry.
INFLIGHT_UNCERTAIN_REASON = (
    "worker stopped while a transcription request may have been in flight; "
    "not retried automatically, requeue manually if appropriate"
)
# Set when a job's recording has a segment tombstone (FR-07 per-segment erasure). Transcribing it
# again could republish the erased text, so it is never processed; retry refuses it too.
SEGMENT_ERASURE_HOLD_REASON = "a segment of this recording was erased; it is never transcribed again"
_MAX_ERROR_LENGTH = 500


def mark_job_failed(conn: sqlite3.Connection, job_id: str, recording_id: str, reason: str, now_ms: int) -> bool:
    """Marks an unfinished (queued or running) job and its recording failed. The caller must hold a transaction.

    Returns False and changes nothing when the job already finished, so a
    succeeded job or a transcribed recording is never turned into a failure.
    Callers that act as the job's worker must use their own lease-fenced update
    instead, because this function does not check lease ownership.

    `reason` must not contain transcript text or provider messages; callers pass
    fixed descriptions or error codes only.
    """
    updated = conn.execute(
        """UPDATE jobs SET status = 'failed', lease_expires_at_ms = NULL, last_error = ?, updated_at_ms = ?
           WHERE id = ? AND status IN ('queued', 'running')""",
        (reason[:_MAX_ERROR_LENGTH], now_ms, job_id),
    )
    if updated.rowcount == 0:
        return False
    # A failed job keeps no streaming pass-1 checkpoint (agentch.analysis_checkpoint); a later admin
    # retry reruns both passes.
    conn.execute("DELETE FROM streaming_analysis_checkpoints WHERE recording_id = ?", (recording_id,))
    conn.execute(
        "UPDATE recordings SET status = 'failed', failure_reason = ? WHERE id = ? AND status != 'transcribed'",
        (reason[:_MAX_ERROR_LENGTH], recording_id),
    )
    return True
