"""Admin API (scope: admin): speaker names, task review, jobs, usage metering and retention.

All changes stay inside the local database. Nothing here sends data to
external services; accepting a task candidate only records the review state.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from datetime import date
from decimal import Decimal
from typing import Any, Literal

from fastapi import APIRouter, Depends, Path, Query
from pydantic import BaseModel, ConfigDict, Field

from agentch import queries
from agentch.api.deps import (
    RECORDING_ID_PATTERN,
    SPEAKER_LABEL_PATTERN,
    api_error,
    get_clock,
    get_connection,
    get_settings,
    get_store,
    require_admin,
)
from agentch.api.read import date_window
from agentch.api.views import speaker_row_view, speaker_view, task_view
from agentch.config import Settings
from agentch.db import transaction
from agentch.diarization import new_speaker_id
from agentch.retention import purge_expired_audio
from agentch.storage import AudioStore
from agentch.task_extraction import speaker_owns_sentence
from agentch.textutil import clean_text, normalize_for_search
from agentch.timeutil import Clock, from_ms, iso_from_ms, to_ms
from agentch.usage_report import MAX_REPORT_DAYS, AudioMinuteRate, build_usage_report

router = APIRouter(prefix="/v1/admin", dependencies=[Depends(require_admin)])
_USAGE_OUTCOME_COUNTERS = {
    "success": "succeeded",
    "retryable_error": "retryable_errors",
    "permanent_error": "permanent_errors",
}


class SpeakerNameUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    display_name: str = Field(min_length=1, max_length=64)


class TaskReviewUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    review_state: Literal["pending", "accepted", "dismissed"]
    note: str | None = Field(default=None, max_length=500)


@router.put("/recordings/{recording_id}/speakers/{label}")
def rename_speaker(
    body: SpeakerNameUpdate,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    label: str = Path(pattern=SPEAKER_LABEL_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    """Sets a human-chosen name. The label itself never changes."""
    display_name = clean_text(body.display_name)
    if not display_name:
        raise api_error(422, "invalid_display_name", "display_name must contain visible characters")
    _update_speaker_name(conn, recording_id, label, display_name, to_ms(clock()))
    return {"recording_id": recording_id, "speaker": _speaker_response(conn, recording_id, label)}


@router.delete("/recordings/{recording_id}/speakers/{label}/name")
def reset_speaker_name(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    label: str = Path(pattern=SPEAKER_LABEL_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    _update_speaker_name(conn, recording_id, label, None, to_ms(clock()))
    return {"recording_id": recording_id, "speaker": _speaker_response(conn, recording_id, label)}


def _speaker_response(conn: sqlite3.Connection, recording_id: str, label: str) -> dict[str, Any]:
    row = queries.get_speaker(conn, recording_id, label)
    if row is None:
        raise api_error(404, "speaker_not_found", "This recording has no speaker with that label.")
    return speaker_row_view(row, row["self_label"])


class SelfSpeakerUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(pattern=SPEAKER_LABEL_PATTERN)


@router.put("/recordings/{recording_id}/self-speaker")
def set_self_speaker(
    body: SelfSpeakerUpdate,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Explicitly marks one existing speaker slot of this recording as the recording owner (self).

    Any previous self slot of the same recording is unmarked first, so at most one is self.
    Other recordings, labels, names, segment assignments and task owner labels are unchanged;
    the self/other relation is derived from this marker when read.
    """
    with transaction(conn):
        _require_recording(conn, recording_id)
        if conn.execute(
            "SELECT 1 FROM recording_speakers WHERE recording_id = ? AND label = ?", (recording_id, body.label)
        ).fetchone() is None:
            raise api_error(404, "speaker_not_found", "This recording has no speaker with that label.")
        conn.execute(
            "UPDATE recording_speakers SET is_self = 0 WHERE recording_id = ? AND is_self = 1 AND label <> ?",
            (recording_id, body.label),
        )
        conn.execute(
            "UPDATE recording_speakers SET is_self = 1 WHERE recording_id = ? AND label = ?",
            (recording_id, body.label),
        )
    return {"recording_id": recording_id, "self_speaker": _speaker_response(conn, recording_id, body.label)}


@router.delete("/recordings/{recording_id}/self-speaker")
def clear_self_speaker(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Removes the owner marker; every speaker of this recording becomes 'unknown' relation. Idempotent."""
    with transaction(conn):
        _require_recording(conn, recording_id)
        conn.execute("UPDATE recording_speakers SET is_self = 0 WHERE recording_id = ? AND is_self = 1", (recording_id,))
    return {"recording_id": recording_id, "self_speaker": None}


def _require_recording(conn: sqlite3.Connection, recording_id: str) -> None:
    if conn.execute("SELECT 1 FROM recordings WHERE id = ?", (recording_id,)).fetchone() is None:
        raise api_error(404, "recording_not_found", "No recording with this id.")


def _update_speaker_name(
    conn: sqlite3.Connection, recording_id: str, label: str, display_name: str | None, now_ms: int
) -> None:
    with transaction(conn):
        cursor = conn.execute(
            """UPDATE recording_speakers SET display_name = ?, display_name_norm = ?, name_updated_at_ms = ?
               WHERE recording_id = ? AND label = ?""",
            (
                display_name,
                normalize_for_search(display_name) if display_name is not None else None,
                now_ms, recording_id, label,
            ),
        )
    if cursor.rowcount == 0:
        raise api_error(404, "speaker_not_found", "This recording has no speaker with that label.")


class SegmentSpeakerUpdate(BaseModel):
    """label 'A'..'Z' assigns that recording-scoped slot; null clears the segment to unknown."""

    model_config = ConfigDict(extra="forbid")
    label: str | None = Field(pattern=SPEAKER_LABEL_PATTERN)


@router.put("/recordings/{recording_id}/segments/{segment_id}/speaker")
def assign_segment_speaker(
    body: SegmentSpeakerUpdate,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    segment_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Manually sets or clears one segment's speaker slot. Works with or without a diarizer.

    Only speaker_label changes; timing and text stay as transcribed. The slot is
    created in recording_speakers if missing (unnamed) so a later rename applies.
    Task candidates from this segment get the new owner only when the owner is
    derived from the speaker (first-person commitments); other owners stay null.
    """
    with transaction(conn):
        segment = conn.execute(
            "SELECT id FROM segments WHERE id = ? AND recording_id = ?", (segment_id, recording_id)
        ).fetchone()
        if segment is None:
            raise api_error(404, "segment_not_found", "This recording has no segment with that id.")
        if body.label is not None:
            conn.execute(
                "INSERT OR IGNORE INTO recording_speakers (recording_id, label, speaker_id) VALUES (?, ?, ?)",
                (recording_id, body.label, new_speaker_id()),
            )
        conn.execute("UPDATE segments SET speaker_label = ? WHERE id = ?", (body.label, segment_id))
        tasks = conn.execute("SELECT id, text FROM task_candidates WHERE segment_id = ?", (segment_id,)).fetchall()
        for task in tasks:
            if speaker_owns_sentence(task["text"]):
                conn.execute("UPDATE task_candidates SET owner_label = ? WHERE id = ?", (body.label, task["id"]))
        speaker = speaker_view(None, None)
        if body.label is not None:
            speaker = _speaker_response(conn, recording_id, body.label)
    return {
        "recording_id": recording_id,
        "segment_id": segment_id,
        "speaker": speaker,
    }


@router.patch("/tasks/{task_id}")
def review_task(
    body: TaskReviewUpdate,
    task_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    """Changes the review state. A completed task must be reopened before it leaves 'accepted',
    so a dismissed or pending task is never also marked completed."""
    note = clean_text(body.note) if body.note else None
    with transaction(conn):
        task = _task_completion_row(conn, task_id)
        if task["completed_at_ms"] is not None and body.review_state != "accepted":
            raise api_error(
                409, "task_completed", "The task is completed; reopen it (DELETE .../completion) before changing review."
            )
        conn.execute(
            "UPDATE task_candidates SET review_state = ?, review_note = ?, reviewed_at_ms = ? WHERE id = ?",
            (body.review_state, note or None, to_ms(clock()), task_id),
        )
    return task_view(queries.get_task(conn, task_id))


class TaskCompletionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    note: str | None = Field(default=None, max_length=500)


@router.put("/tasks/{task_id}/completion")
def complete_task(
    body: TaskCompletionUpdate,
    task_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    """Marks an accepted task as completed so it leaves the follow-up queue.

    Only accepted tasks can be completed: a pending candidate has not been confirmed
    as real work. Repeating the call keeps the first completed_at and updates only the
    note. The row, its review state and its source citation are kept unchanged.
    """
    note = clean_text(body.note) if body.note else None
    with transaction(conn):
        task = _task_completion_row(conn, task_id)
        if task["review_state"] != "accepted":
            raise api_error(409, "task_not_accepted", "Only accepted tasks can be completed; accept the task first.")
        conn.execute(
            """UPDATE task_candidates SET completed_at_ms = COALESCE(completed_at_ms, ?), completion_note = ?
               WHERE id = ?""",
            (to_ms(clock()), note or None, task_id),
        )
    return task_view(queries.get_task(conn, task_id))


@router.delete("/tasks/{task_id}/completion")
def reopen_task(
    task_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Reverses completion. Reopening an open task is a no-op that still returns the task."""
    with transaction(conn):
        _task_completion_row(conn, task_id)
        conn.execute(
            "UPDATE task_candidates SET completed_at_ms = NULL, completion_note = NULL WHERE id = ?", (task_id,)
        )
    return task_view(queries.get_task(conn, task_id))


def _task_completion_row(conn: sqlite3.Connection, task_id: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT review_state, completed_at_ms FROM task_candidates WHERE id = ?", (task_id,)
    ).fetchone()
    if row is None:
        raise api_error(404, "task_not_found", "No task candidate with this id.")
    return row


@router.get("/jobs")
def list_jobs(
    status: Literal["queued", "running", "succeeded", "failed"] | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    sql = """SELECT id, recording_id, status, attempts, max_attempts, next_attempt_at_ms, last_error,
                    created_at_ms, updated_at_ms FROM jobs"""
    params: list[Any] = []
    if status is not None:
        sql += " WHERE status = ?"
        params.append(status)
    sql += " ORDER BY created_at_ms DESC LIMIT ?"
    params.append(limit)
    return {
        "jobs": [
            {
                "job_id": row["id"],
                "recording_id": row["recording_id"],
                "status": row["status"],
                "attempts": row["attempts"],
                "max_attempts": row["max_attempts"],
                "next_attempt_at": iso_from_ms(row["next_attempt_at_ms"]),
                "last_error": row["last_error"],
                "created_at": iso_from_ms(row["created_at_ms"]),
                "updated_at": iso_from_ms(row["updated_at_ms"]),
            }
            for row in conn.execute(sql, params)
        ]
    }


@router.post("/jobs/{job_id}/retry")
def retry_job(
    job_id: str = Path(pattern=r"^job_[0-9a-f]{32}$"),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    """Requeues a failed job with a fresh attempt budget, if its audio is still retained.

    A job whose recording is already transcribed is refused, so a finished
    transcript is never processed (and billed) again. Requeueing clears the
    in-flight marker: the admin accepts that a possibly sent request is resent.
    """
    now_ms = to_ms(clock())
    with transaction(conn):
        row = conn.execute(
            """SELECT j.status, j.recording_id, r.status AS recording_status, r.audio_purged_at_ms,
                      r.audio_expires_at_ms
               FROM jobs AS j JOIN recordings AS r ON r.id = j.recording_id WHERE j.id = ?""",
            (job_id,),
        ).fetchone()
        if row is None:
            raise api_error(404, "job_not_found", "No job with this id.")
        if row["status"] != "failed":
            raise api_error(409, "job_not_failed", "Only failed jobs can be retried.")
        if row["recording_status"] == "transcribed":
            raise api_error(
                409, "recording_already_transcribed", "The recording is already transcribed; the job cannot be retried."
            )
        if row["audio_purged_at_ms"] is not None or row["audio_expires_at_ms"] <= now_ms:
            raise api_error(409, "audio_expired", "The audio has expired; the job cannot be retried.")
        conn.execute(
            """UPDATE jobs SET status = 'queued', attempts = 0, next_attempt_at_ms = ?, lease_expires_at_ms = NULL,
                   inflight_chunk_id = NULL, updated_at_ms = ? WHERE id = ?""",
            (now_ms, now_ms, job_id),
        )
        conn.execute(
            "UPDATE recordings SET status = 'queued', failure_reason = NULL WHERE id = ?", (row["recording_id"],)
        )
    return {"job_id": job_id, "status": "queued"}


@router.get("/usage")
def usage_summary(
    from_date: date | None = None,
    to_date: date | None = None,
    conn: sqlite3.Connection = Depends(get_connection),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Metering only. Agentch does not enforce a budget cap; configure spending limits at the provider."""
    start_ms, end_ms = date_window(settings, from_date, to_date)
    rows = conn.execute(
        """SELECT provider, model, outcome, audio_ms, request_bytes, input_tokens, output_tokens, created_at_ms
           FROM usage_events WHERE created_at_ms >= ? AND created_at_ms < ? ORDER BY created_at_ms""",
        (start_ms if start_ms is not None else 0, end_ms if end_ms is not None else 2**62),
    ).fetchall()
    buckets: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "succeeded": 0, "retryable_errors": 0, "permanent_errors": 0,
                 "audio_ms_sent": 0, "request_bytes": 0, "input_tokens": 0, "output_tokens": 0}
    )
    for row in rows:
        day = from_ms(row["created_at_ms"]).astimezone(settings.tz).date().isoformat()
        bucket = buckets[(day, row["provider"], row["model"])]
        bucket["calls"] += 1
        bucket[_USAGE_OUTCOME_COUNTERS[row["outcome"]]] += 1
        bucket["audio_ms_sent"] += row["audio_ms"]
        bucket["request_bytes"] += row["request_bytes"]
        bucket["input_tokens"] += row["input_tokens"] or 0
        bucket["output_tokens"] += row["output_tokens"] or 0
    return {
        "budget_cap_enforced": False,
        "timezone": settings.timezone,
        "days": [
            {"date": day, "provider": provider, "model": model, **values}
            for (day, provider, model), values in sorted(buckets.items())
        ],
    }


@router.get("/usage/report")
def usage_report(
    from_date: date,
    to_date: date,
    rate_provider: str | None = Query(default=None, min_length=1, max_length=64),
    rate_model: str | None = Query(default=None, min_length=1, max_length=128),
    rate_per_audio_minute: str | None = Query(default=None, max_length=32, pattern=r"^[0-9]{1,12}(\.[0-9]{1,12})?$"),
    currency: str | None = Query(default=None, pattern=r"^[A-Z]{3}$"),
    conn: sqlite3.Connection = Depends(get_connection),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Bounded monthly/daily usage and savings view. Read-only: not a quota, no budget cap, no alerts.

    Both dates are required, inclusive, in AGENTCH_TIMEZONE, and span at most MAX_REPORT_DAYS.
    A cost estimate is produced only when all four rate_* / currency parameters are given.
    """
    if from_date > to_date:
        raise api_error(422, "invalid_date_range", "from_date must not be after to_date")
    # The exclusive end bound is the local midnight after to_date and any zone offset can shift a
    # bound by a day, so the calendar's first and last days cannot be converted without overflow.
    if from_date <= date.min or to_date >= date.max:
        raise api_error(422, "date_out_of_range", "Dates must lie strictly between 0001-01-01 and 9999-12-31.")
    if (to_date - from_date).days + 1 > MAX_REPORT_DAYS:
        raise api_error(422, "date_range_too_long", f"The range may cover at most {MAX_REPORT_DAYS} days.")
    rate_parts = (rate_provider, rate_model, rate_per_audio_minute, currency)
    if any(part is not None for part in rate_parts) and any(part is None for part in rate_parts):
        raise api_error(
            422, "incomplete_rate",
            "rate_provider, rate_model, rate_per_audio_minute and currency must be given together.",
        )
    rate = None
    if rate_per_audio_minute is not None:
        rate = AudioMinuteRate(rate_provider, rate_model, Decimal(rate_per_audio_minute), currency)  # type: ignore[arg-type]
    return build_usage_report(conn, settings.tz, settings.timezone, from_date, to_date, rate)


@router.post("/retention/purge")
def purge_now(
    conn: sqlite3.Connection = Depends(get_connection),
    store: AudioStore = Depends(get_store),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    report = purge_expired_audio(conn, store, to_ms(clock()))
    return {
        "recordings_purged": report.recordings_purged,
        "files_deleted": report.files_deleted,
        "stale_incoming_removed": report.stale_incoming_removed,
    }
