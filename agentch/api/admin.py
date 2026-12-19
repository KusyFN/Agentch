"""Admin API (scope: admin): speaker names, transcript corrections, task review, jobs, usage metering and retention.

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
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from agentch import (
    follow_up_ledger,
    people,
    queries,
    recording_clock,
    segment_erasure,
    task_cancellation,
    transcript_erasure,
)
from agentch import retranscription_preflight as retranscription_preflight_module
from agentch import transcript_comparison
from agentch.api.deps import (
    RECORDING_ID_PATTERN,
    SPEAKER_ID_PATTERN,
    SPEAKER_LABEL_PATTERN,
    api_error,
    get_clock,
    get_connection,
    get_settings,
    get_store,
    require_admin,
)
from agentch.api.read import date_window
from agentch.api.views import (
    TEXT_KIND_MACHINE,
    citation_view,
    recording_clock_view,
    recording_time_view,
    recording_view,
    revision_kind,
    revision_ref,
    segment_view,
    speaker_row_view,
    speaker_view,
    task_view,
    transcript_view,
)
from agentch.auth import Principal
from agentch.config import Settings
from agentch.db import read_snapshot, transaction
from agentch.diarization import new_speaker_id
from agentch.retention import purge_expired_audio
from agentch.storage import AudioStore
from agentch.task_extraction import has_playback_cue, speaker_owns_sentence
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
    # Optional optimistic check: the source segment's latest revision version the reviewer saw
    # (task source.evidence.latest_revision_version; 0 or null = never revised). A mismatch is 409.
    expected_revision_version: int | None = Field(default=None, ge=0)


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


class PersonCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    display_name: str = Field(min_length=1, max_length=people.MAX_NAME_CHARS)
    # Private admin attributes (e.g. {"team": "...", "note": "..."}); never shown to read scope or MCP.
    attributes: dict[str, str] | None = Field(default=None, max_length=people.MAX_ATTRIBUTES)


class PersonUpdate(BaseModel):
    """Omitted fields keep their value; attributes null or {} clears them."""

    model_config = ConfigDict(extra="forbid")
    expected_revision: StrictInt = Field(ge=1)
    display_name: str | None = Field(default=None, min_length=1, max_length=people.MAX_NAME_CHARS)
    attributes: dict[str, str] | None = Field(default=None, max_length=people.MAX_ATTRIBUTES)


class SpeakerPersonLink(BaseModel):
    model_config = ConfigDict(extra="forbid")
    person_id: str = Field(pattern=people.PERSON_ID_PATTERN)
    # Must repeat the slot's current speaker_id, so a link always names one exact slot of this recording.
    speaker_id: str = Field(pattern=SPEAKER_ID_PATTERN)
    # Required optimistic check: the person the slot is linked to now (null = not linked).
    expected_person_id: str | None = Field(pattern=people.PERSON_ID_PATTERN)


def _person_error(exc: people.PersonError) -> Exception:
    return api_error(exc.status, exc.code, exc.message)


@router.post("/people", status_code=201)
def create_person(
    body: PersonCreate,
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Registers one confirmed person (see agentch.people). 409 person_name_taken for a duplicate name."""
    try:
        with transaction(conn):
            row = people.create(conn, display_name=body.display_name, attributes=body.attributes,
                                now_ms=to_ms(clock()), token_id=principal.token_id)
            return people.admin_view(conn, row)
    except people.PersonError as exc:
        raise _person_error(exc) from None


@router.get("/people")
def list_people_admin(
    limit: int = Query(default=50, ge=1, le=people.MAX_PAGE),
    offset: int = Query(default=0, ge=0, le=10_000),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    with read_snapshot(conn):
        rows = people.list_people(conn, limit=limit + 1, offset=offset)
        page = rows[:limit]
        return {
            "people": [people.admin_view(conn, row) for row in page],
            "next_offset": offset + limit if len(rows) > limit else None,
        }


@router.get("/people/{person_id}")
def get_person_admin(
    person_id: str = Path(pattern=people.PERSON_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    with read_snapshot(conn):
        try:
            return people.admin_view(conn, people.require(conn, person_id))
        except people.PersonError as exc:
            raise _person_error(exc) from None


@router.patch("/people/{person_id}")
def update_person(
    body: PersonUpdate,
    person_id: str = Path(pattern=people.PERSON_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    """Renames and/or replaces private attributes. Links stay; read views show the new name at once."""
    changes: dict[str, Any] = {}
    if "display_name" in body.model_fields_set:
        changes["display_name"] = body.display_name
    if "attributes" in body.model_fields_set:
        changes["attributes"] = body.attributes
    try:
        with transaction(conn):
            row, outcome = people.update(conn, person_id, expected_revision=body.expected_revision,
                                         now_ms=to_ms(clock()), **changes)
            return {**people.admin_view(conn, row), "changed": outcome.changed}
    except people.PersonError as exc:
        raise _person_error(exc) from None


@router.delete("/people/{person_id}")
def delete_person(
    person_id: str = Path(pattern=people.PERSON_ID_PATTERN),
    expected_revision: int = Query(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Deletes the person, its attributes and all its slot links in one transaction. Slots stay unlinked."""
    try:
        with transaction(conn):
            links_removed = people.delete(conn, person_id, expected_revision=expected_revision)
    except people.PersonError as exc:
        raise _person_error(exc) from None
    return {"person_id": person_id, "deleted": True, "links_removed": links_removed}


def _speaker_person_response(
    conn: sqlite3.Connection, recording_id: str, label: str, changed: bool
) -> dict[str, Any]:
    link = people.current_link(conn, recording_id, label)
    person = people.get(conn, link["person_id"]) if link is not None else None
    return {
        "recording_id": recording_id,
        "speaker": _speaker_response(conn, recording_id, label),
        "confirmed_person": people.read_view(person["person_id"], person["display_name"]) if person else None,
        "linked_at": iso_from_ms(link["linked_at_ms"]) if link is not None else None,
        "changed": changed,
    }


@router.put("/recordings/{recording_id}/speakers/{label}/person")
def link_speaker_person(
    body: SpeakerPersonLink,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    label: str = Path(pattern=SPEAKER_LABEL_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Explicitly confirms that this one slot is this person, or corrects the slot's link.

    Labels, slot names, segments, task owners and every other recording are unchanged.
    """
    try:
        with transaction(conn):
            outcome = people.link(
                conn, recording_id, label, speaker_id=body.speaker_id, person_id=body.person_id,
                expected_person_id=body.expected_person_id, now_ms=to_ms(clock()), token_id=principal.token_id,
            )
            return _speaker_person_response(conn, recording_id, label, outcome.changed)
    except people.PersonError as exc:
        raise _person_error(exc) from None


@router.delete("/recordings/{recording_id}/speakers/{label}/person")
def unlink_speaker_person(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    label: str = Path(pattern=SPEAKER_LABEL_PATTERN),
    speaker_id: str = Query(pattern=SPEAKER_ID_PATTERN),
    expected_person_id: str = Query(pattern=people.PERSON_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Removes this slot's confirmation. Already unlinked: changed false."""
    try:
        with transaction(conn):
            outcome = people.unlink(conn, recording_id, label, speaker_id=speaker_id,
                                    expected_person_id=expected_person_id)
            return _speaker_person_response(conn, recording_id, label, outcome.changed)
    except people.PersonError as exc:
        raise _person_error(exc) from None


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
            "SELECT id, text FROM segments WHERE id = ? AND recording_id = ?", (segment_id, recording_id)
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
        playback = has_playback_cue(segment["text"])
        for task in tasks:
            owner = body.label if not playback and speaker_owns_sentence(task["text"]) else None
            conn.execute("UPDATE task_candidates SET owner_label = ? WHERE id = ? AND owner_label IS NOT ?",
                         (owner, task["id"], owner))
        speaker = speaker_view(None, None)
        if body.label is not None:
            speaker = _speaker_response(conn, recording_id, body.label)
    return {
        "recording_id": recording_id,
        "segment_id": segment_id,
        "speaker": speaker,
    }


class SegmentCorrection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=4000)
    note: str | None = Field(default=None, max_length=500)
    # Optional optimistic check: the history_version the admin saw (null = never revised).
    expected_version: int | None = Field(default=None, ge=0)


def _segment_for_revision(conn: sqlite3.Connection, recording_id: str, segment_id: int) -> tuple[int, str | None]:
    """Returns (latest revision version, its action); (0, None) when none. 404 when the segment is not in the recording."""
    if conn.execute(
        "SELECT 1 FROM segments WHERE id = ? AND recording_id = ?", (segment_id, recording_id)
    ).fetchone() is None:
        raise api_error(404, "segment_not_found", "This recording has no segment with that id.")
    row = conn.execute(
        "SELECT version, action FROM segment_revisions WHERE segment_id = ? ORDER BY version DESC LIMIT 1",
        (segment_id,),
    ).fetchone()
    return (row["version"], row["action"]) if row is not None else (0, None)


def _revision_response(conn: sqlite3.Connection, recording_id: str, segment_id: int) -> dict[str, Any]:
    row = queries.get_segment(conn, recording_id, segment_id)
    history = queries.list_segment_revisions(conn, segment_id)
    return {
        "recording_id": recording_id,
        "segment": segment_view(row, include_original=True),
        "original": {"kind": "machine_transcript", "text": row["original_text"]},
        "history": [
            {
                "version": h["version"],
                "action": h["action"],
                "kind": revision_kind(h["action"]),
                "text": h["text"],
                "note": h["note"],
                "created_at": iso_from_ms(h["created_at_ms"]),
                "evidence_ref": revision_ref(recording_id, segment_id, h["version"]),
            }
            for h in history
        ],
    }


@router.post("/recordings/{recording_id}/segments/{segment_id}/corrections")
def correct_segment(
    body: SegmentCorrection,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    segment_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Appends a human correction that becomes the current text of the segment.

    The machine transcript, offsets, citation and any task candidates stay unchanged;
    tasks are not regenerated. Works after the audio was purged (text only).
    """
    text = clean_text(body.text)
    if not text:
        raise api_error(422, "invalid_text", "text must contain visible characters")
    note = clean_text(body.note) if body.note else None
    with transaction(conn):
        version, _ = _segment_for_revision(conn, recording_id, segment_id)
        _check_expected(body.expected_version, version)
        conn.execute(
            """INSERT INTO segment_revisions (segment_id, recording_id, version, action, text, text_norm, note,
                   created_at_ms, created_by_token_id) VALUES (?, ?, ?, 'correct', ?, ?, ?, ?, ?)""",
            (segment_id, recording_id, version + 1, text, normalize_for_search(text), note or None,
             to_ms(clock()), principal.token_id),
        )
    return _revision_response(conn, recording_id, segment_id)


@router.delete("/recordings/{recording_id}/segments/{segment_id}/correction")
def clear_segment_correction(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    segment_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Reverts to the machine transcript by appending a 'clear' event; history is kept.

    Idempotent: when no correction is in force nothing is appended.
    """
    with transaction(conn):
        version, action = _segment_for_revision(conn, recording_id, segment_id)
        if action == "correct":
            conn.execute(
                """INSERT INTO segment_revisions (segment_id, recording_id, version, action, created_at_ms,
                       created_by_token_id) VALUES (?, ?, ?, 'clear', ?, ?)""",
                (segment_id, recording_id, version + 1, to_ms(clock()), principal.token_id),
            )
    return _revision_response(conn, recording_id, segment_id)


@router.get("/recordings/{recording_id}/segments/{segment_id}/revisions")
def list_segment_revisions(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    segment_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    _segment_for_revision(conn, recording_id, segment_id)
    return _revision_response(conn, recording_id, segment_id)


def _check_expected(expected: int | None, actual: int) -> None:
    if expected is not None and expected != actual:
        raise api_error(409, "revision_conflict", f"The segment is at history version {actual}, not {expected}.")


@router.patch("/tasks/{task_id}")
def review_task(
    body: TaskReviewUpdate,
    task_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    """Changes the review state. A completed task must be reopened before it leaves 'accepted',
    so a dismissed or pending task is never also marked completed.

    An explicit review also records which revision of the source segment it was made against
    (expected_revision_version, required if a revision exists), which clears
    needs_recheck. The task text, due date and owner are never changed here: accepting a task
    after a source correction does not mean the task words were corrected.
    """
    note = clean_text(body.note) if body.note else None
    with transaction(conn):
        task = _task_completion_row(conn, task_id)
        _refuse_canceled(conn, task_id, "review")
        if task["completed_at_ms"] is not None and body.review_state != "accepted":
            raise api_error(
                409, "task_completed", "The task is completed; reopen it (DELETE .../completion) before changing review."
            )
        latest = queries.latest_revision_version(conn, task["segment_id"])
        if (latest or body.expected_revision_version is not None) and body.expected_revision_version != latest:
            raise api_error(
                409, "revision_conflict",
                f"The source segment is at revision version {latest}, not {body.expected_revision_version}; "
                "re-read the task evidence before reviewing.",
            )
        # Never lowered (versions only grow; the guard keeps it so if history is ever erased).
        observed = max(latest, task["review_evidence_version"] or 0)
        conn.execute(
            """UPDATE task_candidates SET review_state = ?, review_note = ?, reviewed_at_ms = ?,
                   review_evidence_version = ? WHERE id = ?""",
            (body.review_state, note or None, to_ms(clock()), observed or None, task_id),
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
        _refuse_canceled(conn, task_id, "completion")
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
        "SELECT review_state, completed_at_ms, segment_id, review_evidence_version FROM task_candidates WHERE id = ?",
        (task_id,),
    ).fetchone()
    if row is None:
        raise api_error(404, "task_not_found", "No task candidate with this id.")
    return row


def _refuse_canceled(conn: sqlite3.Connection, task_id: int, what: str) -> None:
    if task_cancellation.state(conn, task_id).canceled:
        raise api_error(
            409, "task_canceled",
            f"The task is canceled; restore it (POST .../restore) before changing its {what}.",
        )


class TaskCancellationChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Required optimistic check: the task's cancellation.revision the admin saw (0 = never changed).
    # Strict: true/false, "1" or 1.0 are 422, never coerced to a revision.
    expected_revision: StrictInt = Field(ge=0)
    # Private admin text: returned only by admin endpoints, never in read-scope views or MCP.
    reason: str | None = Field(default=None, max_length=task_cancellation.MAX_REASON_CHARS)


def _cancellation_response(conn: sqlite3.Connection, task_id: int, changed: bool | None = None) -> dict[str, Any]:
    row = queries.get_task(conn, task_id)
    if row is None:
        raise api_error(404, "task_not_found", "No task candidate with this id.")
    response = {**task_view(row), "cancellation_history": task_cancellation.history(conn, task_id)}
    if changed is not None:
        response["changed"] = changed
    return response


def _change_cancellation(
    conn: sqlite3.Connection, task_id: int, action: str, body: TaskCancellationChange, now_ms: int,
    token_id: int | None,
) -> dict[str, Any]:
    try:
        with transaction(conn):
            outcome = task_cancellation.apply(
                conn, task_id, action, expected_revision=body.expected_revision, reason=body.reason,
                now_ms=now_ms, token_id=token_id,
            )
            response = _cancellation_response(conn, task_id, outcome.changed)
    except task_cancellation.TaskCancellationError as exc:
        raise api_error(exc.status, exc.code, exc.message) from None
    return response


@router.post("/tasks/{task_id}/cancel")
def cancel_task(
    body: TaskCancellationChange,
    task_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Explicitly cancels an open pending/accepted task (see agentch.task_cancellation).

    Not a review dismissal and not completion: the task text, citation, review, due date and
    evidence links stay unchanged; the task leaves follow-ups and the default task list. 409 on a
    stale expected_revision, a completed task or a dismissed one. Already canceled: changed false.
    """
    return _change_cancellation(conn, task_id, task_cancellation.ACTION_CANCEL, body, to_ms(clock()),
                                principal.token_id)


@router.post("/tasks/{task_id}/restore")
def restore_task(
    body: TaskCancellationChange,
    task_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Explicitly clears a cancellation. Nothing else changes, so every other follow-up guard
    (review, completion, transcript recheck, due revalidation) still applies. Not canceled: changed false.
    """
    return _change_cancellation(conn, task_id, task_cancellation.ACTION_RESTORE, body, to_ms(clock()),
                                principal.token_id)


@router.get("/tasks/{task_id}/cancellations")
def list_task_cancellations(
    task_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """The task (whatever its cancellation state) plus its full cancel/restore history with private reasons."""
    return _cancellation_response(conn, task_id)


class FollowUpStage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Must repeat the task's current change_key, evidence_key and source.segment_id from GET /v1/follow-ups.
    change_key: str = Field(min_length=1, max_length=64)
    evidence_key: str = Field(pattern=r"^fev_[0-9a-f]{64}$")
    segment_id: StrictInt = Field(ge=1)
    # The same window as polling; the entry expires once due_date + overdue_days has passed.
    overdue_days: StrictInt = Field(default=follow_up_ledger.DEFAULT_WINDOW_DAYS, ge=0,
                                    le=follow_up_ledger.MAX_WINDOW_DAYS)
    due_within_days: StrictInt = Field(default=follow_up_ledger.DEFAULT_WINDOW_DAYS, ge=0,
                                       le=follow_up_ledger.MAX_WINDOW_DAYS)


def _local_today(clock: Clock, settings: Settings) -> date:
    return clock().astimezone(settings.tz).date()


@router.post("/tasks/{task_id}/follow-up-ledger")
def stage_follow_up(
    body: FollowUpStage,
    task_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    settings: Settings = Depends(get_settings),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Explicitly stages one currently eligible, accepted follow-up in the local ledger (schema 13).

    Local only: nothing is sent or scheduled. Same still-valid evidence returns the same entry
    (changed: false). 409 stale_follow_up_key, task_not_accepted or follow_up_not_eligible otherwise.
    """
    try:
        with transaction(conn):
            now = clock()
            today = now.astimezone(settings.tz).date()
            outcome = follow_up_ledger.stage(
                conn, task_id, change_key=body.change_key, evidence_key=body.evidence_key,
                segment_id=body.segment_id, today=today,
                overdue_days=body.overdue_days, due_within_days=body.due_within_days, now_ms=to_ms(now),
                token_id=principal.token_id,
            )
            view = follow_up_ledger.entry_view(conn, outcome.entry, today)
    except follow_up_ledger.LedgerError as exc:
        error = api_error(exc.status, exc.code, exc.message)
        if exc.reason is not None:
            error.detail["reason"] = exc.reason  # type: ignore[index]
        raise error from None
    return {**view, "changed": outcome.changed}


@router.get("/follow-up-ledger")
def list_follow_up_ledger(
    task_id: int | None = Query(default=None, ge=1),
    cursor: str | None = Query(default=None, max_length=19, pattern=r"^[0-9]{1,18}$"),
    limit: int = Query(default=20, ge=1, le=follow_up_ledger.MAX_PAGE),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Read-only, bounded, oldest first. Every entry is rechecked against the current task and date."""
    today = _local_today(clock, settings)
    with read_snapshot(conn):  # one consistent snapshot, no writer reservation; nothing is written
        rows = follow_up_ledger.list_entries(
            conn, task_id=task_id, after_id=int(cursor) if cursor is not None else None, limit=limit + 1
        )
        has_more = len(rows) > limit
        rows = rows[:limit]
        entries = [follow_up_ledger.entry_view(conn, row, today) for row in rows]
    return {
        "today": today.isoformat(),
        "timezone": settings.timezone,
        "entries": entries,
        "next_cursor": str(rows[-1]["id"]) if has_more else None,
    }


@router.get("/follow-up-ledger/{entry_id}")
def get_follow_up_ledger_entry(
    entry_id: str = Path(pattern=r"^ful_[0-9a-f]{32}$"),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Read-only recheck of one entry; an expiry is computed for today and never persisted."""
    today = _local_today(clock, settings)
    with read_snapshot(conn):
        row = follow_up_ledger.get_entry(conn, entry_id)
        if row is None:
            raise api_error(404, "ledger_entry_not_found", "No follow-up ledger entry with this id.")
        return follow_up_ledger.entry_view(conn, row, today)


class RecordingClockCorrection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # ISO 8601 with an explicit UTC offset; validated by recording_clock.validate_clock.
    start: str = Field(min_length=1, max_length=64)
    end: str | None = Field(default=None, min_length=1, max_length=64)
    # Private admin text: returned only by admin endpoints, never in read-scope views.
    reason: str = Field(min_length=1, max_length=recording_clock.MAX_REASON_CHARS)
    # Required optimistic check: the recording_clock.revision the admin saw (0 = never corrected).
    expected_revision: int = Field(ge=0)


def _clock_response(conn: sqlite3.Connection, recording_id: str, changed: bool | None = None) -> dict[str, Any]:
    row = queries.get_recording(conn, recording_id)
    if row is None:
        raise api_error(404, "recording_not_found", "No recording with this id.")
    response: dict[str, Any] = {
        "recording_id": recording_id,
        "revision": row["clock_revision"],
        "recording_time": recording_time_view(row),
        "recording_clock": recording_clock_view(row),
        "audio_retention": recording_view(row)["audio_retention"],
        "history": [
            {
                "revision": h["revision"],
                "start": iso_from_ms(h["start_at_ms"]),
                "start_input": h["start_input"],
                "end": iso_from_ms(h["end_at_ms"]),
                "end_input": h["end_input"],
                "reason": h["reason"],
                "previous_start": iso_from_ms(h["previous_start_at_ms"]),
                "previous_end": iso_from_ms(h["previous_end_at_ms"]),
                "previous_audio_expires_at": iso_from_ms(h["previous_audio_expires_at_ms"]),
                "audio_expires_at": iso_from_ms(h["audio_expires_at_ms"]),
                "created_at": iso_from_ms(h["created_at_ms"]),
            }
            for h in recording_clock.list_clock_revisions(conn, recording_id)
        ],
    }
    if changed is not None:
        response["changed"] = changed
    return response


@router.get("/recordings/{recording_id}/clock")
def get_recording_clock(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Current clock revision, effective and ingest clocks, receipt and the full correction history."""
    return _clock_response(conn, recording_id)


@router.post("/recordings/{recording_id}/clock-corrections")
def correct_recording_clock(
    body: RecordingClockCorrection,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    settings: Settings = Depends(get_settings),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Corrects the clock of an existing recording in one write transaction (see agentch.recording_clock).

    expected_revision must match (409 otherwise). Invalid input is rejected before any write. A
    request equal to the clock in force appends nothing (changed: false). Audio expiry can only
    move earlier; nothing is deleted here, and transcripts, citations, jobs and due dates are not
    rewritten. Recording-date-dependent tasks are held until POST /v1/admin/tasks/{id}/due-revalidation.
    """
    try:
        with transaction(conn):
            outcome = recording_clock.apply_correction(
                conn, recording_id, start=body.start, end=body.end, reason=body.reason,
                expected_revision=body.expected_revision, retention_days=settings.audio_retention_days,
                max_future_skew_ms=settings.recorded_at_max_future_skew_seconds * 1000,
                now_ms=to_ms(clock()), token_id=principal.token_id,
            )
            response = _clock_response(conn, recording_id, outcome.changed)
    except recording_clock.ClockCorrectionError as exc:
        raise api_error(exc.status, exc.code, exc.message) from None
    return response


class TaskDueRevalidation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Required: the recording clock revision the admin reviewed (task due_revalidation.current_clock_revision).
    expected_clock_revision: int = Field(ge=0)


@router.post("/tasks/{task_id}/due-revalidation")
def revalidate_task_due(
    body: TaskDueRevalidation,
    task_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    settings: Settings = Depends(get_settings),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Explicitly re-derives a clock-held due date under the current effective clock (audited).

    Review state, completion, task text and the transcript revision guard are unchanged, so a task
    held for a source correction stays held. No-op (changed: false) when nothing is held.
    """
    try:
        with transaction(conn):
            outcome = recording_clock.revalidate_task_due(
                conn, task_id, expected_clock_revision=body.expected_clock_revision, tz=settings.tz,
                now_ms=to_ms(clock()), token_id=principal.token_id,
            )
    except recording_clock.ClockCorrectionError as exc:
        raise api_error(exc.status, exc.code, exc.message) from None
    return {**task_view(queries.get_task(conn, task_id)), "changed": outcome.changed}


class TranscriptErasurePreview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Must repeat the path id exactly, so a mistyped or copied URL alone cannot select a recording.
    recording_id: str = Field(pattern=RECORDING_ID_PATTERN)


class TranscriptErasureConfirm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recording_id: str = Field(pattern=RECORDING_ID_PATTERN)
    preview_token: str = Field(pattern=r"^tep_[0-9a-f]{64}$")
    confirm: Literal[True]

    @field_validator("confirm", mode="before")
    @classmethod
    def require_json_true(cls, value: object) -> object:
        if value is not True:
            raise ValueError("confirm must be the JSON boolean true")
        return value


def _require_same_recording(path_id: str, body_id: str) -> None:
    if path_id != body_id:
        raise api_error(422, "recording_id_mismatch", "recording_id in the body must equal the recording in the path.")


@router.post("/recordings/{recording_id}/transcript-erasure/preview")
def preview_transcript_erasure(
    body: TranscriptErasurePreview,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Read-only: counts what an erasure would delete and returns an opaque preview_token (no text)."""
    _require_same_recording(recording_id, body.recording_id)
    try:
        with transaction(conn):  # one consistent snapshot; nothing is written
            existing = transcript_erasure.erasure_marker(conn, recording_id)
            if existing is not None:
                return {"recording_id": recording_id, "already_erased": True,
                        "erasure": transcript_erasure.marker_view(existing)}
            plan = transcript_erasure.build_plan(conn, recording_id)
    except transcript_erasure.ErasureError as exc:
        raise api_error(exc.status, exc.code, exc.message) from None
    return {
        "recording_id": recording_id,
        "already_erased": False,
        "preview_token": plan.preview_token,
        "would_erase": plan.counts(),
        "kept": ["recording", "audio_files", "audio_retention_deadline", "chunks", "jobs", "usage_events",
                 "recording_clock_revisions"],
    }


@router.post("/recordings/{recording_id}/transcript-erasure")
def confirm_transcript_erasure(
    body: TranscriptErasureConfirm,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Erases the recording's transcript text atomically (see agentch.transcript_erasure).

    409 stale_preview when anything changed since the preview. Repeating after success returns the
    same marker with changed: false. Audio, retention and other recordings are untouched.
    """
    _require_same_recording(recording_id, body.recording_id)
    try:
        with transaction(conn):
            marker, changed = transcript_erasure.confirm(
                conn, recording_id, body.preview_token, now_ms=to_ms(clock()), token_id=principal.token_id
            )
    except transcript_erasure.ErasureError as exc:
        raise api_error(exc.status, exc.code, exc.message) from None
    return {"recording_id": recording_id, "changed": changed, "erasure": transcript_erasure.marker_view(marker)}


class SegmentErasurePreview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Both must repeat the path exactly, so a mistyped or copied URL alone cannot select a segment.
    recording_id: str = Field(pattern=RECORDING_ID_PATTERN)
    segment_id: int = Field(ge=1, strict=True)


class SegmentErasureConfirm(SegmentErasurePreview):
    preview_token: str = Field(pattern=r"^tse_[0-9a-f]{64}$")
    confirm: Literal[True]

    @field_validator("confirm", mode="before")
    @classmethod
    def require_json_true(cls, value: object) -> object:
        if value is not True:
            raise ValueError("confirm must be the JSON boolean true")
        return value


def _require_same_segment(recording_id: str, segment_id: int, body: SegmentErasurePreview) -> None:
    _require_same_recording(recording_id, body.recording_id)
    if body.segment_id != segment_id:
        raise api_error(422, "segment_id_mismatch", "segment_id in the body must equal the segment in the path.")


@router.post("/recordings/{recording_id}/segments/{segment_id}/erasure/preview")
def preview_segment_erasure(
    body: SegmentErasurePreview,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    segment_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Read-only: counts what erasing this one segment would delete; opaque preview_token (no text)."""
    _require_same_segment(recording_id, segment_id, body)
    try:
        with transaction(conn):  # one consistent snapshot; nothing is written
            existing = segment_erasure.tombstone(conn, segment_id)
            if existing is not None and existing["recording_id"] == recording_id:
                return {"recording_id": recording_id, "segment_id": segment_id, "already_erased": True,
                        "erasure": segment_erasure.tombstone_view(existing)}
            plan = segment_erasure.build_plan(conn, recording_id, segment_id)
    except transcript_erasure.ErasureError as exc:
        raise api_error(exc.status, exc.code, exc.message) from None
    return {
        "recording_id": recording_id,
        "segment_id": segment_id,
        "already_erased": False,
        "preview_token": plan.preview_token,
        "would_erase": plan.counts(),
        # Schema 14: admin comparison artifacts (alternate text and notes) deleted with the segment.
        "comparison_artifacts": plan.comparisons,
        "kept": ["recording", "audio_files", "audio_retention_deadline", "chunks", "jobs", "usage_events",
                 "recording_clock_revisions", "other_segments", "speaker_slots_used_by_other_segments"],
    }


@router.post("/recordings/{recording_id}/segments/{segment_id}/erasure")
def confirm_segment_erasure(
    body: SegmentErasureConfirm,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    segment_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Erases one segment's text and derivatives atomically (see agentch.segment_erasure).

    409 stale_preview when anything in the recording's transcript changed since the preview. A repeat
    after success returns the same tombstone with changed: false. Nothing else is deleted.
    """
    _require_same_segment(recording_id, segment_id, body)
    try:
        with transaction(conn):
            row, changed = segment_erasure.confirm(
                conn, recording_id, segment_id, body.preview_token, now_ms=to_ms(clock()), token_id=principal.token_id
            )
    except transcript_erasure.ErasureError as exc:
        raise api_error(exc.status, exc.code, exc.message) from None
    return {"recording_id": recording_id, "segment_id": segment_id, "changed": changed,
            "erasure": segment_erasure.tombstone_view(row)}


@router.get("/recordings/{recording_id}/segment-erasures")
def list_segment_erasures(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Read-only list of this recording's segment tombstones (ids, offsets, counts; never text)."""
    _require_recording(conn, recording_id)
    rows = segment_erasure.list_tombstones(conn, recording_id)
    return {"recording_id": recording_id, "segment_erasures": [segment_erasure.tombstone_view(r) for r in rows]}


@router.get("/recordings/{recording_id}/retranscription-preflight")
def retranscription_preflight(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
    store: AudioStore = Depends(get_store),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    """Read-only preflight snapshot (see agentch.retranscription_preflight). execution_supported is
    always false: nothing is queued, retried, sent to a provider or changed, and audio is never read.
    """
    now_ms = to_ms(clock())
    with read_snapshot(conn):  # one consistent snapshot, no writer reservation; nothing is written
        try:
            return retranscription_preflight_module.build(conn, store, recording_id, now_ms)
        except retranscription_preflight_module.RecordingNotFound:
            raise api_error(404, "recording_not_found", "No recording with this id.") from None


class TranscriptComparisonCreate(BaseModel):
    """Alternate text an admin obtained elsewhere, registered for side-by-side comparison only."""

    model_config = ConfigDict(extra="forbid")
    # Admin-chosen name of the alternate text's origin; free text, never interpreted.
    label: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=4000)
    note: str | None = Field(default=None, max_length=500)
    # Required optimistic check: the segment's history_version the admin compared against (0 = never revised).
    expected_revision_version: StrictInt = Field(ge=0)


def _comparison_view(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    """Side by side: the source (immutable citation, machine text, current text) and the candidate stay distinct."""
    rid, sid = row["recording_id"], row["segment_id"]
    segment = queries.get_segment(conn, rid, sid)
    if segment is None:  # rows are deleted with their segment; never shown without one
        raise api_error(404, "comparison_not_found", "No transcript comparison with this id.")
    current_version = segment["revision_version"] or 0
    basis = row["source_revision_version"]
    stale = current_version != basis
    return {
        "kind": transcript_comparison.KIND,
        "comparison_id": row["comparison_id"],
        "recording_id": rid,
        "segment_id": sid,
        "source": {
            "citation": citation_view(rid, sid, segment["start_ms"], segment["end_ms"]),
            "original": {"kind": TEXT_KIND_MACHINE, "text": segment["original_text"]},
            "current": {**transcript_view(segment), "text": segment["text"]},
        },
        "candidate": {
            "kind": transcript_comparison.CANDIDATE_KIND,
            "label": row["label"],
            "text": row["text"],
            "note": row["note"],
            "registered_at": iso_from_ms(row["created_at_ms"]),
            "source_revision_version": basis,
            "source_revision_ref": revision_ref(rid, sid, basis) if basis else None,
            "adopted": False,
        },
        "stale": stale,
        "stale_reason": "source_revised" if stale else None,
        "current_revision_version": current_version,
        "notice": transcript_comparison.NOTICE,
    }


@router.post("/recordings/{recording_id}/segments/{segment_id}/comparisons")
def register_transcript_comparison(
    body: TranscriptComparisonCreate,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    segment_id: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Stores admin-supplied alternate text next to one segment (see agentch.transcript_comparison).

    Not a re-transcription and never adopted: the segment, its corrections, tasks and search are unchanged.
    One comparison per segment history version; an identical replay returns it with changed: false.
    """
    label, text = clean_text(body.label), clean_text(body.text)
    if not label or not text:
        raise api_error(422, "invalid_text", "label and text must contain visible characters")
    note = (clean_text(body.note) or None) if body.note else None
    try:
        with transaction(conn):
            outcome = transcript_comparison.register(
                conn, recording_id, segment_id, label=label, text=text, note=note,
                expected_revision_version=body.expected_revision_version, now_ms=to_ms(clock()),
                token_id=principal.token_id,
            )
            view = _comparison_view(conn, outcome.row)
    except transcript_comparison.ComparisonError as exc:
        raise api_error(exc.status, exc.code, exc.message) from None
    return {**view, "changed": outcome.changed}


@router.get("/recordings/{recording_id}/segments/{segment_id}/comparisons")
def list_transcript_comparisons(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    segment_id: int = Path(ge=1),
    cursor: str | None = Query(default=None, max_length=18, pattern=r"^[0-9]{1,18}$"),
    limit: int = Query(default=10, ge=1, le=transcript_comparison.MAX_PAGE),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Read-only, bounded, oldest first."""
    with read_snapshot(conn):
        try:
            rows = transcript_comparison.list_for_segment(
                conn, recording_id, segment_id, after_id=int(cursor) if cursor else None, limit=limit + 1
            )
        except transcript_comparison.ComparisonError as exc:
            raise api_error(exc.status, exc.code, exc.message) from None
        has_more = len(rows) > limit
        rows = rows[:limit]
        return {
            "recording_id": recording_id,
            "segment_id": segment_id,
            "comparisons": [_comparison_view(conn, r) for r in rows],
            "next_cursor": str(rows[-1]["id"]) if has_more else None,
        }


@router.get("/transcript-comparisons/{comparison_id}")
def get_transcript_comparison(
    comparison_id: str = Path(pattern=r"^tcm_[0-9a-f]{32}$"),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    with read_snapshot(conn):
        row = transcript_comparison.get(conn, comparison_id)
        if row is None:
            raise api_error(404, "comparison_not_found", "No transcript comparison with this id.")
        return _comparison_view(conn, row)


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
        if conn.execute(
            "SELECT 1 FROM segment_erasures WHERE recording_id = ? LIMIT 1", (row["recording_id"],)
        ).fetchone() is not None:
            raise api_error(
                409, "segment_erasure_hold",
                "A segment of this recording was erased; it is never transcribed again.",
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
