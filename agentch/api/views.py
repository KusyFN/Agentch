"""JSON shapes returned to agents. No view contains file paths, audio URLs or replay links."""

from __future__ import annotations

import sqlite3
from datetime import date
from typing import Any

from agentch.textutil import build_snippet
from agentch.timeutil import iso_from_ms


def time_basis(recorded_at_trusted: int) -> str:
    return "device_recorded_at" if recorded_at_trusted else "server_received_at"


def speaker_view(label: str | None, display_name: str | None) -> dict[str, Any]:
    """display_name is set only by an admin; null means unnamed. Names are never inferred."""
    if label is None:
        return {"label": None, "display_name": None, "status": "unknown"}
    return {"label": label, "display_name": display_name, "status": "labeled"}


def citation_view(recording_id: str, segment_id: int, start_ms: int, end_ms: int) -> dict[str, Any]:
    return {
        "recording_id": recording_id,
        "segment_id": segment_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "ref": f"agentch:{recording_id}/segments/{segment_id}@{start_ms}-{end_ms}ms",
    }


def segment_view(row: sqlite3.Row, terms: list[str] | None = None) -> dict[str, Any]:
    view: dict[str, Any] = {
        "citation": citation_view(row["recording_id"], row["segment_id"], row["start_ms"], row["end_ms"]),
        "spoken_at": iso_from_ms(row["occurred_at_ms"] + row["start_ms"]),
        "time_basis": time_basis(row["recorded_at_trusted"]),
        "speaker": speaker_view(row["speaker_label"], row["speaker_display_name"]),
    }
    if terms is None:
        view["text"] = row["text"]
    else:
        snippet, truncated = build_snippet(row["text"], terms)
        view["snippet"] = snippet
        view["snippet_truncated"] = truncated
    return view


def recording_view(row: sqlite3.Row, speakers: list[sqlite3.Row] | None = None) -> dict[str, Any]:
    view: dict[str, Any] = {
        "recording_id": row["id"],
        "source": row["source"],
        "status": row["status"],
        "occurred_at": iso_from_ms(row["occurred_at_ms"]),
        "time_basis": time_basis(row["recorded_at_trusted"]),
        "received_at": iso_from_ms(row["received_at_ms"]),
        "duration_ms": row["duration_ms"],
        "speech_ms": row["speech_ms"],
        "segment_count": row["segment_count"],
        "diarization_status": row["diarization_status"],
        "transcription": {
            "provider": row["transcription_provider"],
            "model": row["transcription_model"],
            "transcribed_at": iso_from_ms(row["transcribed_at_ms"]),
        },
        "audio_retention": {
            "expires_at": iso_from_ms(row["audio_expires_at_ms"]),
            "purged_at": iso_from_ms(row["audio_purged_at_ms"]),
            "purged": row["audio_purged_at_ms"] is not None,
        },
        "provenance": {
            "content_sha256": row["content_sha256"],
            "byte_size": row["byte_size"],
            "client_model": row["client_model"],
            "recorded_at_basis": row["recorded_at_basis"],
        },
    }
    if speakers is not None:
        view["speakers"] = [speaker_view(s["label"], s["display_name"]) for s in speakers]
    return view


def task_view(row: sqlite3.Row) -> dict[str, Any]:
    owner = None
    if row["owner_label"] is not None:
        owner = speaker_view(row["owner_label"], row["owner_display_name"])
    return {
        "task_id": row["id"],
        "text": row["text"],
        "kind": row["kind"],
        "commitment": row["commitment"],
        "owner": owner,
        "due": {"text": row["due_text"], "date": row["due_date"], "basis": row["due_date_basis"]},
        "source": {
            **citation_view(row["recording_id"], row["segment_id"], row["start_ms"], row["end_ms"]),
            "spoken_at": iso_from_ms(row["occurred_at_ms"] + row["start_ms"]),
            "time_basis": time_basis(row["recorded_at_trusted"]),
        },
        "review": {
            "state": row["review_state"],
            "note": row["review_note"],
            "reviewed_at": iso_from_ms(row["reviewed_at_ms"]),
        },
        # Recorded only by an admin; 'completed' tasks leave the follow-up queue.
        "completion": {
            "status": "completed" if row["completed_at_ms"] is not None else "open",
            "completed_at": iso_from_ms(row["completed_at_ms"]),
            "note": row["completion_note"],
        },
    }


def follow_up_view(row: sqlite3.Row, today: date) -> dict[str, Any]:
    """A task_view plus urgency relative to `today` (server timezone).

    change_key changes only when the due date or review state changes, so a polling
    adapter can dedupe on it and re-notify only on a real change.
    """
    days_until_due = (date.fromisoformat(row["due_date"]) - today).days
    if days_until_due < 0:
        urgency = "overdue"
    elif days_until_due == 0:
        urgency = "due_today"
    else:
        urgency = "upcoming"
    return {
        **task_view(row),
        "urgency": urgency,
        "days_until_due": days_until_due,
        "change_key": f"task-{row['id']}:{row['due_date']}:{row['review_state']}",
    }
