"""JSON shapes returned to agents. No view contains file paths, audio URLs or replay links."""

from __future__ import annotations

import sqlite3
from datetime import date
from typing import Any

from agentch import queries
from agentch.follow_up_evidence import evidence_key
from agentch.intake import AUDAY_FILENAME_BASIS
from agentch.recording_clock import CLOCK_BASIS_ADMIN, due_depends_on_clock, due_needs_revalidation
from agentch.task_cancellation import cancellation_view
from agentch.textutil import build_snippet
from agentch.timeutil import iso_from_ms, utc_offset_of

# recordings.occurred_at_ms holds the server receive time when the source time was not
# trusted. Views must therefore read recording/speech instants only through the helpers
# below, which return None for an unknown time instead of the receive time.
#
# Rows come from queries.* / recording_clock.CLOCK_COLUMNS, where occurred_at_ms and
# recorded_at_trusted are the EFFECTIVE clock (an admin correction when one is in force) and
# ingest_* hold the immutable ingest clock.
TIME_BASIS_SOURCE = "device_recorded_at"
TIME_BASIS_ADMIN = CLOCK_BASIS_ADMIN
TIME_BASIS_UNKNOWN = "unknown"
# Absolute speech times are known only to the window of the transcription chunk.
SPEECH_TIME_PRECISION = "chunk"


def clock_corrected(row: sqlite3.Row) -> bool:
    return row["clock_start_at_ms"] is not None


def time_basis(row: sqlite3.Row) -> str:
    """Admin trust is reported separately from source (device/manual intake) trust."""
    if clock_corrected(row):
        return TIME_BASIS_ADMIN
    if not row["recorded_at_trusted"]:
        return TIME_BASIS_UNKNOWN
    if "ingest_recorded_at_basis" in row.keys() and row["ingest_recorded_at_basis"] == AUDAY_FILENAME_BASIS:
        return AUDAY_FILENAME_BASIS
    return TIME_BASIS_SOURCE


def trusted_start_ms(row: sqlite3.Row) -> int | None:
    return row["occurred_at_ms"] if row["recorded_at_trusted"] else None


def speech_time_view(row: sqlite3.Row) -> dict[str, Any]:
    """spoken_at plus the chunk window it stands for. All instants are null for unknown time.

    spoken_at is the absolute start of the containing chunk, not an individual utterance
    timestamp. Citation offsets (start_ms/end_ms) are unaffected and stay stable. A segment
    whose chunk row is missing (chunk columns NULL from the LEFT JOIN) also gets null times.
    """
    start_ms = trusted_start_ms(row)
    chunk_known = start_ms is not None and row["chunk_start_ms"] is not None
    chunk_start = start_ms + row["chunk_start_ms"] if chunk_known else None
    chunk_end = start_ms + row["chunk_end_ms"] if chunk_known else None
    return {
        "spoken_at": iso_from_ms(chunk_start),
        "time_basis": time_basis(row),
        "time_precision": SPEECH_TIME_PRECISION,
        "spoken_within": {"start": iso_from_ms(chunk_start), "end": iso_from_ms(chunk_end)},
    }


def _ingest_time_view(row: sqlite3.Row) -> dict[str, Any]:
    """The immutable clock decided at intake, independent of any admin correction."""
    start_ms = row["ingest_occurred_at_ms"] if row["ingest_recorded_at_trusted"] else None
    duration_ms = row["duration_ms"]
    # A trusted explicit source end (schema 7, manual intake) wins. Otherwise the end is derived
    # only from a trusted start plus the measured duration. Receipt is never used; a filename only
    # via the opt-in native Auday start (basis 'auday_native_filename_utc').
    end_ms = row["source_end_at_ms"] if start_ms is not None else None
    end_basis = "client_recorded_end_at" if end_ms is not None else None
    if end_ms is None and start_ms is not None and duration_ms is not None:
        end_ms, end_basis = start_ms + duration_ms, "source_start_plus_measured_duration"
    return {
        "source_start": iso_from_ms(start_ms),
        "source_end": iso_from_ms(end_ms),
        "source_end_basis": end_basis,
        # Intake decision on an explicit recorded_end_at (null when none was sent).
        "end_input_basis": row["recorded_end_basis"],
        # Only the UTC offset written in the trusted source timestamp; no IANA zone is known.
        "source_utc_offset": utc_offset_of(row["client_recorded_at"]) if start_ms is not None else None,
        "trust": "trusted" if start_ms is not None else "unknown",
        "basis": row["recorded_at_basis"],
        "received_at": iso_from_ms(row["received_at_ms"]),
        "measured_duration_ms": duration_ms,
    }


def recording_time_view(row: sqlite3.Row) -> dict[str, Any]:
    """Effective start/end, receipt time and their basis. Receipt never stands in for start/end.

    Without an admin correction this is exactly the ingest clock. With one, start/end come from
    the correction and trust/basis say 'admin_corrected'/'admin_clock_correction', never the
    source's; an end not given by the admin is derived from the corrected start + duration.
    """
    if not clock_corrected(row):
        return _ingest_time_view(row)
    start_ms = row["clock_start_at_ms"]
    duration_ms = row["duration_ms"]
    end_ms, end_basis = row["clock_end_at_ms"], CLOCK_BASIS_ADMIN
    if end_ms is None:
        end_basis = None
        if duration_ms is not None:
            end_ms, end_basis = start_ms + duration_ms, "corrected_start_plus_measured_duration"
    return {
        "source_start": iso_from_ms(start_ms),
        "source_end": iso_from_ms(end_ms),
        "source_end_basis": end_basis,
        "end_input_basis": row["recorded_end_basis"],
        "source_utc_offset": utc_offset_of(row["clock_start_input"]),
        "trust": "admin_corrected",
        "basis": CLOCK_BASIS_ADMIN,
        "received_at": iso_from_ms(row["received_at_ms"]),
        "measured_duration_ms": duration_ms,
    }


def recording_clock_view(row: sqlite3.Row) -> dict[str, Any]:
    """Clock revision state (read scope). Never contains the admin's private reason."""
    return {
        "revision": row["clock_revision"],
        "effective_basis": time_basis(row),
        "corrected": clock_corrected(row),
        "ingest": _ingest_time_view(row),
        "audio_expiry_shortened_by_revision": row["audio_expiry_clock_revision"],
    }


def retention_basis(row: sqlite3.Row) -> str:
    """The basis stored at intake (schema 7); legacy rows mirror the schema 6 rule
    min(trusted source start, receipt).

    Deadlines are stored at intake and never moved later, so audio is not kept longer
    than before, and a later-measured duration cannot shorten or extend them.
    """
    if row["retention_basis"] is not None:
        return row["retention_basis"]
    if row["ingest_recorded_at_trusted"] and row["ingest_occurred_at_ms"] <= row["received_at_ms"]:
        return "source_start"
    return "server_received_at_fallback"


RELATION_SELF = "self"
RELATION_OTHER = "other"
RELATION_UNKNOWN = "unknown"


def speaker_relation(label: str | None, is_self: int | None, self_label: str | None) -> str:
    """How a speaker slot relates to the recording owner, from the explicit admin marker only.

    'self': the admin marked this slot as the owner. 'other': the admin marked a different
    slot in the same recording, and only one slot can be self. 'unknown': no label, or no
    slot in this recording is marked. First-person wording, names and labels never imply self.
    """
    if label is None or is_self is None:
        return RELATION_UNKNOWN
    if is_self:
        return RELATION_SELF
    if self_label is not None:
        return RELATION_OTHER
    return RELATION_UNKNOWN


def speaker_view(
    label: str | None,
    display_name: str | None,
    speaker_id: str | None = None,
    relation: str = RELATION_UNKNOWN,
) -> dict[str, Any]:
    """display_name is set only by an admin; null means unnamed. Names are never inferred.

    speaker_id is the stable opaque id of the recording-local slot; it survives renames and
    resets and is never shared between recordings. relation_to_owner is self/other/unknown.
    """
    if label is None:
        return {
            "label": None, "display_name": None, "status": "unknown",
            "speaker_id": None, "relation_to_owner": RELATION_UNKNOWN,
        }
    return {
        "label": label, "display_name": display_name, "status": "labeled",
        "speaker_id": speaker_id, "relation_to_owner": relation,
    }


def speaker_row_view(row: sqlite3.Row, self_label: str | None) -> dict[str, Any]:
    """A recording_speakers row (label, display_name, speaker_id, is_self)."""
    return speaker_view(
        row["label"], row["display_name"], row["speaker_id"],
        speaker_relation(row["label"], row["is_self"], self_label),
    )


def chunk_speaker_view(row: sqlite3.Row) -> dict[str, Any] | None:
    """Anonymous speaker hint valid only inside one provider request (one chunk), or None.

    It is deliberately separate from "speaker" (the recording-level slot an admin can name): the same
    ordinal in two chunks, or two recordings, says nothing about whether the voice is the same. The
    key is scoped to the chunk ("c<chunk_index>-s<ordinal>") and compares equal only within that chunk.
    To confirm a speaker, an admin assigns the segment a recording-level label explicitly.
    """
    ordinal = row["chunk_speaker_ordinal"]
    if ordinal is None or row["chunk_index"] is None:
        return None
    return {
        "scope": "chunk",
        "chunk_index": row["chunk_index"],
        "ordinal": ordinal,
        "key": f"c{row['chunk_index']}-s{ordinal}",
        "source": row["chunk_speaker_source"],
        "identity": False,
    }


def citation_view(recording_id: str, segment_id: int, start_ms: int, end_ms: int) -> dict[str, Any]:
    return {
        "recording_id": recording_id,
        "segment_id": segment_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "ref": f"agentch:{recording_id}/segments/{segment_id}@{start_ms}-{end_ms}ms",
    }


TEXT_KIND_MACHINE = "machine_transcript"
TEXT_KIND_HUMAN = "human_correction"


def revision_ref(recording_id: str, segment_id: int, version: int) -> str:
    return f"agentch:{recording_id}/segments/{segment_id}/revisions/{version}"


def correction_in_force(row: sqlite3.Row) -> bool:
    return row["revision_action"] == "correct"


# Kind of a revision event. A clear restores the machine text; it carries no human text.
REVISION_KIND_CORRECTION = TEXT_KIND_HUMAN
REVISION_KIND_CLEAR = "correction_cleared"


def revision_kind(action: str) -> str:
    return REVISION_KIND_CORRECTION if action == "correct" else REVISION_KIND_CLEAR


HOLD_NEEDS_RECHECK = "needs_recheck"
HOLD_CORRECTION_IN_FORCE = "correction_in_force"


def task_needs_recheck(row: sqlite3.Row) -> bool:
    """True when the source segment has a revision event the last explicit review did not observe."""
    latest = row["revision_version"]
    return latest is not None and row["review_evidence_version"] != latest


def follow_up_hold(row: sqlite3.Row) -> str | None:
    """Why the task is held from follow-ups on evidence grounds; mirrors queries.FOLLOW_UP_EVIDENCE_OK."""
    if task_needs_recheck(row):
        return HOLD_NEEDS_RECHECK
    if correction_in_force(row):
        return HOLD_CORRECTION_IN_FORCE
    return None


def revision_view(row: sqlite3.Row) -> dict[str, Any]:
    """One immutable revision event (read scope). No admin note, token or row id.

    A 'correction_cleared' event has text null: it restored the machine transcript and is not
    human text. superseded is true when a later revision event exists.
    """
    is_correction = row["action"] == "correct"
    return {
        "version": row["version"],
        "kind": revision_kind(row["action"]),
        "text": row["text"] if is_correction else None,
        "created_at": iso_from_ms(row["created_at_ms"]),
        "evidence_ref": revision_ref(row["recording_id"], row["segment_id"], row["version"]),
        "superseded": row["version"] < row["latest_version"],
        "latest_version": row["latest_version"],
    }


def transcript_view(row: sqlite3.Row, *, original: bool = False) -> dict[str, Any]:
    """Which text is shown and why. No confidence score is reported; none is known.

    kind is 'human_correction' when an admin correction is in force (and the original was
    not explicitly requested), else 'machine_transcript'. history_version is the latest
    revision event (correction or clear) or null when the segment was never revised.
    """
    corrected = correction_in_force(row)
    shows_correction = corrected and not original
    version = row["revision_version"]
    return {
        "kind": TEXT_KIND_HUMAN if shows_correction else TEXT_KIND_MACHINE,
        "source": "original" if original else "current",
        "version": version if shows_correction else None,
        "corrected_at": iso_from_ms(row["revision_created_at_ms"]) if shows_correction else None,
        "evidence_ref": (
            revision_ref(row["recording_id"], row["segment_id"], version) if shows_correction else None
        ),
        # True when this is original text that a correction currently supersedes.
        "superseded": original and corrected,
        "history_version": version,
    }


def segment_view(
    row: sqlite3.Row, terms: list[str] | None = None, *, original: bool = False, include_original: bool = False
) -> dict[str, Any]:
    """original=True shows the immutable machine text (a distinct source); otherwise the current text."""
    text = row["original_text"] if original else row["text"]
    view: dict[str, Any] = {
        "citation": citation_view(row["recording_id"], row["segment_id"], row["start_ms"], row["end_ms"]),
        **speech_time_view(row),
        "speaker": speaker_view(
            row["speaker_label"], row["speaker_display_name"], row["speaker_id"],
            speaker_relation(row["speaker_label"], row["speaker_is_self"], row["self_label"]),
        ),
        "chunk_speaker": chunk_speaker_view(row),
        "transcript": transcript_view(row, original=original),
    }
    if include_original and not original and correction_in_force(row):
        view["original"] = {"kind": TEXT_KIND_MACHINE, "superseded": True, "text": row["original_text"]}
    if terms is None:
        view["text"] = text
    else:
        snippet, truncated = build_snippet(text, terms)
        view["snippet"] = snippet
        view["snippet_truncated"] = truncated
    return view


def recording_view(row: sqlite3.Row, speakers: list[sqlite3.Row] | None = None) -> dict[str, Any]:
    view: dict[str, Any] = {
        "recording_id": row["id"],
        "source": row["source"],
        "status": row["status"],
        # Kept for compatibility: equals recording_time.source_start (null when unknown).
        "occurred_at": iso_from_ms(trusted_start_ms(row)),
        "time_basis": time_basis(row),
        "received_at": iso_from_ms(row["received_at_ms"]),
        "recording_time": recording_time_view(row),
        "recording_clock": recording_clock_view(row),
        "duration_ms": row["duration_ms"],
        "speech_ms": row["speech_ms"],
        "segment_count": row["segment_count"],
        # Null unless an admin erased this recording's transcript (FR-07). Never contains erased text.
        "transcript_erasure": (
            {
                "erased": True,
                "erasure_id": row["transcript_erasure_id"],
                "erased_at": iso_from_ms(row["transcript_erased_at_ms"]),
                "segments_erased": row["transcript_segments_erased"],
                "tasks_erased": row["transcript_tasks_erased"],
            }
            if row["transcript_erasure_id"] is not None else None
        ),
        # Number of segments an admin erased individually (FR-07 per-segment erasure). A count only:
        # erased segment ids, offsets and text are never shown to read scope.
        "segments_erased_individually": row["segments_erased_individually"],
        "diarization_status": row["diarization_status"],
        "transcription": {
            "provider": row["transcription_provider"],
            "model": row["transcription_model"],
            "transcribed_at": iso_from_ms(row["transcribed_at_ms"]),
        },
        "audio_retention": {
            "expires_at": iso_from_ms(row["audio_expires_at_ms"]),
            "basis": retention_basis(row),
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
        self_label = next((s["label"] for s in speakers if s["is_self"]), None)
        view["speakers"] = [speaker_row_view(s, self_label) for s in speakers]
        # The admin-marked owner slot of this recording, or null when none is marked.
        view["self_speaker"] = next(
            (speaker_row_view(s, self_label) for s in speakers if s["is_self"]), None
        )
    return view


def task_view(row: sqlite3.Row) -> dict[str, Any]:
    owner = None
    owner_relation = RELATION_UNKNOWN
    if row["owner_label"] is not None:
        owner_relation = speaker_relation(row["owner_label"], row["owner_is_self"], row["self_label"])
        owner = speaker_view(row["owner_label"], row["owner_display_name"], row["owner_speaker_id"], owner_relation)
    return {
        "task_id": row["id"],
        "text": row["text"],
        "kind": row["kind"],
        "commitment": row["commitment"],
        "owner": owner,
        # self only when the owner slot is admin-marked as the recording owner. A null owner
        # (requests, third parties, unknown speaker) is always 'unknown', never self.
        "owner_relation": owner_relation,
        # Who spoke the source segment, which may differ from the owner (e.g. a request).
        "source_speaker": speaker_view(
            row["source_speaker_label"], row["source_speaker_display_name"], row["source_speaker_id"],
            speaker_relation(row["source_speaker_label"], row["source_speaker_is_self"], row["self_label"]),
        ),
        "due": {
            "text": row["due_text"],
            "date": row["due_date"],
            "basis": row["due_date_basis"],
            "reference": _due_reference(row),
        },
        # A recording-date-dependent due date is tied to the clock revision it was derived under.
        # After a clock correction it is held from follow-ups (and its date left unchanged) until
        # an admin revalidates it explicitly.
        "due_revalidation": {
            "depends_on_recording_clock": due_depends_on_clock(row),
            "derived_at_clock_revision": row["due_clock_revision"],
            "current_clock_revision": row["clock_revision"],
            "needs_revalidation": due_needs_revalidation(row),
        },
        "source": {
            **citation_view(row["recording_id"], row["segment_id"], row["start_ms"], row["end_ms"]),
            **speech_time_view(row),
            # Tasks were extracted from the machine transcript and are never regenerated. When
            # an admin correction is now in force for the source segment, it is flagged here
            # (with its evidence ref) instead of silently rewriting the task text.
            "evidence": {
                "extracted_from": TEXT_KIND_MACHINE,
                "segment_corrected": correction_in_force(row),
                "correction_version": row["revision_version"] if correction_in_force(row) else None,
                "correction_ref": (
                    revision_ref(row["recording_id"], row["segment_id"], row["revision_version"])
                    if correction_in_force(row) else None
                ),
                # Latest revision event of the source segment (correction or clear), null when
                # never revised; its ref resolves via GET .../segments/{id}/revisions/{version}.
                "latest_revision_version": row["revision_version"],
                "latest_revision_kind": (
                    revision_kind(row["revision_action"]) if row["revision_version"] is not None else None
                ),
                "latest_revision_ref": (
                    revision_ref(row["recording_id"], row["segment_id"], row["revision_version"])
                    if row["revision_version"] is not None else None
                ),
                # The latest revision version an admin observed at the last explicit review
                # (null: none existed then). Never rewritten by corrections.
                "reviewed_revision_version": row["review_evidence_version"],
                "needs_recheck": task_needs_recheck(row),
                # null, 'needs_recheck' or 'correction_in_force'; a held task is not a follow-up.
                "follow_up_hold": follow_up_hold(row),
            },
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
        # Set only by an explicit admin cancel/restore (schema 12); 'canceled' tasks leave follow-ups
        # and the default task list. Status, revision and time only: the private reason is admin-only.
        "cancellation": cancellation_view(row),
    }


DUE_DATE_TRUSTED = "trusted"
DUE_DATE_WITHHELD = "withheld"
DUE_DATE_NONE = "none"


def _confirmed_due_view(row: sqlite3.Row) -> dict[str, Any]:
    """Due fields for the confirmed-open view. A computed date is shown only when it is trusted.

    text is the verbatim due expression (an untrusted quotation). A computed date that fails the
    follow-up trust gates (guessed year, unanchored relative date, stale clock revision) is
    returned as null with date_status 'withheld' and the reason, so a consumer never presents it
    as authoritative. date_status 'none' means no date could be computed (possibly no deadline).
    """
    if row["due_date"] is None:
        status, reason, shown = DUE_DATE_NONE, None, None
    else:
        reason = queries.due_date_withheld_reason(row)
        status = DUE_DATE_WITHHELD if reason is not None else DUE_DATE_TRUSTED
        shown = row["due_date"] if reason is None else None
    return {
        "text": row["due_text"],
        "date": shown,
        "date_status": status,
        "withheld_reason": reason,
        "basis": row["due_date_basis"],
    }


def confirmed_open_task_view(row: sqlite3.Row) -> dict[str, Any]:
    """A task from queries.list_confirmed_open_tasks, reduced to what an assistant may rely on.

    Every row already passed the server-side gates (accepted, open, not canceled, usable evidence),
    so completion, cancellation and hold fields are omitted. Admin review/completion notes and the
    cancellation reason are never included. owner_relation is the explicit owner marker only.
    """
    owner = None
    owner_relation = RELATION_UNKNOWN
    if row["owner_label"] is not None:
        owner_relation = speaker_relation(row["owner_label"], row["owner_is_self"], row["self_label"])
        owner = speaker_view(row["owner_label"], row["owner_display_name"], row["owner_speaker_id"], owner_relation)
    latest_version = row["revision_version"]
    return {
        "task_id": row["id"],
        "text": row["text"],
        "kind": row["kind"],
        "commitment": row["commitment"],
        "owner": owner,
        "owner_relation": owner_relation,
        "source_speaker": speaker_view(
            row["source_speaker_label"], row["source_speaker_display_name"], row["source_speaker_id"],
            speaker_relation(row["source_speaker_label"], row["source_speaker_is_self"], row["self_label"]),
        ),
        "due": _confirmed_due_view(row),
        "source": {
            **citation_view(row["recording_id"], row["segment_id"], row["start_ms"], row["end_ms"]),
            **speech_time_view(row),
            "evidence": {
                "extracted_from": TEXT_KIND_MACHINE,
                # Under the gate this is null (never revised) or a clear the review observed.
                "latest_revision_version": latest_version,
                "latest_revision_kind": revision_kind(row["revision_action"]) if latest_version is not None else None,
                "latest_revision_ref": (
                    revision_ref(row["recording_id"], row["segment_id"], latest_version)
                    if latest_version is not None else None
                ),
                "reviewed_revision_version": row["review_evidence_version"],
            },
        },
        "review": {
            "state": row["review_state"],
            "reviewed_at": iso_from_ms(row["reviewed_at_ms"]),
        },
    }


def _due_reference(row: sqlite3.Row) -> str | None:
    """How a recording-date-dependent due date was anchored; see task_extraction.REFERENCE_*."""
    if row["due_date_reference"] is not None:
        return row["due_date_reference"]
    if row["due_date_basis"] in ("relative_to_recording_time", "month_day_year_inferred"):
        # Extracted before schema 4 from the recording start date; not yet rechecked.
        return "legacy_recording_start_date"
    return None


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
        "change_key": queries.follow_up_change_key(row),
        # Opaque optimistic snapshot for POST /v1/admin/tasks/{id}/follow-up-ledger; not a dedupe key.
        "evidence_key": evidence_key(row),
    }
