"""Admin correction of an existing recording's clock (FR-01.3), schema 8.

The ingest clock (occurred_at_ms / recorded_at_trusted / client_recorded_at / recorded_at_basis),
the explicit source end columns and the receipt time are immutable provenance (a trigger enforces
it). A correction appends a numbered row to recording_clock_revisions and sets the *effective*
clock columns recordings.clock_start_at_ms / clock_end_at_ms in the same write transaction.

Every read path that places speech on the calendar (views, search/list date windows, ordering,
task extraction in the worker, the legacy due recheck and the due revalidation below) reads the
effective clock only through EFFECTIVE_START_SQL / EFFECTIVE_TRUSTED_SQL. Citation offsets are
on the original recording timeline and never change.

Audio expiry is only ever shortened: min(current expiry, min(anchor, receipt) + retention days),
anchor = corrected end, else corrected start. Nothing is deleted here; the timed purge and the
worker's retention checks act on the stored expiry as before. Already expired or purged recordings
can still be corrected (text metadata), and their logical expiry is never moved later.

Due dates derived from the recording date are never rewritten by a correction. Each task stores
the clock revision it was derived under (due_clock_revision); while that differs from the
recording's clock_revision the task is held from follow-ups until an admin explicitly revalidates
it (revalidate_task_due), which re-derives the date with the extraction rule and is audited.
"""

from __future__ import annotations

import sqlite3
import unicodedata
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from agentch.intake import _EARLIEST_PLAUSIBLE_RECORDING_MS, MAX_SOURCE_SPAN_MS
from agentch.task_extraction import DueReference, chunk_reference_date, find_due
from agentch.textutil import clean_text
from agentch.timeutil import DAY_MS, parse_aware_timestamp, to_ms

# Effective clock: an admin correction when one is in force, else the ingest clock. Use these
# instead of r.occurred_at_ms / r.recorded_at_trusted in every query that reads recording time.
EFFECTIVE_START_SQL = "COALESCE(r.clock_start_at_ms, r.occurred_at_ms)"
EFFECTIVE_TRUSTED_SQL = "(CASE WHEN r.clock_start_at_ms IS NOT NULL THEN 1 ELSE r.recorded_at_trusted END)"
# Aliased to the historical names so views keep one code path; ingest values get explicit names.
CLOCK_COLUMNS = f"""{EFFECTIVE_START_SQL} AS occurred_at_ms, {EFFECTIVE_TRUSTED_SQL} AS recorded_at_trusted,
       r.occurred_at_ms AS ingest_occurred_at_ms, r.recorded_at_trusted AS ingest_recorded_at_trusted,
       r.clock_revision, r.clock_start_at_ms, r.clock_end_at_ms, r.clock_start_input,
       r.recorded_at_basis AS ingest_recorded_at_basis"""

# A task's due date depends on the recording clock when it was resolved (or left unresolved)
# from the recording date. Explicit ISO dates, vague phrases and no due date do not.
CLOCK_DEPENDENT_BASES = ("relative_to_recording_time", "month_day_year_inferred")
# NULL-safe: a task without a due basis (NULL) must evaluate to 0, not NULL, or NOT(...) would
# also be NULL and silently drop the task from follow-ups.
DUE_DEPENDS_ON_CLOCK_SQL = (
    "(t.due_date_reference IS NOT NULL"
    " OR COALESCE(t.due_date_basis IN ('relative_to_recording_time', 'month_day_year_inferred'), 0))"
)
# Follow-up gate: fail closed on a due date derived under an older clock revision.
DUE_CLOCK_CURRENT_SQL = f"(NOT {DUE_DEPENDS_ON_CLOCK_SQL} OR t.due_clock_revision IS r.clock_revision)"

MAX_REASON_CHARS = 500
CLOCK_BASIS_ADMIN = "admin_clock_correction"


def due_depends_on_clock(row: sqlite3.Row) -> bool:
    return row["due_date_reference"] is not None or row["due_date_basis"] in CLOCK_DEPENDENT_BASES


def due_needs_revalidation(row: sqlite3.Row) -> bool:
    """Mirrors DUE_CLOCK_CURRENT_SQL (negated)."""
    return due_depends_on_clock(row) and row["due_clock_revision"] != row["clock_revision"]


class ClockCorrectionError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ValidatedClock:
    start_ms: int
    start_input: str
    end_ms: int | None
    end_input: str | None


def validate_clock(start: str, end: str | None, received_at_ms: int, max_future_skew_ms: int) -> ValidatedClock:
    """Same plausibility rules as intake: explicit UTC offset, not before 2015, not after receipt
    plus clock skew, end after start and within MAX_SOURCE_SPAN_MS. Age beyond retention is
    deliberately not a reason to reject (text metadata of purged recordings stays correctable)."""
    parsed = parse_aware_timestamp(start)
    if parsed is None:
        raise ClockCorrectionError(422, "invalid_start", "start must be ISO 8601 with an explicit UTC offset.")
    start_ms = to_ms(parsed)
    _check_instant("start", start_ms, received_at_ms, max_future_skew_ms)
    end_ms = None
    if end is not None:
        parsed_end = parse_aware_timestamp(end)
        if parsed_end is None:
            raise ClockCorrectionError(422, "invalid_end", "end must be ISO 8601 with an explicit UTC offset.")
        end_ms = to_ms(parsed_end)
        _check_instant("end", end_ms, received_at_ms, max_future_skew_ms)
        if end_ms <= start_ms:
            raise ClockCorrectionError(422, "end_not_after_start", "end must be after start.")
        if end_ms - start_ms > MAX_SOURCE_SPAN_MS:
            raise ClockCorrectionError(422, "span_too_long", "end - start exceeds the maximum recording span.")
    return ValidatedClock(start_ms, clean_text(start)[:64], end_ms, clean_text(end)[:64] if end is not None else None)


def _check_instant(name: str, value_ms: int, received_at_ms: int, max_future_skew_ms: int) -> None:
    if value_ms < _EARLIEST_PLAUSIBLE_RECORDING_MS:
        raise ClockCorrectionError(422, f"{name}_implausibly_old", f"{name} is implausibly old.")
    if value_ms > received_at_ms + max_future_skew_ms:
        raise ClockCorrectionError(422, f"{name}_after_receipt", f"{name} is later than the server received the audio.")


def validate_reason(reason: str) -> str:
    cleaned = clean_text(reason)
    if not cleaned:
        raise ClockCorrectionError(422, "invalid_reason", "reason must contain visible characters.")
    return cleaned[:MAX_REASON_CHARS]


@dataclass(frozen=True)
class CorrectionOutcome:
    changed: bool
    revision: int


def apply_correction(
    conn: sqlite3.Connection,
    recording_id: str,
    *,
    start: str,
    end: str | None,
    reason: str,
    expected_revision: int,
    retention_days: int,
    max_future_skew_ms: int,
    now_ms: int,
    token_id: int | None,
) -> CorrectionOutcome:
    """Must run inside a write transaction (BEGIN IMMEDIATE) so the revision check, the history
    append, the effective clock and the expiry change commit together or not at all."""
    row = conn.execute(
        """SELECT occurred_at_ms, recorded_at_trusted, source_end_at_ms, received_at_ms, audio_expires_at_ms,
                  clock_revision, clock_start_at_ms, clock_end_at_ms
           FROM recordings WHERE id = ?""",
        (recording_id,),
    ).fetchone()
    if row is None:
        raise ClockCorrectionError(404, "recording_not_found", "No recording with this id.")
    if expected_revision != row["clock_revision"]:
        raise ClockCorrectionError(
            409, "clock_revision_conflict",
            f"The recording clock is at revision {row['clock_revision']}, not {expected_revision}; re-read it.",
        )
    clock = validate_clock(start, end, row["received_at_ms"], max_future_skew_ms)
    cleaned_reason = validate_reason(reason)

    if row["clock_start_at_ms"] is not None:
        previous_start, previous_end = row["clock_start_at_ms"], row["clock_end_at_ms"]
    elif row["recorded_at_trusted"]:
        previous_start, previous_end = row["occurred_at_ms"], row["source_end_at_ms"]
    else:
        previous_start, previous_end = None, None
    if (clock.start_ms, clock.end_ms) == (previous_start, previous_end):
        return CorrectionOutcome(changed=False, revision=row["clock_revision"])

    anchor_ms = min(clock.end_ms if clock.end_ms is not None else clock.start_ms, row["received_at_ms"])
    previous_expiry = row["audio_expires_at_ms"]
    new_expiry = min(previous_expiry, anchor_ms + retention_days * DAY_MS)
    revision = row["clock_revision"] + 1
    conn.execute(
        """INSERT INTO recording_clock_revisions (recording_id, revision, start_at_ms, start_input, end_at_ms,
               end_input, reason, previous_start_at_ms, previous_end_at_ms, previous_audio_expires_at_ms,
               audio_expires_at_ms, created_at_ms, created_by_token_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (recording_id, revision, clock.start_ms, clock.start_input, clock.end_ms, clock.end_input, cleaned_reason,
         previous_start, previous_end, previous_expiry, new_expiry, now_ms, token_id),
    )
    conn.execute(
        """UPDATE recordings SET clock_revision = ?, clock_start_at_ms = ?, clock_start_input = ?, clock_end_at_ms = ?,
               audio_expires_at_ms = ?,
               audio_expiry_clock_revision = CASE WHEN ? < audio_expires_at_ms THEN ? ELSE audio_expiry_clock_revision END
           WHERE id = ? AND clock_revision = ?""",
        (revision, clock.start_ms, clock.start_input, clock.end_ms, new_expiry, new_expiry, revision,
         recording_id, row["clock_revision"]),
    )
    # Keeps the invariant audio_files.expires_at_ms == recording expiry; never extends any file.
    conn.execute(
        "UPDATE audio_files SET expires_at_ms = ? WHERE recording_id = ? AND expires_at_ms > ?",
        (new_expiry, recording_id, new_expiry),
    )
    return CorrectionOutcome(changed=True, revision=revision)


def list_clock_revisions(conn: sqlite3.Connection, recording_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT revision, start_at_ms, start_input, end_at_ms, end_input, reason, previous_start_at_ms,
                  previous_end_at_ms, previous_audio_expires_at_ms, audio_expires_at_ms, created_at_ms
           FROM recording_clock_revisions WHERE recording_id = ? ORDER BY revision""",
        (recording_id,),
    ).fetchall()


@dataclass(frozen=True)
class RevalidationOutcome:
    changed: bool


def revalidate_task_due(
    conn: sqlite3.Connection, task_id: int, *, expected_clock_revision: int, tz: ZoneInfo, now_ms: int,
    token_id: int | None,
) -> RevalidationOutcome:
    """Explicitly re-derives one task's recording-date-dependent due date under the current
    effective clock. Must run inside a write transaction.

    Only due_date, due_date_basis, due_date_reference and due_clock_revision change. Text, owner,
    review state, review_evidence_version (the transcript revision guard) and completion are kept;
    the previous values are appended to task_due_revalidations.
    """
    row = conn.execute(
        f"""SELECT t.id, t.text, t.due_text, t.due_date, t.due_date_basis, t.due_date_reference,
                   t.due_clock_revision, c.start_ms AS chunk_start_ms, c.end_ms AS chunk_end_ms, {CLOCK_COLUMNS}
            FROM task_candidates AS t
            JOIN segments AS s ON s.id = t.segment_id
            JOIN chunks AS c ON c.id = s.chunk_id
            JOIN recordings AS r ON r.id = t.recording_id
            WHERE t.id = ?""",
        (task_id,),
    ).fetchone()
    if row is None:
        raise ClockCorrectionError(404, "task_not_found", "No task candidate with this id.")
    if expected_clock_revision != row["clock_revision"]:
        raise ClockCorrectionError(
            409, "clock_revision_conflict",
            f"The recording clock is at revision {row['clock_revision']}, not {expected_clock_revision}.",
        )
    if not due_needs_revalidation(row):
        return RevalidationOutcome(changed=False)
    reference = DueReference(row["occurred_at_ms"], bool(row["recorded_at_trusted"]), tz)
    reference_date = chunk_reference_date(reference, row["chunk_start_ms"], row["chunk_end_ms"])
    due = find_due(unicodedata.normalize("NFKC", row["text"]), reference_date)
    if due.text != row["due_text"]:
        raise ClockCorrectionError(
            409, "due_expression_not_redetected",
            "The due expression is not re-detected identically; the task stays held for manual review.",
        )
    new_date = due.date.isoformat() if due.date else None
    conn.execute(
        """INSERT INTO task_due_revalidations (task_id, clock_revision, previous_due_clock_revision,
               previous_due_date, previous_due_date_basis, previous_due_date_reference, due_date, due_date_basis,
               due_date_reference, created_at_ms, created_by_token_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (task_id, row["clock_revision"], row["due_clock_revision"], row["due_date"], row["due_date_basis"],
         row["due_date_reference"], new_date, due.basis, due.reference, now_ms, token_id),
    )
    conn.execute(
        """UPDATE task_candidates SET due_date = ?, due_date_basis = ?, due_date_reference = ?, due_clock_revision = ?
           WHERE id = ?""",
        (new_date, due.basis, due.reference, row["clock_revision"], task_id),
    )
    return RevalidationOutcome(changed=True)
