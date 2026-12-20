"""Read-only queries behind the agent API. None of these functions modify data."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice

from agentch.recording_clock import (
    CLOCK_COLUMNS,
    DUE_CLOCK_CURRENT_SQL,
    EFFECTIVE_START_SQL,
    EFFECTIVE_TRUSTED_SQL,
    due_needs_revalidation,
)
from agentch.task_cancellation import (
    CANCELLATION_COLUMNS,
    FILTER_ACTIVE,
    FILTER_CANCELED,
    LATEST_CANCELLATION_JOIN,
    TASK_ACTIVE_SQL,
    TASK_CANCELED_SQL,
)
from agentch.task_extraction import ATTRIBUTION_GAP_MS, explicit_speaker_promise, external_speech_context
from agentch.textutil import escape_like

# Every date window and ordering below uses the effective (admin-corrected or ingest) clock.
_EFFECTIVE_ORDER = f"{EFFECTIVE_TRUSTED_SQL} DESC, {EFFECTIVE_START_SQL} DESC"

# The latest revision event of a segment (NULL when it was never corrected). Its action
# decides the current text: 'correct' -> the human correction, 'clear' -> the original.
_LATEST_REVISION_JOIN = """
LEFT JOIN segment_revisions AS rv ON rv.id = (
    SELECT x.id FROM segment_revisions AS x WHERE x.segment_id = s.id ORDER BY x.version DESC LIMIT 1)
"""
CURRENT_TEXT_NORM = "CASE WHEN rv.action = 'correct' THEN rv.text_norm ELSE s.text_norm END"
_REVISION_COLUMNS = """
       rv.id AS revision_id, rv.version AS revision_version, rv.action AS revision_action,
       rv.created_at_ms AS revision_created_at_ms
"""

def _segment_select(extra_columns: str = "") -> str:
    return f"""
SELECT {extra_columns}s.id AS segment_id, s.recording_id, s.start_ms, s.end_ms, s.speaker_label,
       CASE WHEN rv.action = 'correct' THEN rv.text ELSE s.text END AS text,
       s.text AS original_text, {_REVISION_COLUMNS},
       c.start_ms AS chunk_start_ms, c.end_ms AS chunk_end_ms,
       {CLOCK_COLUMNS}, sp.display_name AS speaker_display_name,
       sp.speaker_id AS speaker_id, sp.is_self AS speaker_is_self,
       (SELECT x.label FROM recording_speakers AS x WHERE x.recording_id = s.recording_id AND x.is_self = 1)
           AS self_label,
       c.chunk_index AS chunk_index, csp.ordinal AS chunk_speaker_ordinal, csp.source AS chunk_speaker_source,
       pp.person_id AS confirmed_person_id, pp.display_name AS confirmed_person_name
FROM segments AS s
JOIN recordings AS r ON r.id = s.recording_id
LEFT JOIN chunks AS c ON c.id = s.chunk_id
LEFT JOIN recording_speakers AS sp ON sp.recording_id = s.recording_id AND sp.label = s.speaker_label
-- Schema 16: chunk-local provider speaker, only when it belongs to this segment's own chunk.
LEFT JOIN segment_chunk_speakers AS csp ON csp.segment_id = s.id AND csp.chunk_id = s.chunk_id
-- Schema 17: the admin-confirmed person of exactly this slot (same recording, label and speaker_id).
LEFT JOIN recording_speaker_people AS lp
    ON lp.recording_id = sp.recording_id AND lp.label = sp.label AND lp.speaker_id = sp.speaker_id
LEFT JOIN people AS pp ON pp.person_id = lp.person_id
{_LATEST_REVISION_JOIN}
"""


_SEGMENT_SELECT = _segment_select()

_RECORDING_SELECT = f"""
SELECT r.id, r.source, r.status, r.content_sha256, r.byte_size, r.client_model, {CLOCK_COLUMNS},
       r.recorded_at_basis, r.client_recorded_at, r.received_at_ms, r.audio_expires_at_ms, r.audio_purged_at_ms,
       r.duration_ms, r.speech_ms, r.diarization_status, r.transcription_provider, r.transcription_model,
       r.transcribed_at_ms, r.client_recorded_end_at, r.recorded_end_basis, r.source_end_at_ms, r.retention_basis,
       r.audio_expiry_clock_revision,
       (SELECT COUNT(*) FROM segments AS s WHERE s.recording_id = r.id) AS segment_count,
       te.erasure_id AS transcript_erasure_id, te.erased_at_ms AS transcript_erased_at_ms,
       te.segments_erased AS transcript_segments_erased, te.tasks_erased AS transcript_tasks_erased,
       (SELECT COUNT(*) FROM segment_erasures AS se WHERE se.recording_id = r.id AND se.origin = 'admin_api')
           AS segments_erased_individually
FROM recordings AS r
LEFT JOIN transcript_erasures AS te ON te.recording_id = r.id
"""

def _task_select(extra_columns: str = "") -> str:
    return f"""
SELECT {extra_columns}{_REVISION_COLUMNS}, t.id, t.recording_id, t.segment_id, t.text, t.kind, t.commitment,
       t.owner_label, t.due_text, t.due_date,
       t.due_date_basis, t.review_state, t.review_note, t.reviewed_at_ms, t.created_at_ms,
       t.completed_at_ms, t.completion_note, t.due_date_reference, t.review_evidence_version, t.due_clock_revision,
       s.start_ms, s.end_ms, c.start_ms AS chunk_start_ms, c.end_ms AS chunk_end_ms,
       {CLOCK_COLUMNS}, sp.display_name AS owner_display_name,
       sp.speaker_id AS owner_speaker_id, sp.is_self AS owner_is_self,
       s.speaker_label AS source_speaker_label, ssp.display_name AS source_speaker_display_name,
       ssp.speaker_id AS source_speaker_id, ssp.is_self AS source_speaker_is_self,
       (SELECT x.label FROM recording_speakers AS x WHERE x.recording_id = t.recording_id AND x.is_self = 1)
           AS self_label,
       COALESCE(fg.generation, 0) AS follow_up_generation,
       {CANCELLATION_COLUMNS}
FROM task_candidates AS t
LEFT JOIN follow_up_task_generations AS fg ON fg.task_id = t.id
JOIN segments AS s ON s.id = t.segment_id
LEFT JOIN chunks AS c ON c.id = s.chunk_id
JOIN recordings AS r ON r.id = t.recording_id
LEFT JOIN recording_speakers AS sp ON sp.recording_id = t.recording_id AND sp.label = t.owner_label
LEFT JOIN recording_speakers AS ssp ON ssp.recording_id = s.recording_id AND ssp.label = s.speaker_label
{_LATEST_REVISION_JOIN}
{LATEST_CANCELLATION_JOIN}
"""

_TASK_SELECT = _task_select()

SPEAKER_UNKNOWN = "unknown"
COMPLETION_OPEN = "open"
COMPLETION_COMPLETED = "completed"
TEXT_SOURCE_CURRENT = "current"
TEXT_SOURCE_ORIGINAL = "original"
ORDER_TIME = "time"
ORDER_RELEVANCE = "relevance"


@dataclass(frozen=True)
class SearchFilters:
    terms: list[str]  # normalized; every term must appear (AND)
    # Recorded-time window on the absolute start of the segment's chunk. When either bound is
    # set, recordings with unknown recording time are excluded: their stored occurred_at_ms
    # is the server receive time, which is not evidence of when anything was said.
    start_ms: int | None = None  # inclusive
    end_ms: int | None = None  # exclusive
    speaker_label: str | None = None  # 'A'..'Z' or 'unknown'
    speaker_name_norm: str | None = None
    # Schema 17: only segments of slots an admin explicitly linked to this confirmed person.
    person_id: str | None = None
    limit: int = 20
    offset: int = 0
    # 'current': the human correction where one is in force, else the machine transcript.
    # 'original': the immutable machine transcript only, including text a correction superseded.
    text_source: str = TEXT_SOURCE_CURRENT
    # 'time' (default): newest trusted recording first. 'relevance': literal ranking, see _relevance_order.
    order: str = ORDER_TIME


def _relevance_order(terms: list[str]) -> tuple[str, list[object]]:
    """Literal, deterministic rank keys over the already-matched normalized text `m.match_norm`.

    1. rank_phrase: 1 when a multi-term query occurs as one contiguous phrase (terms joined
       with nothing or one space), else 0. Always 0 for a single term.
    2. rank_window_chars: characters spanned by the first occurrence of every term
       (smaller = more coherent). Equal to the term length for a single term.
    3. rank_match_permille: share of the segment's characters covered by term occurrences,
       capped at 1000 (a short focused line beats a long one with a passing mention).
    Ties fall back to the default chronological order and the segment id, so pages are stable.
    Terms are bound as parameters; the expression grows linearly with the (capped) term count.
    """
    params: list[object] = []
    if len(terms) > 1:
        phrase = "(instr(m.match_norm, ?) > 0 OR instr(m.match_norm, ?) > 0)"
        params += ["".join(terms), " ".join(terms)]
        ends = ", ".join("instr(m.match_norm, ?) + length(?)" for _ in terms)
        starts = ", ".join("instr(m.match_norm, ?)" for _ in terms)
        window = f"(max({ends}) - min({starts}))"
        for term in terms:
            params += [term, term]
        params += terms
    else:
        phrase = "0"
        window = "length(?)"
        params.append(terms[0])
    covered = " + ".join("(length(m.match_norm) - length(replace(m.match_norm, ?, '')))" for _ in terms)
    params += terms
    share = f"min(1000, (({covered}) * 1000) / max(length(m.match_norm), 1))"
    columns = f"{phrase} AS rank_phrase, {window} AS rank_window_chars, {share} AS rank_match_permille"
    return columns, params


def search_segments(conn: sqlite3.Connection, filters: SearchFilters) -> list[sqlite3.Row]:
    """Substring search on NFKC/casefolded text (current text by default, see SearchFilters.text_source).

    LIKE with escaped wildcards works for one- and two-character Japanese terms,
    which token-based full-text indexes miss. It scans segments linearly; see
    docs/architecture.md for the planned FTS5 trigram index.
    """
    clauses: list[str] = []
    params: list[object] = []
    norm_column = "s.text_norm" if filters.text_source == TEXT_SOURCE_ORIGINAL else CURRENT_TEXT_NORM
    for term in filters.terms:
        clauses.append(f"({norm_column}) LIKE ? ESCAPE '\\'")
        params.append(f"%{escape_like(term)}%")
    if filters.start_ms is not None or filters.end_ms is not None:
        clauses.append(f"{EFFECTIVE_TRUSTED_SQL} = 1")
    if filters.start_ms is not None:
        clauses.append(f"{EFFECTIVE_START_SQL} + c.start_ms >= ?")
        params.append(filters.start_ms)
    if filters.end_ms is not None:
        clauses.append(f"{EFFECTIVE_START_SQL} + c.start_ms < ?")
        params.append(filters.end_ms)
    if filters.speaker_label == SPEAKER_UNKNOWN:
        clauses.append("s.speaker_label IS NULL")
    elif filters.speaker_label is not None:
        clauses.append("s.speaker_label = ?")
        params.append(filters.speaker_label)
    if filters.speaker_name_norm is not None:
        clauses.append("sp.display_name_norm = ?")
        params.append(filters.speaker_name_norm)
    if filters.person_id is not None:
        clauses.append("pp.person_id = ?")
        params.append(filters.person_id)
    where = " AND ".join(clauses) if clauses else "1 = 1"
    if filters.order == ORDER_RELEVANCE and filters.terms:
        # Same candidate set as the default; only the order of the matched rows changes.
        rank_columns, rank_params = _relevance_order(filters.terms)
        sql = f"""SELECT m.*, {rank_columns}
                  FROM ({_segment_select(f"({norm_column}) AS match_norm, ")} WHERE {where}) AS m
                  ORDER BY rank_phrase DESC, rank_window_chars ASC, rank_match_permille DESC,
                           m.recorded_at_trusted DESC, m.occurred_at_ms DESC, m.start_ms ASC, m.segment_id ASC
                  LIMIT ? OFFSET ?"""
        return conn.execute(sql, [*rank_params, *params, filters.limit, filters.offset]).fetchall()
    sql = f"""{_SEGMENT_SELECT} WHERE {where}
              ORDER BY {_EFFECTIVE_ORDER}, s.start_ms ASC, s.id ASC LIMIT ? OFFSET ?"""
    return conn.execute(sql, [*params, filters.limit, filters.offset]).fetchall()


def day_sources(
    conn: sqlite3.Connection, start_ms: int, end_ms: int, recording_id: str | None
) -> sqlite3.Cursor:
    """Completed recordings overlapping a day, including those started the previous day.

    The measured duration covers the original timeline. With no measurement, check the
    actual chunks below instead of dropping a potentially relevant old recording.
    """
    # An OR with a nullable parameter would force a full archive scan even for one id.
    scope = "" if recording_id is None else "AND r.id = ?"
    params = (end_ms, start_ms) if recording_id is None else (end_ms, start_ms, recording_id)
    return conn.execute(
        f"""SELECT r.id, v.version_id FROM recordings AS r
            LEFT JOIN transcript_feed_source_versions AS v ON v.recording_id = r.id
            WHERE r.status = 'transcribed' AND {EFFECTIVE_TRUSTED_SQL} = 1
              AND {EFFECTIVE_START_SQL} < ?
              AND (r.duration_ms IS NULL OR {EFFECTIVE_START_SQL} + r.duration_ms > ?)
              {scope}
            ORDER BY {EFFECTIVE_START_SQL}, r.id""",
        params,
    )


def overlapping_segments(conn: sqlite3.Connection, recording_id: str, start_ms: int, end_ms: int) -> sqlite3.Cursor:
    """Stream a single recording in source order. The caller separates midnight-straddling chunks."""
    return conn.execute(
        f"""{_SEGMENT_SELECT} WHERE s.recording_id = ? AND c.recording_id = s.recording_id
            AND {EFFECTIVE_TRUSTED_SQL} = 1
            AND {EFFECTIVE_START_SQL} + c.end_ms > ? AND {EFFECTIVE_START_SQL} + c.start_ms < ?
            ORDER BY s.start_ms, s.id""",
        (recording_id, start_ms, end_ms),
    )


def possible_shopping_plans(
    conn: sqlite3.Connection, recording_id: str, start_ms: int, end_ms: int,
) -> sqlite3.Cursor:
    """Read only current purchase mentions wholly inside the day, before any outcome is selected."""
    return conn.execute(
        f"""SELECT CASE WHEN rv.action = 'correct' THEN rv.text ELSE s.text END AS text,
                   {EFFECTIVE_START_SQL} + c.end_ms AS window_end
            FROM segments AS s
            JOIN recordings AS r ON r.id = s.recording_id
            JOIN chunks AS c ON c.id = s.chunk_id AND c.recording_id = s.recording_id
            {_LATEST_REVISION_JOIN}
            WHERE s.recording_id = ? AND {EFFECTIVE_TRUSTED_SQL} = 1
              AND {EFFECTIVE_START_SQL} + c.start_ms >= ? AND {EFFECTIVE_START_SQL} + c.end_ms <= ?
              AND (instr(({CURRENT_TEXT_NORM}), '買') OR instr(({CURRENT_TEXT_NORM}), '購入'))""",
        (recording_id, start_ms, end_ms),
    )


def selected_segments(conn: sqlite3.Connection, segment_ids: list[int]) -> dict[int, sqlite3.Row]:
    """Reload a bounded set of excerpt ids from the same snapshot used for selection."""
    if not segment_ids:
        return {}
    placeholders = ",".join("?" for _ in segment_ids)
    rows = conn.execute(f"{_SEGMENT_SELECT} WHERE s.id IN ({placeholders})", segment_ids)
    return {row["segment_id"]: row for row in rows}


def receipt_counts(
    conn: sqlite3.Connection, *, source: str, since_ms: int, through_ms: int,
) -> list[sqlite3.Row]:
    """Unique recordings received in (since, through] plus older unresolved work at the same snapshot."""
    return conn.execute(
        """SELECT received_at_ms > ? AS recent, status, count(*) AS total
           FROM recordings
           WHERE source = ? AND received_at_ms <= ? AND (received_at_ms > ? OR status != 'transcribed')
           GROUP BY recent, status""",
        (since_ms, source, through_ms, since_ms),
    ).fetchall()


def list_recordings(
    conn: sqlite3.Connection, *, start_ms: int | None, end_ms: int | None, limit: int, offset: int
) -> list[sqlite3.Row]:
    """A date window filters on the trusted recording start and excludes unknown-time recordings."""
    clauses: list[str] = []
    params: list[object] = []
    if start_ms is not None or end_ms is not None:
        clauses.append(f"{EFFECTIVE_TRUSTED_SQL} = 1")
    if start_ms is not None:
        clauses.append(f"{EFFECTIVE_START_SQL} >= ?")
        params.append(start_ms)
    if end_ms is not None:
        clauses.append(f"{EFFECTIVE_START_SQL} < ?")
        params.append(end_ms)
    where = " AND ".join(clauses) if clauses else "1 = 1"
    return conn.execute(
        f"{_RECORDING_SELECT} WHERE {where} ORDER BY {_EFFECTIVE_ORDER}, r.id LIMIT ? OFFSET ?",
        [*params, limit, offset],
    ).fetchall()


def get_recording(conn: sqlite3.Connection, recording_id: str) -> sqlite3.Row | None:
    return conn.execute(f"{_RECORDING_SELECT} WHERE r.id = ?", (recording_id,)).fetchone()


def list_speakers(conn: sqlite3.Connection, recording_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT label, display_name, speaker_id, is_self FROM recording_speakers WHERE recording_id = ? ORDER BY label",
        (recording_id,),
    ).fetchall()


def get_speaker(conn: sqlite3.Connection, recording_id: str, label: str) -> sqlite3.Row | None:
    return conn.execute(
        """SELECT label, display_name, speaker_id, is_self,
                  (SELECT x.label FROM recording_speakers AS x WHERE x.recording_id = sp.recording_id AND x.is_self = 1)
                      AS self_label
           FROM recording_speakers AS sp WHERE recording_id = ? AND label = ?""",
        (recording_id, label),
    ).fetchone()


def list_segments(conn: sqlite3.Connection, recording_id: str, *, limit: int, offset: int) -> list[sqlite3.Row]:
    return conn.execute(
        f"{_SEGMENT_SELECT} WHERE s.recording_id = ? ORDER BY s.start_ms, s.id LIMIT ? OFFSET ?",
        (recording_id, limit, offset),
    ).fetchall()


def conversation_turns(conn: sqlite3.Connection, recording_id: str) -> sqlite3.Cursor:
    """Stream the current words and recording-local slot for a selection in the caller's snapshot."""
    return conn.execute(
        f"""SELECT s.id AS segment_id, s.speaker_label,
                   CASE WHEN rv.action = 'correct' THEN rv.text ELSE s.text END AS text
            FROM segments AS s {_LATEST_REVISION_JOIN}
            WHERE s.recording_id = ? ORDER BY s.start_ms, s.id""",
        (recording_id,),
    )


def list_feed_segments(
    conn: sqlite3.Connection,
    recording_id: str,
    *,
    key: tuple[int, int] | None,
    include_key: bool,
    limit: int,
) -> list[sqlite3.Row]:
    """One recording's live segments in (start_ms, id) order from the (start_ms, segment_id) ``key``.

    For the transcript feed (agentch.transcript_feed). The rows are the same canonical segment rows as the read
    API (_SEGMENT_SELECT: current text, revision, effective clock, chunk, slot, chunk-local speaker and confirmed
    person), so the feed projects them with the same views. ``include_key`` also returns the segment at ``key``
    itself (a text continuation resumes inside it); otherwise only later segments are returned. Erased segments
    are absent from segments, so they are never returned.
    """
    params: list[object] = [recording_id]
    key_clause = ""
    if key is not None:
        operator = ">=" if include_key else ">"
        key_clause = f"AND (s.start_ms > ? OR (s.start_ms = ? AND s.id {operator} ?))"
        params += [key[0], key[0], key[1]]
    return conn.execute(
        f"{_SEGMENT_SELECT} WHERE s.recording_id = ? {key_clause} ORDER BY s.start_ms ASC, s.id ASC LIMIT ?",
        [*params, limit],
    ).fetchall()


def list_feed_speakers(conn: sqlite3.Connection, recording_id: str) -> list[sqlite3.Row]:
    """A recording's speaker slots with the admin-confirmed person of exactly that slot (or NULL), by label.

    Like _SEGMENT_SELECT, a link counts only when it binds the slot's current speaker_id. Person attributes,
    revisions and link provenance are not selected.
    """
    return conn.execute(
        """SELECT sp.label, sp.display_name, sp.speaker_id, sp.is_self,
                  pp.person_id AS confirmed_person_id, pp.display_name AS confirmed_person_name
           FROM recording_speakers AS sp
           LEFT JOIN recording_speaker_people AS lp
               ON lp.recording_id = sp.recording_id AND lp.label = sp.label AND lp.speaker_id = sp.speaker_id
           LEFT JOIN people AS pp ON pp.person_id = lp.person_id
           WHERE sp.recording_id = ? ORDER BY sp.label""",
        (recording_id,),
    ).fetchall()


def get_segment(conn: sqlite3.Connection, recording_id: str, segment_id: int) -> sqlite3.Row | None:
    return conn.execute(
        f"{_SEGMENT_SELECT} WHERE s.recording_id = ? AND s.id = ?", (recording_id, segment_id)
    ).fetchone()


def segment_neighbors(
    conn: sqlite3.Connection, center: sqlite3.Row, *, before: int, after: int
) -> tuple[list[sqlite3.Row], bool, list[sqlite3.Row], bool]:
    """Up to `before`/`after` segments of the same recording around `center`, in (start_ms, id) order.

    Returns (earlier, more_earlier_exist, later, more_later_exist); one extra row per side is
    fetched only to tell whether the window was cut off.
    """
    key = (center["start_ms"], center["start_ms"], center["segment_id"])
    earlier = conn.execute(
        f"""{_SEGMENT_SELECT} WHERE s.recording_id = ? AND (s.start_ms < ? OR (s.start_ms = ? AND s.id < ?))
            ORDER BY s.start_ms DESC, s.id DESC LIMIT ?""",
        (center["recording_id"], *key, before + 1),
    ).fetchall()
    later = conn.execute(
        f"""{_SEGMENT_SELECT} WHERE s.recording_id = ? AND (s.start_ms > ? OR (s.start_ms = ? AND s.id > ?))
            ORDER BY s.start_ms ASC, s.id ASC LIMIT ?""",
        (center["recording_id"], *key, after + 1),
    ).fetchall()
    return list(reversed(earlier[:before])), len(earlier) > before, later[:after], len(later) > after


def list_segment_revisions(conn: sqlite3.Connection, segment_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT id, version, action, text, note, created_at_ms FROM segment_revisions
           WHERE segment_id = ? ORDER BY version""",
        (segment_id,),
    ).fetchall()


def get_segment_revision(
    conn: sqlite3.Connection, recording_id: str, segment_id: int, version: int
) -> sqlite3.Row | None:
    """One immutable numbered revision event of a segment of this recording, plus the latest version.

    Deliberately excludes the admin note, token and row id.
    """
    return conn.execute(
        """SELECT rv.recording_id, rv.segment_id, rv.version, rv.action, rv.text, rv.created_at_ms,
                  s.start_ms, s.end_ms,
                  (SELECT MAX(x.version) FROM segment_revisions AS x WHERE x.segment_id = rv.segment_id)
                      AS latest_version
           FROM segment_revisions AS rv
           JOIN segments AS s ON s.id = rv.segment_id AND s.recording_id = rv.recording_id
           WHERE rv.recording_id = ? AND rv.segment_id = ? AND rv.version = ?""",
        (recording_id, segment_id, version),
    ).fetchone()


def latest_revision_version(conn: sqlite3.Connection, segment_id: int) -> int:
    """0 when the segment was never revised."""
    row = conn.execute(
        "SELECT COALESCE(MAX(version), 0) AS v FROM segment_revisions WHERE segment_id = ?", (segment_id,)
    ).fetchone()
    return row["v"]


def task_progress(conn: sqlite3.Connection, *, after_id: int, limit: int) -> list[sqlite3.Row]:
    """Changed tasks, including completed and canceled ones absent from an open list.

    The counters are independent. A canceled pending task may never have a follow-up
    generation. Do not pull the original utterance or any admin note into this scan.
    """
    return conn.execute(
        f"""SELECT t.id, t.recording_id, t.segment_id, t.review_state, t.completed_at_ms,
                   t.review_evidence_version, t.commitment, t.owner_label, t.due_date,
                   t.due_date_basis, t.due_date_reference, t.due_clock_revision,
                   COALESCE(fg.generation, 0) AS follow_up_generation, {CANCELLATION_COLUMNS}
            FROM task_candidates AS t
            LEFT JOIN follow_up_task_generations AS fg ON fg.task_id = t.id
            {LATEST_CANCELLATION_JOIN}
            WHERE t.id > ? AND (fg.task_id IS NOT NULL OR ce.id IS NOT NULL)
            ORDER BY t.id LIMIT ?""",
        (after_id, limit),
    ).fetchall()


def list_tasks(
    conn: sqlite3.Connection,
    *,
    review_state: str | None,
    commitment: str | None,
    recording_id: str | None,
    completion: str | None,  # 'open', 'completed' or None for both
    limit: int,
    offset: int,
    cancellation: str = FILTER_ACTIVE,  # 'active' (default), 'canceled' or 'all'
) -> list[sqlite3.Row]:
    clauses: list[str] = []
    params: list[object] = []
    for column, value in (("t.review_state", review_state), ("t.commitment", commitment), ("t.recording_id", recording_id)):
        if value is not None:
            clauses.append(f"{column} = ?")
            params.append(value)
    if completion == COMPLETION_OPEN:
        clauses.append("t.completed_at_ms IS NULL")
    elif completion == COMPLETION_COMPLETED:
        clauses.append("t.completed_at_ms IS NOT NULL")
    # Applied in SQL before LIMIT/OFFSET: a canceled task never takes a slot of a default page.
    if cancellation == FILTER_ACTIVE:
        clauses.append(TASK_ACTIVE_SQL)
    elif cancellation == FILTER_CANCELED:
        clauses.append(TASK_CANCELED_SQL)
    where = " AND ".join(clauses) if clauses else "1 = 1"
    return conn.execute(
        f"{_TASK_SELECT} WHERE {where} ORDER BY {_EFFECTIVE_ORDER}, s.start_ms, t.id LIMIT ? OFFSET ?",
        [*params, limit, offset],
    ).fetchall()


# Due-date bases that come from an explicit calendar date or a relative phrase anchored on the
# local date of a trusted chunk. 'month_day_year_inferred' is excluded because its year is a guess.
TRUSTED_DUE_BASES = ("explicit_date", "relative_to_recording_time")

# Tasks were extracted from the machine transcript. A task's source evidence is usable for a
# follow-up only when its segment was never revised, or when the latest revision is a clear
# (machine text back in force) that a human explicitly reviewed this task against. Any
# unreviewed revision (correction or clear) holds it; an active correction holds it even after
# review, since the task words still come from the superseded original. Mirrors views.follow_up_hold.
FOLLOW_UP_EVIDENCE_OK = (
    "(rv.version IS NULL OR (rv.action = 'clear' AND t.review_evidence_version = rv.version))"
)


def list_follow_ups(
    conn: sqlite3.Connection,
    *,
    earliest_due: str,
    latest_due: str,
    after: tuple[str, int] | None,
    limit: int,
    task_id: int | None = None,
) -> list[sqlite3.Row]:
    """Explicit, non-dismissed, open commitments with a trusted due date in [earliest_due, latest_due].

    task_id narrows the exact same gates to one task (the follow-up ledger's recheck); polling never
    passes it.

    Dates are ISO YYYY-MM-DD strings, so text comparison is calendar order. Ordered by
    (due_date, id) with keyset pagination so the order stays stable while rows are added.
    Completed tasks are excluded; reopening one makes it eligible again. Canceled tasks are excluded
    before the keyset LIMIT; an explicit restore makes one eligible again only if every other
    condition below still holds.
    """
    clauses = [
        "t.commitment = 'explicit'",
        "t.review_state IN ('pending', 'accepted')",
        "t.completed_at_ms IS NULL",
        TASK_ACTIVE_SQL,
        # Fail closed on source revisions (see FOLLOW_UP_EVIDENCE_OK).
        FOLLOW_UP_EVIDENCE_OK,
        "t.due_date IS NOT NULL",
        f"t.due_date_basis IN ({', '.join('?' for _ in TRUSTED_DUE_BASES)})",
        # A relative date counts only when it was anchored on one chunk's local date.
        # Pre-schema-4 rows (reference NULL) were anchored on the recording start date and
        # wait for `agentch recheck-due-dates`.
        "(t.due_date_basis <> 'relative_to_recording_time' OR t.due_date_reference = 'chunk_local_date')",
        # A recording-date-dependent date derived under an older clock revision waits for an
        # explicit admin revalidation (POST /v1/admin/tasks/{id}/due-revalidation).
        DUE_CLOCK_CURRENT_SQL,
        "t.due_date >= ?",
        "t.due_date <= ?",
    ]
    params: list[object] = [*TRUSTED_DUE_BASES, earliest_due, latest_due]
    if after is not None:
        clauses.append("(t.due_date > ? OR (t.due_date = ? AND t.id > ?))")
        params.extend([after[0], after[0], after[1]])
    if task_id is not None:
        clauses.append("t.id = ?")
        params.append(task_id)
    return conn.execute(
        f"{_TASK_SELECT} WHERE {' AND '.join(clauses)} ORDER BY t.due_date, t.id LIMIT ?",
        [*params, limit],
    ).fetchall()


def _neighbor_text(*, earlier: bool) -> str:
    """One adjacent segment in the same recording, resolved at this statement's revision snapshot."""
    comparison, order = ("<", "DESC") if earlier else (">", "ASC")
    gap = "c.start_ms - nc.end_ms" if earlier else "nc.start_ms - c.end_ms"
    # Apply the gap to the closest row only. Filtering first could skip an intervening segment.
    return f"""(SELECT CASE WHEN {gap} <= {ATTRIBUTION_GAP_MS}
                         THEN CASE WHEN nr.action = 'correct' THEN nr.text ELSE n.text END END
                FROM segments AS n JOIN chunks AS nc ON nc.id = n.chunk_id AND nc.recording_id = n.recording_id
                LEFT JOIN segment_revisions AS nr ON nr.id = (
                    SELECT id FROM segment_revisions WHERE segment_id = n.id ORDER BY version DESC LIMIT 1)
                WHERE n.recording_id = s.recording_id AND (n.start_ms, n.id) {comparison} (s.start_ms, s.id)
                ORDER BY n.start_ms {order}, n.id {order} LIMIT 1)"""


_ATTRIBUTION_COLUMNS = (
    f"s.text AS source_text, {_neighbor_text(earlier=True)} AS previous_text,"
    f" {_neighbor_text(earlier=False)} AS following_text"
)


def segment_attribution(conn: sqlite3.Connection, recording_id: str, segment_id: int) -> sqlite3.Row | None:
    """The same bounded context used to withhold personal promises on read and on speaker reassignment."""
    return conn.execute(
        f"""SELECT {_ATTRIBUTION_COLUMNS} FROM segments AS s JOIN chunks AS c ON c.id = s.chunk_id
            WHERE s.recording_id = ? AND s.id = ? AND c.recording_id = s.recording_id""",
        (recording_id, segment_id),
    ).fetchone()


def personal_tasks(
    conn: sqlite3.Connection, *, after_id: int, task_id: int | None, limit: int,
) -> list[sqlite3.Row]:
    """Ordinary polling stops once a complete page and its lookahead have been read."""
    return list(islice(personal_task_rows(conn, after_id=after_id, task_id=task_id), limit))


def personal_task_rows(
    conn: sqlite3.Connection, *, after_id: int = 0, task_id: int | None = None,
) -> Iterator[sqlite3.Row]:
    """Explicit, active promises in the owner's own words, including unreviewed suggestions.

    Recheck historical classification before counting a row toward the page. A previously
    accepted third-party or video quote must not become the user's task after a speaker edit.
    """
    statement = _task_select(
        f"{_ATTRIBUTION_COLUMNS}, "
        "(SELECT v.version_id FROM transcript_feed_source_versions AS v WHERE v.recording_id = t.recording_id) "
        "AS source_version, "
    )
    # Each reminder is checked individually. Let SQLite seek to that row, retaining
    # the same evidence and owner predicates as for a full page.
    scope = "" if task_id is None else "AND t.id = ?"
    params = (after_id,) if task_id is None else (after_id, task_id)
    rows = conn.execute(
        f"""{statement}
            WHERE t.id > ? {scope}
              AND t.commitment = 'explicit' AND t.kind = 'commitment'
              AND t.review_state IN ('pending', 'accepted') AND t.completed_at_ms IS NULL
              AND {TASK_ACTIVE_SQL} AND {FOLLOW_UP_EVIDENCE_OK}
              AND r.status = 'transcribed' AND r.id = s.recording_id AND c.recording_id = r.id
              AND t.owner_label = s.speaker_label AND sp.is_self = 1
              AND instr(s.text, t.text) > 0
            ORDER BY t.id""",
        params,
    )
    for row in rows:
        if (external_speech_context(row["source_text"], row["previous_text"], row["following_text"])
                or not explicit_speaker_promise(row["text"])):
            continue
        yield row


def list_confirmed_open_tasks(conn: sqlite3.Connection, *, limit: int, offset: int) -> list[sqlite3.Row]:
    """Tasks an admin accepted that are still open, uncanceled and whose source evidence is usable.

    Every gate is applied in SQL before LIMIT/OFFSET, so a page is never padded or shortened by
    rows a consumer would have to drop. Deliberately not gated on commitment or due date: a reviewed
    task with no (or an untrusted) due date is still a confirmed todo. The inner JOINs of
    _TASK_SELECT require the source segment and recording to exist. Matching their recording IDs
    (including the chunk) fails closed on inconsistent archive links; erasure removes the tasks. Ordered like GET /v1/tasks (newest trusted recording first, then id).
    """
    clauses = [
        "t.review_state = 'accepted'",
        "t.completed_at_ms IS NULL",
        TASK_ACTIVE_SQL,
        "s.recording_id = t.recording_id AND c.recording_id = t.recording_id",
        # Same predicate as follow-ups: an unreviewed revision or an active correction holds the task.
        FOLLOW_UP_EVIDENCE_OK,
    ]
    return conn.execute(
        f"{_TASK_SELECT} WHERE {' AND '.join(clauses)} ORDER BY {_EFFECTIVE_ORDER}, s.start_ms, t.id LIMIT ? OFFSET ?",
        [limit, offset],
    ).fetchall()


DUE_WITHHELD_YEAR_INFERRED = "year_inferred"
DUE_WITHHELD_UNANCHORED = "unanchored_relative_date"
DUE_WITHHELD_NEEDS_REVALIDATION = "needs_revalidation"
DUE_WITHHELD_UNTRUSTED_BASIS = "untrusted_basis"


def due_date_withheld_reason(row: sqlite3.Row) -> str | None:
    """Why a computed due date fails the trust gates of list_follow_ups (Python mirror), else None.

    Call only for a row with a due_date. The checks follow the SQL clauses in list_follow_ups:
    trusted basis, chunk-local anchoring of relative dates (pre-schema-4 rows are not), and a
    recording-date-dependent date derived under the current clock revision.
    """
    basis = row["due_date_basis"]
    if basis == "month_day_year_inferred":
        return DUE_WITHHELD_YEAR_INFERRED
    if basis not in TRUSTED_DUE_BASES:
        return DUE_WITHHELD_UNTRUSTED_BASIS
    if basis == "relative_to_recording_time" and row["due_date_reference"] != "chunk_local_date":
        return DUE_WITHHELD_UNANCHORED
    if due_needs_revalidation(row):
        return DUE_WITHHELD_NEEDS_REVALIDATION
    return None


def follow_up_change_key(row: sqlite3.Row) -> str:
    """The polling dedupe key of a follow-up (also checked when an admin stages it in the ledger).

    Changes only when the due date or review state changes."""
    return f"task-{row['id']}:{row['due_date']}:{row['review_state']}"


def get_task(conn: sqlite3.Connection, task_id: int) -> sqlite3.Row | None:
    return conn.execute(f"{_TASK_SELECT} WHERE t.id = ?", (task_id,)).fetchone()
