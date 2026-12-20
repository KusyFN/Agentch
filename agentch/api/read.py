"""Read-only agent API (scope: read). No endpoint here changes data or exposes audio."""

from __future__ import annotations

import heapq
import re
import sqlite3
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal

from fastapi import APIRouter, Depends, Path, Query, Response

from agentch import daily_recall, people, queries
from agentch.api.deps import (
    RECORDING_ID_PATTERN,
    api_error,
    get_clock,
    get_connection,
    get_settings,
    require_read,
)
from agentch.api.views import (
    citation_view,
    follow_up_view,
    open_task_view,
    recording_view,
    revision_view,
    segment_view,
    task_view,
    trusted_start_ms,
)
from agentch.config import Settings
from agentch.day_brief import ConversationBrief, DayBrief
from agentch.db import read_snapshot
from agentch.follow_up_evidence import evidence_key
from agentch.task_extraction import still_matches_deadline
from agentch.task_progress import progress_view
from agentch.textutil import (
    MAX_SEARCH_TERMS, UNTRUSTED_CONTENT_NOTICE, clean_text, normalize_for_search, search_terms,
)
from agentch.timeutil import Clock, iso_from_ms, local_day_bounds_ms, to_ms

router = APIRouter(dependencies=[Depends(require_read)])
SPEAKER_FILTER_PATTERN = r"^([A-Z]|unknown)$"


def date_window(settings: Settings, from_date: date | None, to_date: date | None) -> tuple[int | None, int | None]:
    """Inclusive calendar dates in AGENTCH_TIMEZONE -> [start_ms, end_ms)."""
    if from_date and to_date and from_date > to_date:
        raise api_error(422, "invalid_date_range", "from_date must not be after to_date")
    start_ms = local_day_bounds_ms(from_date, settings.tz)[0] if from_date else None
    end_ms = local_day_bounds_ms(to_date, settings.tz)[1] if to_date else None
    return start_ms, end_ms


def _page(items: list[Any], limit: int, offset: int) -> tuple[list[Any], int | None]:
    """Callers fetch limit + 1 rows; the extra row only signals that another page exists."""
    has_more = len(items) > limit
    return items[:limit], (offset + limit if has_more else None)


def _source_versions(
    conn: sqlite3.Connection, enabled: bool, recording_ids: Iterable[str],
) -> dict[str, dict[str, str | None]]:
    """Return versions for exactly this page, in the same read snapshot as its quotations."""
    if not enabled:
        return {}
    versions: dict[str, str | None] = dict.fromkeys(recording_ids)
    if versions:
        placeholders = ",".join("?" for _ in versions)
        rows = conn.execute(
            f"SELECT recording_id, version_id FROM transcript_feed_source_versions "
            f"WHERE recording_id IN ({placeholders})", tuple(versions),
        )
        versions.update((row["recording_id"], row["version_id"]) for row in rows)
    return {"source_versions": versions}


def _recall_excerpt(
    row: sqlite3.Row, hit: daily_recall.Match, versions: dict[str, str | None],
) -> dict[str, Any]:
    item = segment_view(row, [hit.anchor] if hit.anchor else [])
    if item["snippet_truncated"]:
        extra = daily_recall.related_snippet(row["text"], item["snippet"])
        if extra:
            item["related_snippet"] = extra
    item["match"] = hit.kind
    item["source_version"] = versions[row["recording_id"]]
    item["recorded_at"] = iso_from_ms(row["occurred_at_ms"])
    item["confirmed_person"] = people.read_view(row["confirmed_person_id"], row["confirmed_person_name"])
    return item


@router.get("/v1/recall")
def recall_day(
    response: Response,
    day: str = Query(default="今日", max_length=10),
    view: Literal["timeline", "brief", "highlights", "conversation"] = Query(default="timeline"),
    q: str | None = Query(default=None, min_length=1, max_length=200),
    recording_id: str | None = Query(default=None, pattern=RECORDING_ID_PATTERN),
    limit: int = Query(default=40, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    known_version: str | None = Query(default=None, pattern="^[0-9a-f]{64}$"),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    """Cited daily excerpts or a targeted search of current text, always in Japan time."""
    response.headers["Cache-Control"] = "private, no-store"
    try:
        calendar_day = daily_recall.resolve_day(day, clock())
    except ValueError:
        raise api_error(422, "invalid_day", "Use 今日, 昨日 or a valid YYYY-MM-DD date.") from None
    start, end = local_day_bounds_ms(calendar_day, daily_recall.JST)
    terms = daily_recall.recall_terms(q) if q is not None else []
    if q is not None and not terms:
        raise api_error(422, "empty_query", "q must contain visible text.")
    if len(terms) > MAX_SEARCH_TERMS:
        raise api_error(422, "too_many_terms", f"Specify at most {MAX_SEARCH_TERMS} terms.")
    if known_version and (offset or terms or view == "conversation"):
        raise api_error(422, "invalid_version_scope", "Only the first overview page supports validation.")
    if view == "brief" and (offset or terms):
        raise api_error(422, "invalid_brief_scope", "Use the timeline for paging or topic searches.")
    if view == "highlights" and (offset or not terms):
        raise api_error(422, "invalid_highlight_scope", "Highlights require a topic without an offset.")
    if view == "conversation" and (offset or terms or not recording_id):
        raise api_error(422, "invalid_conversation_scope", "Specify one recording without a topic or offset.")
    body: dict[str, Any] = {
        "content_notice": UNTRUSTED_CONTENT_NOTICE,
        "day": calendar_day.isoformat(), "timezone": daily_recall.JST.key,
        "start": iso_from_ms(start), "end_exclusive": iso_from_ms(end), "terms": terms,
    }
    scan = daily_recall.DayScan(start, end)
    brief = DayBrief(start, limit) if view == "brief" else None
    highlights = daily_recall.TopicHighlights(limit, terms) if view == "highlights" else None
    conversation = ConversationBrief(limit) if view == "conversation" else None
    if view != "timeline":
        body["view"] = view
    results = []
    matched = 0
    with read_snapshot(conn):
        sources = queries.day_sources(conn, start, end, recording_id).fetchall()
        version = None
        if not terms and offset == 0 and conversation is None:
            version = daily_recall.overview_version(calendar_day, recording_id, limit, sources, brief=brief is not None)
            if version is not None and version == known_version:
                return {**body, "version": version, "unchanged": True}

        versions = {source["id"]: source["version_id"] for source in sources}
        for row, hit in scan.matches(conn, sources, terms):
            if brief is not None:
                brief.consider(row)
                continue
            if conversation is not None:
                conversation.consider(row["segment_id"], row["speaker_label"], row["text"])
                continue
            if highlights is not None:
                highlights.consider(
                    row["segment_id"], row["occurred_at_ms"] + row["chunk_start_ms"], hit, row["text"],
                )
                continue
            matched += 1
            if not offset < matched <= offset + limit:
                continue
            results.append(_recall_excerpt(row, hit, versions))
        if brief is not None:
            results = [
                _recall_excerpt(row, daily_recall.Match("overview", cue), versions)
                for row, cue in brief.excerpts(conn)
            ]
        if conversation is not None:
            ids = conversation.selected_ids()
            chosen = queries.selected_segments(conn, ids)
            results = [_recall_excerpt(chosen[sid], daily_recall.Match("overview"), versions) for sid in ids]
        if highlights is not None:
            selected = highlights.selected()
            chosen = queries.selected_segments(conn, [item.segment_id for item in selected])
            results = [_recall_excerpt(chosen[item.segment_id], item.match, versions) for item in selected]
        sample = brief or highlights or conversation
        if sample is not None:
            body["eligible_segments"] = sample.eligible
            body["omitted_segments"] = sample.eligible - len(results)
    return {
        **body, "version": version, "unchanged": False, "results": results,
        "ambiguous_segments": scan.ambiguous_segments, "next_offset": offset + limit if matched > offset + limit else None,
    }


@router.get("/v1/search")
def search(
    q: str = Query(min_length=1, max_length=200, description="Whitespace-separated terms; all must match."),
    from_date: date | None = None,
    to_date: date | None = None,
    speaker_label: str | None = Query(default=None, pattern=SPEAKER_FILTER_PATTERN),
    speaker_name: str | None = Query(default=None, min_length=1, max_length=64),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=10_000),
    text_source: Literal["current", "original"] = Query(
        default="current",
        description="current: human correction where one is in force; original: the machine transcript only.",
    ),
    order: Literal["time", "relevance"] = Query(
        default="time",
        description=(
            "time (default): newest trusted recording first. relevance: same matches, ranked by literal "
            "evidence (contiguous phrase, then tight term window, then match share); ties keep time order."
        ),
    ),
    person_id: str | None = Query(
        default=None, pattern=people.PERSON_ID_PATTERN,
        description="Only segments whose speaker slot an admin explicitly linked to this confirmed person.",
    ),
    include_person: bool = Query(
        default=False,
        description="Add confirmed_person ({person_id, display_name} or null) to each result. Off by default.",
    ),
    include_source_versions: bool = False,
    conn: sqlite3.Connection = Depends(get_connection),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    terms = search_terms(q)
    if not terms:
        raise api_error(422, "empty_query", "q must contain at least one visible character")
    if person_id is not None and people.get(conn, person_id) is None:
        # Distinguishes "this person was deleted or never existed" from "no matching speech".
        raise api_error(404, "person_not_found", "No confirmed person with this id.")
    start_ms, end_ms = date_window(settings, from_date, to_date)
    filters = queries.SearchFilters(
        terms=terms,
        start_ms=start_ms,
        end_ms=end_ms,
        speaker_label=speaker_label,
        speaker_name_norm=normalize_for_search(clean_text(speaker_name)) if speaker_name else None,
        person_id=person_id,
        limit=limit + 1,
        offset=offset,
        text_source=text_source,
        order=order,
    )
    with read_snapshot(conn) if include_source_versions else nullcontext():
        rows, next_offset = _page(queries.search_segments(conn, filters), limit, offset)
        versions = _source_versions(conn, include_source_versions, (r["recording_id"] for r in rows))
    original = text_source == queries.TEXT_SOURCE_ORIGINAL
    results = [segment_view(row, terms, original=original) for row in rows]
    body: dict[str, Any] = {"content_notice": UNTRUSTED_CONTENT_NOTICE, "terms": terms, "text_source": text_source}
    if order == queries.ORDER_RELEVANCE:
        # Only added on opt-in, so the default response shape is unchanged.
        body["order"] = order
        for result, row in zip(results, rows):
            result["relevance"] = {
                "phrase": bool(row["rank_phrase"]),
                "window_chars": row["rank_window_chars"],
                "match_permille": row["rank_match_permille"],
            }
    if include_person or person_id is not None:
        # Opt-in only, so the default response shape stays exactly as before schema 17.
        body["include_person"] = True
        for result, row in zip(results, rows):
            result["confirmed_person"] = people.read_view(row["confirmed_person_id"], row["confirmed_person_name"])
    body["results"] = results
    body["next_offset"] = next_offset
    body.update(versions)
    return body


@router.get("/v1/people")
def list_people(
    limit: int = Query(default=50, ge=1, le=people.MAX_PAGE),
    offset: int = Query(default=0, ge=0, le=10_000),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Admin-confirmed people, by name. Only {person_id, display_name}: attributes stay admin-only."""
    rows, next_offset = _page(people.list_people(conn, limit=limit + 1, offset=offset), limit, offset)
    return {"people": [people.read_view(r["person_id"], r["display_name"]) for r in rows], "next_offset": next_offset}


@router.get("/v1/people/{person_id}")
def get_person(
    person_id: str = Path(pattern=people.PERSON_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    row = people.get(conn, person_id)
    if row is None:
        raise api_error(404, "person_not_found", "No confirmed person with this id.")
    return people.read_view(row["person_id"], row["display_name"])  # type: ignore[return-value]


@router.get("/v1/intake/status")
def intake_status(
    response: Response,
    source: Literal["auday", "manual"] = "auday",
    minutes: int = Query(default=60, ge=1, le=1440),
    expected: int | None = Query(default=None, ge=1, le=2**31 - 1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    """Receipt time only. The server cannot know whether the device had audio to upload."""
    response.headers["Cache-Control"] = "private, no-store"
    through_ms = to_ms(clock())
    since_ms = through_ms - minutes * 60_000
    older = {"queued": 0, "processing": 0, "failed": 0}
    counts = {**older, "transcribed": 0}
    for row in queries.receipt_counts(conn, source=source, since_ms=since_ms, through_ms=through_ms):
        bucket = counts if row["recent"] else older
        bucket[row["status"]] = row["total"]
    received = sum(counts.values())
    return {
        "source": source, "since_exclusive": iso_from_ms(since_ms), "through": iso_from_ms(through_ms),
        "received": received, "counts": counts, "older": older, "expected": expected,
        "missing": max(0, expected - received) if expected is not None else None,
    }


@router.get("/v1/recordings")
def list_recordings(
    from_date: date | None = None,
    to_date: date | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=10_000),
    conn: sqlite3.Connection = Depends(get_connection),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    start_ms, end_ms = date_window(settings, from_date, to_date)
    rows = queries.list_recordings(conn, start_ms=start_ms, end_ms=end_ms, limit=limit + 1, offset=offset)
    rows, next_offset = _page(rows, limit, offset)
    return {"recordings": [recording_view(row) for row in rows], "next_offset": next_offset}


@router.get("/v1/recordings/{recording_id}")
def get_recording(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    row = queries.get_recording(conn, recording_id)
    if row is None:
        raise api_error(404, "recording_not_found", "No recording with this id.")
    return recording_view(row, queries.list_speakers(conn, recording_id))


@router.get("/v1/recordings/{recording_id}/segments")
def list_segments(
    response: Response,
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    view: Literal["timeline", "conversation"] = Query(default="timeline"),
    include_source_versions: bool = False,
    include_evidence: bool = False,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "private, no-store"
    conversation = ConversationBrief(limit) if view == "conversation" else None
    if conversation is not None and offset:
        raise api_error(422, "invalid_conversation_scope", "Use the timeline for paging.")
    with read_snapshot(conn) if include_source_versions or include_evidence or conversation else nullcontext():
        recording = queries.get_recording(conn, recording_id)
        if recording is None:
            raise api_error(404, "recording_not_found", "No recording with this id.")
        if conversation is not None:
            for row in queries.conversation_turns(conn, recording_id):
                conversation.consider(row["segment_id"], row["speaker_label"], row["text"])
            selected = conversation.selected_ids()
            chosen = queries.selected_segments(conn, selected)
            rows = [chosen[sid] for sid in selected]
            next_offset = None
        else:
            page = queries.list_segments(conn, recording_id, limit=limit + 1, offset=offset)
            rows, next_offset = _page(page, limit, offset)
        versions = _source_versions(conn, include_source_versions, [recording_id])
    segments = [segment_view(row) for row in rows]
    body = {
        **versions,
        "content_notice": UNTRUSTED_CONTENT_NOTICE,
        "recording_id": recording_id,
        "segments": segments,
        "next_offset": next_offset,
    }
    if conversation is not None:
        body.update(view=view, eligible_segments=conversation.eligible, omitted_segments=conversation.eligible - len(rows))
    if include_evidence:
        body["recorded_at"] = iso_from_ms(trusted_start_ms(recording))
        for segment, row in zip(segments, rows):
            segment["confirmed_person"] = people.read_view(row["confirmed_person_id"], row["confirmed_person_name"])
    return body


MAX_CONTEXT_SEGMENTS = 3


@router.get("/v1/recordings/{recording_id}/segments/{segment_id}")
def get_segment_context(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    include_source_versions: bool = False,
    segment_id: int = Path(ge=1),
    before: int = Query(default=1, ge=0, le=MAX_CONTEXT_SEGMENTS),
    after: int = Query(default=1, ge=0, le=MAX_CONTEXT_SEGMENTS),
    include_original: bool = Query(
        default=False, description="Also return the superseded machine text of the cited segment as a distinct field."
    ),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """One cited segment's text with a small, capped window of neighbouring segments. Text only."""
    with read_snapshot(conn) if include_source_versions else nullcontext():
        row = queries.get_segment(conn, recording_id, segment_id)
        if row is None:
            raise api_error(404, "segment_not_found", "This recording has no segment with that id.")
        earlier, more_before, later, more_after = queries.segment_neighbors(conn, row, before=before, after=after)
        versions = _source_versions(conn, include_source_versions, [recording_id])
    return {
        **versions,
        "content_notice": UNTRUSTED_CONTENT_NOTICE,
        "recording_id": recording_id,
        "segment": segment_view(row, include_original=include_original),
        "context": {
            "max_per_side": MAX_CONTEXT_SEGMENTS,
            "before": [segment_view(r) for r in earlier],
            "after": [segment_view(r) for r in later],
            "more_before": more_before,
            "more_after": more_after,
        },
    }


@router.get("/v1/recordings/{recording_id}/segments/{segment_id}/revisions/{version}")
def get_segment_revision(
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    include_source_versions: bool = False,
    segment_id: int = Path(ge=1),
    version: int = Path(ge=1),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Resolves an evidence_ref (agentch:<rec>/segments/<id>/revisions/<version>) to one immutable event.

    The text is an untrusted human-entered quotation. A 'correction_cleared' event has no text.
    The admin note and the recording token are never returned.
    """
    with read_snapshot(conn) if include_source_versions else nullcontext():
        row = queries.get_segment_revision(conn, recording_id, segment_id, version)
        if row is None:
            raise api_error(404, "revision_not_found", "This segment of this recording has no revision with that version.")
        versions = _source_versions(conn, include_source_versions, [recording_id])
    return {
        **versions,
        "content_notice": UNTRUSTED_CONTENT_NOTICE,
        "recording_id": recording_id,
        "citation": citation_view(recording_id, segment_id, row["start_ms"], row["end_ms"]),
        "revision": revision_view(row),
    }


_FOLLOW_UP_CURSOR = re.compile(r"^(\d{4}-\d{2}-\d{2})~(\d{4}-\d{2}-\d{2})~(\d{1,18})$")
# A cursor stays valid for the local day it was issued and the next one, so a page
# fetched just after midnight continues the first page's window instead of failing.
_FOLLOW_UP_CURSOR_MAX_AGE_DAYS = 1


@dataclass(frozen=True)
class _FollowUpCursor:
    today: date  # local date the first page was computed for; later pages reuse it
    after: tuple[str, int]  # (due_date, task_id) of the last item returned


def _parse_follow_up_cursor(cursor: str | None, actual_today: date) -> _FollowUpCursor | None:
    """Cursor is '<window_today>~<due_date>~<task_id>'; opaque to clients."""
    if cursor is None:
        return None
    match = _FOLLOW_UP_CURSOR.match(cursor)
    try:
        if match is None:
            raise ValueError("cursor does not match the expected format")
        window_today = date.fromisoformat(match.group(1))
        date.fromisoformat(match.group(2))
    except ValueError:
        raise api_error(422, "invalid_cursor", "cursor must be a next_cursor value returned by this endpoint") from None
    age_days = (actual_today - window_today).days
    if not 0 <= age_days <= _FOLLOW_UP_CURSOR_MAX_AGE_DAYS:
        raise api_error(410, "cursor_expired", "cursor is from an earlier day; request the first page again")
    return _FollowUpCursor(today=window_today, after=(match.group(2), int(match.group(3))))


@router.get("/v1/follow-ups")
def list_follow_ups(
    include_source_versions: bool = False,
    include_task_progress: bool = False,
    due_within_days: int = Query(default=7, ge=0, le=30, description="Include tasks due today .. today+N."),
    overdue_days: int = Query(default=7, ge=0, le=30, description="Include overdue tasks at most N days late."),
    cursor: str | None = Query(default=None, max_length=40),
    limit: int = Query(default=20, ge=1, le=100),
    conn: sqlite3.Connection = Depends(get_connection),
    settings: Settings = Depends(get_settings),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    """Urgent follow-up queue for polling agents. Read-only: it never records what was delivered.

    Later pages reuse the local date of the first page (carried in the cursor), so a
    walk that crosses midnight keeps one window, urgency and days_until_due basis.
    """
    actual_today = clock().astimezone(settings.tz).date()
    parsed = _parse_follow_up_cursor(cursor, actual_today)
    today = parsed.today if parsed is not None else actual_today
    earliest = today - timedelta(days=overdue_days)
    latest = today + timedelta(days=due_within_days)
    with read_snapshot(conn) if include_source_versions else nullcontext():
        rows = queries.list_follow_ups(
            conn, earliest_due=earliest.isoformat(), latest_due=latest.isoformat(),
            after=parsed.after if parsed is not None else None, limit=limit + 1,
        )
        has_more = len(rows) > limit
        rows = rows[:limit]
        versions = _source_versions(conn, include_source_versions, (r["recording_id"] for r in rows))
    next_cursor = f"{today.isoformat()}~{rows[-1]['due_date']}~{rows[-1]['id']}" if has_more else None
    return {
        **versions,
        **_progress_fields(rows, include_task_progress),
        "content_notice": UNTRUSTED_CONTENT_NOTICE,
        "today": today.isoformat(),
        "timezone": settings.timezone,
        "window": {"earliest_due": earliest.isoformat(), "latest_due": latest.isoformat()},
        "follow_ups": [follow_up_view(row, today) for row in rows],
        "next_cursor": next_cursor,
    }


def _progress_fields(rows: list[sqlite3.Row], enabled: bool) -> dict[str, Any]:
    return {"task_progress": [progress_view(row) for row in rows]} if enabled else {}


@router.get("/v1/tasks/progress")
def list_task_progress(
    response: Response,
    after_id: int = Query(default=0, ge=0, le=2**63 - 1),
    limit: int = Query(default=200, ge=1, le=500),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Page through current task counters. Restart at zero for each poll, even with no new text."""
    response.headers["Cache-Control"] = "private, no-store"
    rows = queries.task_progress(conn, after_id=after_id, limit=limit + 1)
    return {
        "tasks": [progress_view(row) for row in rows[:limit]],
        "next_after_id": rows[limit - 1]["id"] if len(rows) > limit else None,
    }


@router.get("/v1/tasks")
def list_tasks(
    include_source_versions: bool = False,
    include_task_progress: bool = False,
    review_state: Literal["pending", "accepted", "dismissed"] | None = None,
    commitment: Literal["explicit", "uncertain"] | None = None,
    recording_id: str | None = Query(default=None, pattern=RECORDING_ID_PATTERN),
    completion: Literal["open", "completed"] | None = None,
    cancellation: Literal["active", "canceled", "all"] = Query(
        default="active",
        description=(
            "active (default): tasks an admin has not canceled. canceled: only canceled tasks (safe status, "
            "never the private reason). all: both."
        ),
    ),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    with read_snapshot(conn) if include_source_versions else nullcontext():
        rows = queries.list_tasks(
            conn, review_state=review_state, commitment=commitment, recording_id=recording_id,
            completion=completion, limit=limit + 1, offset=offset, cancellation=cancellation,
        )
        rows, next_offset = _page(rows, limit, offset)
        versions = _source_versions(conn, include_source_versions, (r["recording_id"] for r in rows))
    return {
        **versions,
        **_progress_fields(rows, include_task_progress),
        "content_notice": UNTRUSTED_CONTENT_NOTICE,
        "tasks": [task_view(row) for row in rows],
        "next_offset": next_offset,
    }


def _personal_deadline(row: sqlite3.Row) -> date | None:
    """Rank only by a date we can still show in the personal promise view."""
    if (not row["due_date"] or queries.due_date_withheld_reason(row) is not None
            or not still_matches_deadline(row["text"], row["due_text"])):
        return None
    return date.fromisoformat(row["due_date"])


def _deadline_priority(deadline: date | None, today: date) -> tuple[int, int]:
    if deadline is None:
        return 0, 0
    days = (deadline - today).days
    if days in (0, 1):
        return 3, -days
    if days < 0:
        return 2, days  # Most recently overdue first.
    return 1, -days


def _priority_promises(
    conn: sqlite3.Connection, limit: int, today: date,
) -> tuple[list[sqlite3.Row], dict[str, int]]:
    """Count all eligible promises. Keep at most one response page in memory."""
    selected = []
    eligible = {"confirmed": 0, "needs_review": 0}
    for row in queries.personal_task_rows(conn):
        confirmed = row["review_state"] == "accepted"
        eligible["confirmed" if confirmed else "needs_review"] += 1
        priority = confirmed, _deadline_priority(_personal_deadline(row), today), row["id"]
        if len(selected) < limit:
            heapq.heappush(selected, (priority, row))
        elif priority > selected[0][0]:
            heapq.heapreplace(selected, (priority, row))
    return [row for _, row in sorted(selected, reverse=True)], eligible


@router.get("/v1/tasks/mine")
def list_my_tasks(
    response: Response,
    view: Literal["timeline", "priorities"] = Query(default="timeline"),
    include_source_versions: bool = False,
    include_task_progress: bool = False,
    limit: int = Query(default=50, ge=1, le=100),
    after_id: int = Query(default=0, ge=0, le=2**63 - 1),
    task_id: int | None = Query(default=None, ge=1, le=2**63 - 1),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    """Separate reviewed promises from suggestions. A targeted reread applies the same gates."""
    response.headers["Cache-Control"] = "private, no-store"
    if task_id is not None and after_id:
        raise api_error(422, "invalid_task_page", "Use task_id or after_id, not both.")
    sample = {}
    if view == "priorities":
        if task_id is not None or after_id:
            raise api_error(422, "invalid_task_page", "A priority sample cannot use a task ID or cursor.")
        today = clock().astimezone(daily_recall.JST).date()
        rows, eligible = _priority_promises(conn, limit, today)
        sample = {"view": view, "as_of": today.isoformat(), "eligible": eligible}
    else:
        rows = queries.personal_tasks(conn, limit=limit + 1, after_id=after_id, task_id=task_id)
    confirmed, needs_review = [], []
    for row in rows[:limit]:
        item = open_task_view(row)
        item["source"]["recorded_at"] = iso_from_ms(trusted_start_ms(row))
        if item["due"]["date"] and _personal_deadline(row) is None:
            item["due"].update(date=None, date_status="withheld", withheld_reason="expression_changed")
        # Neither the date hidden by the trust gate nor a pre-feed source may form a reminder.
        item["reminder"] = None
        if row["review_state"] == "accepted":
            if item["due"]["date"] and item["source"]["recorded_at"] and row["source_version"]:
                item["reminder"] = {
                    "change_key": queries.follow_up_change_key(row),
                    "evidence_key": evidence_key(row),
                    "source_version": row["source_version"],
                }
            confirmed.append(item)
        else:
            needs_review.append(item)
    body = {
        **sample,
        **_progress_fields(rows[:limit], include_task_progress),
        "content_notice": UNTRUSTED_CONTENT_NOTICE, "confirmed": confirmed, "needs_review": needs_review,
        "next_after_id": rows[limit - 1]["id"] if len(rows) > limit else None,
    }
    if include_source_versions:
        # This query already selects each version in the statement that reads the evidence.
        body["source_versions"] = {row["recording_id"]: row["source_version"] for row in rows[:limit]}
    return body


# Cap the number of rows a client can ask to skip. This is not a database scan bound.
CONFIRMED_OPEN_MAX_OFFSET = 10_000


@router.get("/v1/tasks/confirmed-open")
def list_confirmed_open_tasks(
    include_source_versions: bool = False,
    include_task_progress: bool = False,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=CONFIRMED_OPEN_MAX_OFFSET),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    """Admin-accepted, open, not canceled tasks whose source evidence is usable (fixed gates, no filters).

    Read-only: no notification, no follow-up ledger entry, no write of any kind. Tasks without a
    trusted due date are included; their computed date is withheld (see open_task_view).
    owner_relation 'unknown' tasks are included and must not be treated as the user's.
    """
    with read_snapshot(conn) if include_source_versions else nullcontext():
        rows = queries.list_confirmed_open_tasks(conn, limit=limit + 1, offset=offset)
        rows, next_offset = _page(rows, limit, offset)
        versions = _source_versions(conn, include_source_versions, (r["recording_id"] for r in rows))
    capped = next_offset is not None and next_offset > CONFIRMED_OPEN_MAX_OFFSET
    return {
        **versions,
        **_progress_fields(rows, include_task_progress),
        "content_notice": UNTRUSTED_CONTENT_NOTICE,
        "tasks": [open_task_view(row) for row in rows],
        "next_offset": None if capped else next_offset,
        "pagination_limit_reached": capped,
    }
