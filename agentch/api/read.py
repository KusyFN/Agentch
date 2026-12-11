"""Read-only agent API (scope: read). No endpoint here changes data or exposes audio."""

from __future__ import annotations

import sqlite3
from datetime import date
from typing import Any, Literal

from fastapi import APIRouter, Depends, Path, Query

from agentch import queries
from agentch.api.deps import RECORDING_ID_PATTERN, api_error, get_connection, get_settings, require_read
from agentch.api.views import recording_view, segment_view, task_view
from agentch.config import Settings
from agentch.textutil import UNTRUSTED_CONTENT_NOTICE, clean_text, normalize_for_search, search_terms
from agentch.timeutil import local_day_bounds_ms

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


@router.get("/v1/search")
def search(
    q: str = Query(min_length=1, max_length=200, description="Whitespace-separated terms; all must match."),
    from_date: date | None = None,
    to_date: date | None = None,
    speaker_label: str | None = Query(default=None, pattern=SPEAKER_FILTER_PATTERN),
    speaker_name: str | None = Query(default=None, min_length=1, max_length=64),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=10_000),
    conn: sqlite3.Connection = Depends(get_connection),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    terms = search_terms(q)
    if not terms:
        raise api_error(422, "empty_query", "q must contain at least one visible character")
    start_ms, end_ms = date_window(settings, from_date, to_date)
    filters = queries.SearchFilters(
        terms=terms,
        start_ms=start_ms,
        end_ms=end_ms,
        speaker_label=speaker_label,
        speaker_name_norm=normalize_for_search(clean_text(speaker_name)) if speaker_name else None,
        limit=limit + 1,
        offset=offset,
    )
    rows, next_offset = _page(queries.search_segments(conn, filters), limit, offset)
    return {
        "content_notice": UNTRUSTED_CONTENT_NOTICE,
        "terms": terms,
        "results": [segment_view(row, terms) for row in rows],
        "next_offset": next_offset,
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
    recording_id: str = Path(pattern=RECORDING_ID_PATTERN),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    if queries.get_recording(conn, recording_id) is None:
        raise api_error(404, "recording_not_found", "No recording with this id.")
    rows, next_offset = _page(queries.list_segments(conn, recording_id, limit=limit + 1, offset=offset), limit, offset)
    return {
        "content_notice": UNTRUSTED_CONTENT_NOTICE,
        "recording_id": recording_id,
        "segments": [segment_view(row) for row in rows],
        "next_offset": next_offset,
    }


@router.get("/v1/tasks")
def list_tasks(
    review_state: Literal["pending", "accepted", "dismissed"] | None = None,
    commitment: Literal["explicit", "uncertain"] | None = None,
    recording_id: str | None = Query(default=None, pattern=RECORDING_ID_PATTERN),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    conn: sqlite3.Connection = Depends(get_connection),
) -> dict[str, Any]:
    rows = queries.list_tasks(
        conn, review_state=review_state, commitment=commitment, recording_id=recording_id,
        limit=limit + 1, offset=offset,
    )
    rows, next_offset = _page(rows, limit, offset)
    return {
        "content_notice": UNTRUSTED_CONTENT_NOTICE,
        "tasks": [task_view(row) for row in rows],
        "next_offset": next_offset,
    }
