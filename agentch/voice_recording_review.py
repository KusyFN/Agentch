"""Read-only, opt-in local review of bounded windows from one finished recording.

Only the window is being compared. Never assign the result to a whole segment,
recording-local cluster or person. No query features or proposals are persisted.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from agentch.config import Settings
from agentch.db import read_snapshot
from agentch.recording_clock import EFFECTIVE_START_SQL, EFFECTIVE_TRUSTED_SQL
from agentch.timeutil import Clock, iso_from_ms, to_ms
from agentch.voice_embedding import MAX_SPAN_MS, MIN_SPAN_MS, EmbeddingBackend
from agentch.voice_match_preview import QueryVoice, VoiceMatchInputError
from agentch.voice_query_span import load_ready_recording, span_overlapped
from agentch.voice_reference_eligibility import RECORDING_ID_PATTERN
from agentch.voice_reference_intents import _mutation_counter
from agentch.voice_reference_probe import _Binding, _Refused, _embed_bound_span, _load_chunk_source, _require_platform_support
from agentch.voice_screen import TurnDetector
from agentch.voice_speaker_candidate import (
    MAX_REVIEW_WINDOWS, MAX_SEGMENT_ID, AuthorizedReferenceSource, _SnapshotRefused, match_recording_page,
)

_CURSOR = re.compile(r"(tfv_[0-9a-f]{32}):([1-9][0-9]{0,18}):(0|[1-9][0-9]{0,8})")


@dataclass(frozen=True)
class ReviewRequest:
    recording_id: str
    limit: int
    cursor: str | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.recording_id, str) or not re.fullmatch(RECORDING_ID_PATTERN, self.recording_id)
                or type(self.limit) is not int or not 1 <= self.limit <= MAX_REVIEW_WINDOWS):
            raise ValueError("invalid recording review request")
        if self.cursor is not None:
            match = _CURSOR.fullmatch(self.cursor) if isinstance(self.cursor, str) else None
            if match is None or int(match[2]) > MAX_SEGMENT_ID:
                raise ValueError("invalid recording review cursor")


@dataclass(frozen=True)
class _Header:
    source_version: str
    start_ms: int | None
    expires_ms: int
    mutations: int
    linked_people: frozenset[str] = field(repr=False)
    source: tuple[Any, ...] = field(repr=False)


@dataclass(frozen=True)
class _Window:
    segment_id: int
    start_ms: int
    end_ms: int
    manual: bool
    binding: _Binding | None = field(repr=False)


@dataclass(frozen=True)
class _Page:
    header: _Header
    windows: tuple[_Window, ...]
    next_cursor: str | None


def _header(conn: sqlite3.Connection, rid: str, now_ms: int) -> _Header:
    recording, job = load_ready_recording(conn, rid, now_ms=now_ms)
    row = conn.execute(
        f"""SELECT v.version_id, CASE WHEN {EFFECTIVE_TRUSTED_SQL} THEN {EFFECTIVE_START_SQL} END AS start_ms
            FROM recordings r JOIN transcript_feed_source_versions v ON v.recording_id = r.id
            WHERE r.id = ?""", (rid,),
    ).fetchone()
    if row is None or not re.fullmatch(r"tfv_[0-9a-f]{32}", row["version_id"]):
        raise _Refused("recording_not_ready")
    linked = conn.execute("SELECT person_id FROM recording_speaker_people WHERE recording_id = ?", (rid,))
    return _Header(row["version_id"], row["start_ms"], recording["audio_expires_at_ms"],
                   _mutation_counter(conn, rid), frozenset(r[0] for r in linked), (tuple(recording), tuple(job)))


def _bounds(start_ms: int, end_ms: int, index: int) -> tuple[int, int, int]:
    """Split evenly so e.g. 16 seconds yields two usable 8 s windows, without a 1 s tail."""
    duration = end_ms - start_ms
    count = (duration + MAX_SPAN_MS - 1) // MAX_SPAN_MS
    if duration <= 0 or start_ms < 0:
        raise _Refused("source_not_canonical")
    if not 0 <= index < count:
        raise _Refused("stale_cursor")
    return start_ms + index * duration // count, start_ms + (index + 1) * duration // count, count


def _read_page(conn: sqlite3.Connection, request: ReviewRequest, now_ms: int) -> _Page:
    """Read metadata and writer commitments together. Never hold the snapshot across inference."""
    rid = request.recording_id
    header = _header(conn, rid, now_ms)
    first_id, first_index = 0, 0
    if request.cursor:
        version, sid, index = request.cursor.split(":")
        if version != header.source_version:
            raise _Refused("stale_cursor")
        first_id, first_index = int(sid), int(index)
    segments = conn.execute(
        """SELECT s.id, s.start_ms, s.end_ms, s.chunk_id, c.audio_file_id, s.speaker_label, sp.speaker_id,
                  sp.display_name IS NOT NULL OR sp.is_self = 1 OR p.person_id IS NOT NULL AS manual
           FROM segments s
           JOIN chunks c ON c.id = s.chunk_id AND c.recording_id = s.recording_id
           LEFT JOIN recording_speakers sp ON sp.recording_id = s.recording_id AND sp.label = s.speaker_label
           LEFT JOIN recording_speaker_people p ON p.recording_id = sp.recording_id AND p.speaker_id = sp.speaker_id
           WHERE s.recording_id = ? AND s.id >= ? ORDER BY s.id LIMIT ?""",
        (rid, first_id, request.limit + 1),
    ).fetchall()
    if first_id and (not segments or segments[0]["id"] != first_id):
        raise _Refused("stale_cursor")
    windows = []
    for segment in segments:
        sid = segment["id"]
        index = first_index if sid == first_id else 0
        while True:
            start, end, count = _bounds(segment["start_ms"], segment["end_ms"], index)
            if len(windows) == request.limit:
                return _Page(header, tuple(windows), f"{header.source_version}:{sid}:{index}")
            manual = bool(segment["manual"])
            binding = None
            if (not manual and end - start >= MIN_SPAN_MS
                    and not span_overlapped(conn, rid, segment_id=sid, start_ms=start, end_ms=end)):
                binding = _load_chunk_source(
                    conn, authority=(("segment", tuple(segment)),), recording_id=rid,
                    chunk_id=segment["chunk_id"], chunk_audio_file_id=segment["audio_file_id"],
                    audio_expires_at_ms=header.expires_ms, span_start_ms=start, span_end_ms=end, now_ms=now_ms,
                )
            windows.append(_Window(sid, start, end, manual, binding))
            index += 1
            if index == count:
                break
    return _Page(header, tuple(windows), None)


def _ensure_current(conn: sqlite3.Connection, request: ReviewRequest, page: _Page, clock: Clock, *,
                    full: bool = False) -> None:
    try:
        with read_snapshot(conn):
            now = to_ms(clock())
            if full:
                unchanged = _read_page(conn, request, now) == page
            else:
                unchanged = _header(conn, request.recording_id, now) == page.header
    except _Refused:
        unchanged = False
    if not unchanged:
        raise _Refused("authorization_changed")


def review_page(
    conn: sqlite3.Connection, settings: Settings, request: ReviewRequest, *, backend: EmbeddingBackend,
    detector: TurnDetector, source: AuthorizedReferenceSource, clock: Clock,
) -> dict[str, Any]:
    """Return one fresh page, or one fixed refusal code with no stale or partial proposals."""
    if settings.voice_reference_intents_enabled is not True or detector is None:
        return {"ok": False, "code": "feature_disabled"}
    rid = request.recording_id
    try:
        _require_platform_support()
        with read_snapshot(conn):
            page = _read_page(conn, request, to_ms(clock()))
        queries: dict[int, QueryVoice] = {}
        for index, window in enumerate(page.windows):
            if window.binding is None:
                continue
            _ensure_current(conn, request, page, clock)
            try:
                feature = _embed_bound_span(settings.audio_dir, window.binding, backend, detector=detector)
            except _Refused as refused:
                if refused.code == "query_not_eligible":
                    continue
                raise
            queries[index] = feature.to_query_voice(rid)
        _ensure_current(conn, request, page, clock, full=True)
        suggestions = {}
        if queries:
            ids = match_recording_page(tuple(queries.values()), source, enabled=True)
            suggestions = dict(zip(queries, ids, strict=True))
            _ensure_current(conn, request, page, clock, full=True)
    except (_Refused, _SnapshotRefused) as refused:
        return {"ok": False, "code": refused.code}
    except VoiceMatchInputError:
        return {"ok": False, "code": "invalid_backend"}

    rows = []
    for index, window in enumerate(page.windows):
        person = suggestions.get(index)
        # A human already assigned this person elsewhere in the recording.
        if person in page.header.linked_people:
            person = None
        rows.append({
            "segment_id": window.segment_id, "start_ms": window.start_ms, "end_ms": window.end_ms,
            "state": "manual" if window.manual else ("candidate" if person else "unknown"),
            "candidate_person_id": person,
        })
    return {
        "ok": True, "code": "reviewed", "recording_id": rid, "recording_start": iso_from_ms(page.header.start_ms),
        "source_version": page.header.source_version, "windows": rows, "next_cursor": page.next_cursor,
        "requires_human_confirmation": True, "calibrated": False,
    }
