"""Local, opt-in handoff of today's and yesterday's cited briefs from sync-once to MCP.

Only sync-once writes the pair. The caller still needs the read service for every use.
Neither the API archive nor the incremental feed contains this client cache.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, timedelta
import hmac
import json
from pathlib import Path
import re
import sqlite3
from typing import Iterator

import httpx

from agentch.daily_memory import DailyMemory, Fetch, InvalidOverview, Page, _cited
from agentch.db import transaction
from agentch.feed_reader import FeedReader, SyncError, private_connection, reader_file_exists, recording_key
from agentch.source_history import MAX_COUNTER
from agentch.task_history import TASK_HISTORY_DB, TaskConflict, check_task_page, refresh_task_history

_DB = "summaries.sqlite3"
Citation = tuple[str, int, int | None]  # recording ID, segment ID, latest revision (including a clear)
_SCHEMA = """CREATE TABLE IF NOT EXISTS snapshot (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1), payload TEXT NOT NULL, tag BLOB NOT NULL)"""
# If the read API grows new fields, do not persist them until the client can review the change.
_PAGE = frozenset("content_notice day timezone start end_exclusive terms view version unchanged results "
                  "ambiguous_segments next_offset eligible_segments omitted_segments retrieval".split())
_EXCERPT = frozenset("citation source_version spoken_at time_basis time_precision spoken_within speaker chunk_speaker transcript "
                     "snippet snippet_truncated match recorded_at confirmed_person".split())
_DETAILS = {
    "citation": "recording_id segment_id start_ms end_ms ref",
    "spoken_within": "start end",
    "speaker": "label display_name status speaker_id relation_to_owner",
    "chunk_speaker": "scope chunk_index ordinal key source identity",
    "transcript": "kind source version corrected_at evidence_ref superseded history_version",
    "confirmed_person": "kind person_id display_name",
}


def _check_page(page: Page) -> date:
    nested = {"results", "terms"}
    if (page.keys() != _PAGE or page["timezone"] != "Asia/Tokyo" or page["view"] != "brief"
            or page["terms"] != [] or len(page["results"]) > 40
            or any(isinstance(v, (list, dict)) for k, v in page.items() if k not in nested)):
        raise InvalidOverview
    for item in page["results"]:
        if item.keys() - {"related_snippet"} != _EXCERPT or not _cited(item):
            raise InvalidOverview
        for key, fields in _DETAILS.items():
            values = item[key]
            if values is None and key in ("chunk_speaker", "confirmed_person"):
                continue
            if not isinstance(values, dict) or values.keys() != set(fields.split()):
                raise InvalidOverview
            if any(isinstance(value, (list, dict)) for value in values.values()):
                raise InvalidOverview
        if any(isinstance(value, (list, dict)) for key, value in item.items() if key not in _DETAILS):
            raise InvalidOverview
    return date.fromisoformat(page["day"])


def _check_retirements(conn: sqlite3.Connection, page: Page) -> None:
    """A restored server can attest to an old version. Never quote a known withdrawn source."""
    versions = {}
    citations = []
    for item in page["results"]:
        rid = item["citation"]["recording_id"]
        if versions.setdefault(rid, item["source_version"]) != item["source_version"]:
            raise InvalidOverview
        citations.append((rid, item["citation"]["segment_id"], item["transcript"]["history_version"]))
    _check_versions(conn, versions, allow_unversioned=page["version"] is None)
    _check_edits(conn, versions, citations)


def _check_versions(
    conn: sqlite3.Connection, sources: dict[str, str | None], *, allow_unversioned: bool,
) -> None:
    versions = set()
    recordings = set()
    for rid, version in sources.items():
        recordings.add(recording_key(rid))
        if version is None and allow_unversioned:
            # A recording completed before feed support has no comparable version. Never cache it.
            continue
        if not isinstance(version, str) or not re.fullmatch(r"tfv_[0-9a-f]{32}", version):
            raise InvalidOverview
        versions.add(version)
    if recordings:
        placeholders = ",".join("?" for _ in recordings)
        if conn.execute(f"SELECT 1 FROM erased_recordings WHERE key IN ({placeholders}) LIMIT 1",
                        tuple(recordings)).fetchone():
            raise InvalidOverview
    if versions:
        placeholders = ",".join("?" for _ in versions)
        if conn.execute(f"SELECT 1 FROM retired WHERE version IN ({placeholders}) LIMIT 1", tuple(versions)).fetchone():
            raise InvalidOverview


def _check_edits(
    conn: sqlite3.Connection, sources: dict[str, str | None], citations: list[Citation],
) -> None:
    """Guard even a backup older than our first poll. Read only rows for quoted recordings."""
    if not citations:
        return
    keys = {recording_key(rid): rid for rid in sources}
    placeholders = ",".join("?" for _ in keys)
    protected = {}
    for key, version, changed, raw in conn.execute(
        f"SELECT key, version, clock_changed, revisions FROM citation_history WHERE key IN ({placeholders})",
        tuple(keys),
    ):
        rid = keys[key]
        revisions = json.loads(raw)
        if not isinstance(revisions, dict) or changed not in (0, 1) or sources[rid] is None:
            raise InvalidOverview
        if changed and sources[rid] != version:
            # A quote cannot prove the newly reported time belongs to a later clock correction.
            raise InvalidOverview
        protected[rid] = version, revisions
    for rid, sid, latest in citations:
        if (rid not in sources or type(sid) is not int or not 0 < sid <= MAX_COUNTER
                or latest is not None and (type(latest) is not int or not 0 < latest <= MAX_COUNTER)):
            raise InvalidOverview
        if rid not in protected:
            continue
        version, revisions = protected[rid]
        previous = revisions.get(str(sid))
        if type(previous) is not int or not 0 <= previous <= MAX_COUNTER:
            raise InvalidOverview  # No longer a surviving segment.
        if sources[rid] == version:
            if (latest or 0) != previous:
                raise InvalidOverview
        elif previous and (latest is None or latest <= previous):
            # Equal counters on different branches can carry different words. Only
            # the full feed reader can compare the two before admitting that version.
            raise InvalidOverview


@contextmanager
def _open(directory: Path, *, read_only: bool) -> Iterator[sqlite3.Connection]:
    with private_connection(directory, _DB, read_only=read_only) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        expected = {"snapshot", "retired", "erased_recordings", "citation_history"}
        can_initialize = not read_only and tables <= expected and (not tables or "snapshot" in tables)
        if tables != expected and not can_initialize:
            raise SyncError("not a daily summary database")
        yield conn


class SavedBriefs:
    def __init__(self, directory: Path, api: httpx.Client, token: str) -> None:
        self._directory = directory
        self._api = api
        self._token = token
        self._memory = DailyMemory()
        self._loaded: bytes | None = None

    def _tag(self, payload: str) -> bytes:
        # Bind even an unchanged quote to this API origin and credential. The file contains
        # plaintext excerpts and a local integrity tag, never the bearer token.
        scope = f"agentch:briefs:v2\0{self._api.base_url}\0"
        return hmac.digest(self._token.encode(), (scope + payload).encode(), "sha256")

    def _load(self, conn: sqlite3.Connection) -> tuple[bytes | None, dict[str, str]]:
        row = conn.execute("SELECT payload, tag FROM snapshot WHERE singleton=1").fetchone()
        if row is None:
            return None, {}
        payload, tag = row
        if (not isinstance(payload, str) or not isinstance(tag, bytes)
                or not hmac.compare_digest(tag, self._tag(payload))):
            raise InvalidOverview
        return tag, json.loads(payload)

    def _fetch(self, params: Page) -> Page:
        response = self._api.get("/v1/recall", params=params, follow_redirects=False,
                                 headers={"Authorization": f"Bearer {self._token}"})
        if response.status_code != 200:
            raise InvalidOverview
        return response.json()

    def _save(self, conn: sqlite3.Connection, saved: dict[str, str]) -> None:
        payload = json.dumps(saved, ensure_ascii=False)
        conn.execute("INSERT OR REPLACE INTO snapshot VALUES (1,?,?)", (payload, self._tag(payload)))

    def _publish_withdrawals(self, reader: FeedReader) -> None:
        # A later API failure must not roll back an edit or erasure the feed
        # confirmed. MCP never needs the feed token or transcript replica.
        with _open(self._directory, read_only=False) as conn, transaction(conn):
            conn.execute(_SCHEMA)
            conn.execute("CREATE TABLE IF NOT EXISTS retired (version TEXT PRIMARY KEY)")
            conn.execute("CREATE TABLE IF NOT EXISTS erased_recordings (key TEXT PRIMARY KEY)")
            conn.execute("""CREATE TABLE IF NOT EXISTS citation_history (
                         key TEXT PRIMARY KEY, version TEXT NOT NULL, clock_changed INTEGER NOT NULL,
                         revisions TEXT NOT NULL)""")
            conn.executemany("INSERT OR IGNORE INTO retired VALUES (?)", ((v,) for v in reader.retired_versions()))
            conn.executemany("INSERT OR IGNORE INTO erased_recordings VALUES (?)",
                             ((k,) for k in reader.erased_recordings()))
            conn.executemany("INSERT OR REPLACE INTO citation_history VALUES (?,?,?,?)", reader.citation_history())
            conn.execute("DELETE FROM citation_history WHERE key IN (SELECT key FROM erased_recordings)")

    def maintain_history(self, reader: FeedReader, *, preview: bool) -> None:
        """Keep prior opt-ins current without fetching briefs or recording any mock delivery."""
        has_briefs = reader_file_exists(self._directory, _DB)
        if has_briefs:
            self._publish_withdrawals(reader)
            # Keep the stops even if this is an unreadable or wrongly scoped
            # snapshot. Never re-sign another credential's cached excerpts.
            with _open(self._directory, read_only=False) as conn, transaction(conn):
                _, saved = self._load(conn)
                retained = {}
                for key, raw in saved.items():
                    try:
                        _check_retirements(conn, json.loads(raw))
                    except InvalidOverview:
                        continue
                    retained[key] = raw
                if len(retained) != len(saved):
                    self._save(conn, retained)
        has_tasks = reader_file_exists(self._directory, TASK_HISTORY_DB)
        if has_briefs and not has_tasks:
            raise SyncError("missing task history; reconcile before refreshing summaries")
        if preview or has_tasks:
            refresh_task_history(self._directory, self._api, self._token)

    def refresh(self, reader: FeedReader) -> dict[str, int]:
        """Serialize overlapping polls on the client file. No writer lock on the API archive."""
        try:
            self._publish_withdrawals(reader)
            refresh_task_history(self._directory, self._api, self._token)
            with _open(self._directory, read_only=False) as conn, transaction(conn):
                try:
                    _, saved = self._load(conn)
                except InvalidOverview:
                    # An explicit refresh after a token change must read both days anew.
                    saved = {}
                for _ in range(2):
                    memory = DailyMemory(saved)
                    pair = [memory.recall(self._fetch, {"day": name, "view": "brief"}) for name in ("今日", "昨日")]
                    today, yesterday = map(_check_page, pair)
                    if today - yesterday == timedelta(days=1):
                        break
                    # Midnight fell between the reads. Never commit a duplicated or partial pair.
                    saved = {}
                else:
                    raise InvalidOverview
                for page in pair:
                    _check_retirements(conn, page)
                self._save(conn, saved)
                return {"saved": len(saved), "uncacheable": 2 - len(saved),
                        "validated": sum(page["retrieval"] == "saved" for page in pair)}
        except TaskConflict:
            raise
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError, OverflowError, SyncError):
            raise SyncError("daily summaries unavailable") from None

    def check_tasks(self, page: Page, groups: tuple[str, ...]) -> None:
        try:
            check_task_page(self._directory, page, groups)
        except SyncError:
            raise InvalidOverview from None

    def check_sources(self, sources: dict[str, str | None], citations: list[Citation]) -> None:
        """Apply the same local withdrawals to a live response from another quotation tool."""
        try:
            with _open(self._directory, read_only=True) as conn:
                self._load(conn)
                _check_versions(conn, sources, allow_unversioned=True)
                _check_edits(conn, sources, citations)
        except SyncError:
            raise InvalidOverview from None

    def recall(self, fetch: Fetch, params: Page) -> Page:
        """Reload a committed pair on change. Validation failures cannot fall back to cached text."""
        try:
            with _open(self._directory, read_only=True) as conn:
                tag, saved = self._load(conn)
        except SyncError:
            raise InvalidOverview from None
        if tag != self._loaded:
            self._memory = DailyMemory(saved)
            self._loaded = tag
        page = self._memory.recall(fetch, params)
        try:
            with _open(self._directory, read_only=True) as conn:
                _check_retirements(conn, page)
        except SyncError:
            self._memory = DailyMemory()
            self._loaded = None
            raise InvalidOverview from None
        return page
