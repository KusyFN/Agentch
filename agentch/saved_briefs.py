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
import sqlite3
from typing import Iterator

import httpx

from agentch.daily_memory import DailyMemory, Fetch, InvalidOverview, Page, _cited
from agentch.db import transaction
from agentch.feed_reader import SyncError, private_connection

_DB = "summaries.sqlite3"
_SCHEMA = """CREATE TABLE IF NOT EXISTS snapshot (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1), payload TEXT NOT NULL, tag BLOB NOT NULL)"""
# If the read API grows new fields, do not persist them until the client can review the change.
_PAGE = frozenset("content_notice day timezone start end_exclusive terms view version unchanged results "
                  "ambiguous_segments next_offset eligible_segments omitted_segments retrieval".split())
_EXCERPT = frozenset("citation spoken_at time_basis time_precision spoken_within speaker chunk_speaker transcript "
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


@contextmanager
def _open(directory: Path, *, read_only: bool) -> Iterator[sqlite3.Connection]:
    with private_connection(directory, _DB, read_only=read_only) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if (read_only or tables) and tables != {"snapshot"}:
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
        scope = f"agentch:briefs:v1\0{self._api.base_url}\0"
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

    def refresh(self) -> dict[str, int]:
        """Serialize overlapping polls on the client file. No writer lock on the API archive."""
        try:
            with _open(self._directory, read_only=False) as conn, transaction(conn):
                conn.execute(_SCHEMA)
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
                payload = json.dumps(saved, ensure_ascii=False)
                conn.execute("INSERT OR REPLACE INTO snapshot VALUES (1,?,?)", (payload, self._tag(payload)))
                return {"saved": len(saved), "uncacheable": 2 - len(saved),
                        "validated": sum(page["retrieval"] == "saved" for page in pair)}
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError, OverflowError, SyncError):
            raise SyncError("daily summaries unavailable") from None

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
        return self._memory.recall(fetch, params)
