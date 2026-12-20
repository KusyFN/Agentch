"""Transactional, opt-in consumer of the incremental feed. No scheduler or outbound messages.

Use one dedicated private directory per reader and feed scope. This database belongs
to the client, never the Agentch archive. Its text is sensitive and untrusted.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
import stat
from typing import Iterator

import httpx

from agentch.db import connect_readonly, transaction
from agentch.feed_client import Completion, CursorLost, FeedClient, Json, SourceChanged, SyncError
from agentch.transcript_feed import DEFAULT_PAGE_TEXT_BYTES, MAX_VALIDITY_SOURCES

_MAX_ATTEMPTS = 3
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS reader (
         singleton INTEGER PRIMARY KEY CHECK(singleton=1), feed_id TEXT NOT NULL,
         activation TEXT NOT NULL, checkpoint TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS sources (
         source_id TEXT PRIMARY KEY, replay TEXT NOT NULL, version TEXT, payload TEXT,
         erased INTEGER NOT NULL DEFAULT 0, reported TEXT, seen INTEGER NOT NULL DEFAULT 0,
         pending INTEGER NOT NULL DEFAULT 0,
         CHECK((version IS NULL) = (payload IS NULL)))""",
    # Remember ids only. Restoring an older server must not resurrect a known superseded revision.
    "CREATE TABLE IF NOT EXISTS retired (version TEXT PRIMARY KEY)",
    "CREATE UNIQUE INDEX IF NOT EXISTS source_by_version ON sources(version) WHERE version IS NOT NULL",
)


@contextmanager
def private_connection(directory: Path, filename: str, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
    """Client-only SQLite file in an owner-only directory. Caller owns schema and transactions."""
    if filename not in {"transcripts.sqlite3", "receipts.sqlite3", "summaries.sqlite3", "task-progress.sqlite3"}:
        raise ValueError("invalid reader database name")
    try:
        if not read_only:
            directory.mkdir(mode=0o700, exist_ok=True)
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise SyncError("reader directory must be private and owned by this user")
        path = directory / filename
        flags = os.O_RDONLY if read_only else os.O_CREAT | os.O_RDWR
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_nlink != 1 or info.st_mode & 0o077):
                raise SyncError("unsafe reader database")
        finally:
            os.close(fd)
        connection = connect_readonly(path) if read_only else sqlite3.connect(path, isolation_level=None)
        with closing(connection) as conn:
            if not read_only:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA secure_delete = ON")
            yield conn
    except (sqlite3.Error, OSError):
        raise SyncError("reader storage unavailable") from None
    except (KeyError, TypeError, ValueError, IndexError):
        raise SyncError("invalid feed or reader data") from None


@contextmanager
def _store(directory: Path) -> Iterator[sqlite3.Connection]:
    # One writer at a time, including across overlapping hourly invocations. A remote
    # failure rolls the whole pass back. No lock is held on the producer's archive.
    with private_connection(directory, "transcripts.sqlite3") as conn, transaction(conn):
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables and tables != {"reader", "sources", "retired"}:
            raise SyncError("not a reader database")
        for sql in _SCHEMA:
            conn.execute(sql)
        yield conn


@dataclass(frozen=True)
class Pending:
    """Replace this source's digest at version, or purge it when version is None."""

    source_id: str
    version: str | None


@dataclass(frozen=True)
class SyncChanges:
    """The change since the last committed poll. No text or credential in the result."""

    added: tuple[str, ...]
    updated: tuple[str, ...]
    removed: tuple[str, ...]
    rewound: bool


def _invalidate(conn: sqlite3.Connection, source_id: str, state: str, version: str | None) -> bool:
    """Drop invalid text. True means the caller may retrieve a fresh version for this source."""
    row = conn.execute("SELECT version, erased FROM sources WHERE source_id=?", (source_id,)).fetchone()
    blocked = row["erased"] or conn.execute("SELECT 1 FROM retired WHERE version=?", (version,)).fetchone()
    if row["version"] == version and not blocked and state == "available":
        return False
    if row["version"] and not blocked and state in {"available", "erased"}:
        conn.execute("INSERT OR IGNORE INTO retired VALUES (?)", (row["version"],))
    if row["version"] or (state == "erased" and not row["erased"]):
        conn.execute(
            """UPDATE sources SET pending=1, version=NULL, payload=NULL, erased=max(erased, ?)
               WHERE source_id=?""", (state == "erased", source_id),
        )
    return not blocked and state == "available"


def _save(conn: sqlite3.Connection, event: Completion) -> None:
    conn.execute("INSERT OR IGNORE INTO sources(source_id,replay) VALUES (?,?)", (event.source_id, event.replay_cursor))
    if _invalidate(conn, event.source_id, event.state, event.version):
        conn.execute(
            "UPDATE sources SET pending=1, replay=?, version=?, payload=? WHERE source_id=?",
            (event.replay_cursor, event.version, json.dumps(event.payload, ensure_ascii=False), event.source_id),
        )


def _changes(conn: sqlite3.Connection, rewound: bool) -> SyncChanges:
    added, updated, removed = [], [], []
    for row in conn.execute("SELECT source_id, version, seen FROM sources WHERE version IS NOT reported ORDER BY rowid"):
        if row["version"] is None:
            removed.append(row["source_id"])
        elif row["seen"]:
            updated.append(row["source_id"])
        else:
            added.append(row["source_id"])
    conn.execute("UPDATE sources SET reported=version, seen=1 WHERE version IS NOT reported")
    return SyncChanges(tuple(added), tuple(updated), tuple(removed), rewound)


class FeedReader:
    def __init__(self, client: httpx.Client, token: str, directory: Path, *,
                 max_text_bytes: int = DEFAULT_PAGE_TEXT_BYTES):
        self._feed = FeedClient(client, token, max_text_bytes)
        self._directory = directory

    def sync(self) -> SyncChanges:
        """Commit all completions through the initial head and all observed revisions, or none."""
        rewind = False
        for _ in range(_MAX_ATTEMPTS):
            try:
                with _store(self._directory) as conn:
                    return self._poll(conn, rewind)
            except CursorLost:
                # Only the two explicit restore conflicts permit a rewind, in the *same* scope.
                rewind = True
            except SourceChanged:
                continue
        raise SyncError("feed kept changing; checkpoint not advanced")

    def _poll(self, conn: sqlite3.Connection, rewind: bool) -> SyncChanges:
        head = self._feed.head()
        feed_id, activation, target = head["feed_id"], head["activation_cursor"], head["head_cursor"]
        conn.execute("INSERT OR IGNORE INTO reader VALUES (1,?,?,?)", (feed_id, activation, activation))
        meta = conn.execute("SELECT * FROM reader").fetchone()
        if meta["feed_id"] != feed_id or meta["activation"] != activation:
            raise SyncError("feed scope changed; use a separate private directory")
        cursor = activation if rewind else meta["checkpoint"]
        delivered: set[str] = set()
        while cursor != target:
            event = self._feed.completion(feed_id, cursor)
            if event.source_id in delivered or len(delivered) >= head["events_since_activation"]:
                raise SyncError("feed did not progress to the captured head")
            delivered.add(event.source_id)
            _save(conn, event)
            cursor = event.position

        # Edits, erasures, speaker changes and clock corrections do not append a completion.
        # Check old AND new sources, even if the checkpoint and head were already equal.
        after = 0
        while batch := conn.execute(
            "SELECT rowid, source_id, replay FROM sources WHERE rowid>? ORDER BY rowid LIMIT ?",
            (after, MAX_VALIDITY_SOURCES),
        ).fetchall():
            after = batch[-1]["rowid"]
            statuses = self._feed.validity(feed_id, [r["source_id"] for r in batch])
            for row, status in zip(batch, statuses, strict=True):
                sid, state, version = status["source_id"], status["state"], status["source_version"]
                if _invalidate(conn, sid, state, version):
                    event = self._feed.completion(feed_id, row["replay"])
                    if (event.source_id, event.version) != (sid, version):
                        raise SourceChanged("source changed during replay")
                    _save(conn, event)
        conn.execute("UPDATE reader SET checkpoint=?", (target,))
        return _changes(conn, rewind)

    def retired_versions(self) -> Iterator[str]:
        """Stream previously invalidated version IDs only, without opening the feed or returning text."""
        with private_connection(self._directory, "transcripts.sqlite3", read_only=True) as conn:
            for row in conn.execute("SELECT version FROM retired"):
                yield row["version"]

    def pending(self, limit: int = MAX_VALIDITY_SOURCES) -> tuple[Pending, ...]:
        """Unacknowledged ids only. Call validate_and_read before using any text."""
        if not 1 <= limit <= MAX_VALIDITY_SOURCES:
            raise ValueError("invalid pending batch size")
        with _store(self._directory) as conn:
            rows = conn.execute(
                "SELECT source_id, version FROM sources WHERE pending=1 ORDER BY rowid LIMIT ?", (limit,),
            )
            return tuple(Pending(*row) for row in rows)

    def acknowledge(self, delivery: Pending) -> bool:
        """Call after idempotent downstream storage. A late ack cannot hide a newer change."""
        with _store(self._directory) as conn:
            result = conn.execute(
                "UPDATE sources SET pending=0 WHERE source_id=? AND version IS ? AND pending=1",
                (delivery.source_id, delivery.version),
            )
            return result.rowcount == 1

    def validate_version(self, version: str) -> Json | None:
        """Only a source already in this reader's scope can confirm a task revision."""
        with _store(self._directory) as conn:
            row = conn.execute("SELECT source_id FROM sources WHERE version = ?", (version,)).fetchone()
        if row is None:
            return None
        payload = self.validate_and_read(row["source_id"])
        return payload if payload and payload["source_version"] == version else None

    def validate_and_read(self, source_id: str) -> Json | None:
        """Recheck before each use. Purge a stale copy, leaving its replacement to the next poll."""
        with _store(self._directory) as conn:
            row = conn.execute(
                "SELECT feed_id, version, payload FROM reader CROSS JOIN sources WHERE source_id=?", (source_id,),
            ).fetchone()
            if not row or row["payload"] is None:
                return None
            (status,) = self._feed.validity(row["feed_id"], [source_id])
            if status["source_version"] != row["version"] or status["state"] != "available":
                _invalidate(conn, source_id, status["state"], status["source_version"])
                return None
            payload = json.loads(row["payload"])
            if payload["source_id"] != source_id or payload["source_version"] != row["version"]:
                raise SyncError("stored source does not match its id and revision")
            return payload
