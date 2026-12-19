"""Detect rewound speech revisions after restoring an archive. Private reader metadata only."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import sqlite3

from agentch.feed_client import Json, SyncError

MAX_COUNTER = 2**63 - 1  # Source IDs and counters must fit in an archive SQLite INTEGER.
SCHEMA = """CREATE TABLE IF NOT EXISTS source_history (
    recording_key TEXT PRIMARY KEY, version TEXT NOT NULL, history TEXT NOT NULL)"""


class HistoryConflict(SyncError):
    """A surviving reader observed a change missing from this server snapshot."""


def _counter(value: int) -> int:
    if type(value) is not int or not 0 <= value <= MAX_COUNTER:
        raise SyncError("invalid source history counter")
    return value


@dataclass(frozen=True)
class History:
    clock: int
    times: tuple[str | None, str | None]
    erased: int
    remaining: frozenset[int]
    revisions: dict[int, tuple[int, str]]

    @classmethod
    def from_payload(cls, key: str, payload: Json) -> History:
        metadata = payload["recording"]
        timing = metadata["recording_time"]
        remaining = set()
        revisions = {}
        for part in payload["segments"]:
            sid = part["segment_id"]
            if type(sid) is not int or not 0 < sid <= MAX_COUNTER or sid in remaining:
                raise SyncError("invalid source history segment")
            remaining.add(sid)
            transcript = part["transcript"]
            number = transcript["history_version"]
            if transcript["kind"] == "human_correction":
                if number is None or type(transcript["version"]) is not int or transcript["version"] != number:
                    raise SyncError("inconsistent correction history")
            elif transcript["kind"] != "machine_transcript" or transcript["version"] is not None:
                raise SyncError("invalid transcript history")
            if number is None:
                continue
            if _counter(number) == 0:
                raise SyncError("invalid source history version")
            # Equal revision numbers on different restore branches can have
            # different words. This private tag is dropped on segment erasure.
            state = [key, sid, number, transcript["kind"], part["text"]]
            tag = hashlib.sha256(json.dumps(state, ensure_ascii=False).encode()).hexdigest()
            revisions[sid] = (number, tag)
        return cls(_counter(metadata["clock_revision"]), (timing["source_start"], timing["source_end"]),
                   _counter(metadata["segments_erased_individually"]), frozenset(remaining), revisions)

    def check_after(self, older: History) -> None:
        if self.clock < older.clock or self.clock == older.clock and self.times != older.times:
            raise HistoryConflict("recording clock history changed; reconcile the archive")
        # A completed transcript can lose a segment through erasure. It cannot
        # regain a deleted ID or replace it with another ID at the same count.
        if (not self.remaining <= older.remaining
                or self.erased - older.erased != len(older.remaining) - len(self.remaining)):
            raise HistoryConflict("segment erasure history changed; reconcile the archive")
        for sid, previous in older.revisions.items():
            if sid not in self.remaining:
                continue
            current = self.revisions.get(sid)
            if current is None or current[0] < previous[0] or current[0] == previous[0] and current != previous:
                raise HistoryConflict("transcript revision history changed; reconcile the archive")

    def encode(self) -> str:
        return json.dumps([self.clock, self.times, self.erased, sorted(self.remaining), self.revisions],
                          separators=(",", ":"))

    @classmethod
    def decode(cls, raw: str) -> History:
        clock, times, erased, remaining, revisions = json.loads(raw)
        if (not isinstance(times, list) or len(times) != 2
                or any(t is not None and not isinstance(t, str) for t in times)
                or not isinstance(remaining, list)
                or any(type(sid) is not int or not 0 < sid <= MAX_COUNTER for sid in remaining)
                or len(set(remaining)) != len(remaining) or not isinstance(revisions, dict)):
            raise SyncError("invalid saved source history")
        live = frozenset(remaining)
        checked: dict[int, tuple[int, str]] = {}
        for sid, pair in revisions.items():
            if (not sid.isdecimal() or str(int(sid)) != sid or int(sid) not in live
                    or not isinstance(pair, list) or len(pair) != 2 or _counter(pair[0]) == 0
                    or not isinstance(pair[1], str) or not re.fullmatch("[0-9a-f]{64}", pair[1])):
                raise SyncError("invalid saved revision history")
            checked[int(sid)] = (pair[0], pair[1])
        return cls(_counter(clock), (times[0], times[1]), _counter(erased), live, checked)


def observe(conn: sqlite3.Connection, key: str, payload: Json) -> None:
    """Run inside the replica transaction before accepting another full snapshot."""
    old = conn.execute("SELECT history FROM source_history WHERE recording_key=?", (key,)).fetchone()
    current = History.from_payload(key, payload)
    if old:
        current.check_after(History.decode(old[0]))
    if current.clock or current.erased or current.revisions:
        conn.execute("INSERT OR REPLACE INTO source_history VALUES (?,?,?)",
                     (key, payload["source_version"], current.encode()))
