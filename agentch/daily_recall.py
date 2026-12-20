"""Extractive, single-day recall. Never promotes a similar word or an adjacent quote to a fact."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

from agentch import queries
from agentch.textutil import normalize_for_search, snippet_at

JST = ZoneInfo("Asia/Tokyo")
MAX_GAP_MS = 5 * 60 * 1000
_KANA = str.maketrans({n: n + 96 for n in range(ord("ぁ"), ord("ゖ") + 1)})
_PURCHASE = re.compile(
    r"買(?:いに行[くき]|う|った|いました|ってきた|って来た|い物|わなかった|えなかった|いません|わない)"
    r"|購入(?:した|しました|する|できなかった|しなかった)?"
)


def related_snippet(text: str, shown: str) -> str | None:
    """A later purchase or refusal can fall outside a long excerpt containing the plan."""
    if not _PURCHASE.search(shown):
        return None
    last = None
    for action in _PURCHASE.finditer(text):
        last = action
    if last is None:
        return None
    extra = snippet_at(text, last.start())
    return extra if extra != shown and last.group() not in shown else None


def resolve_day(day: str, now: datetime) -> date:
    if day in ("今日", "昨日"):
        return now.astimezone(JST).date() - timedelta(days=int(day == "昨日"))
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day):
        raise ValueError("expected an ISO date")
    value = date.fromisoformat(day)
    if value in (date.min, date.max):
        raise ValueError("date has no representable UTC window")
    return value


def overview_version(
    day: date, recording_id: str | None, limit: int, sources: Iterable[sqlite3.Row], *, brief: bool = False,
) -> str | None:
    """Bind the first overview page to the full source set, including late arrivals and clock moves.

    Only opaque per-recording random versions enter the digest, never transcript content.
    Pre-feed recordings have no reliable change marker; always re-read a day containing one.
    """
    # v2 quotes include their individual source version. An older page lacks restore evidence.
    selection = "brief-v2" if brief else "overview-v2"
    digest = hashlib.sha256(f"{selection}/{day}/{recording_id}/{limit}".encode())
    for row in sources:
        if row["version_id"] is None:
            return None
        digest.update(row["version_id"].encode())
    return digest.hexdigest()


def _kana_variant(term: str) -> re.Pattern[str] | None:
    """One kana substitution, insertion or omission in a name. No user-supplied regex syntax."""
    kana = term.translate(_KANA)
    if not re.fullmatch("[ァ-ヶー]{4,24}", kana):
        return None
    changes = [kana[:i] + "[ァ-ヶー]?" + kana[i + 1:] for i in range(len(kana))]
    changes.extend(kana[:i] + "[ァ-ヶー]" + kana[i:] for i in range(1, len(kana)))
    return re.compile("|".join(changes))


@dataclass(frozen=True)
class Match:
    kind: str
    anchor: str = ""


class Matcher:
    def __init__(self, terms: list[str]) -> None:
        self.terms = [(term, _kana_variant(term)) for term in terms]

    def match(self, text: str) -> Match | None:
        if not self.terms:
            return Match("overview")
        norm = normalize_for_search(text)
        kind = "literal"
        anchor = ""
        for term, variant in self.terms:
            if term in norm:
                anchor = anchor or term
            elif variant and (near := variant.search(norm.translate(_KANA))):
                anchor = anchor or norm[near.start():near.end()]
                kind = "variant"
            elif _PURCHASE.fullmatch(term) and (action := _PURCHASE.search(norm)):
                anchor = anchor or action.group()
                if kind == "literal":
                    kind = "related"
            else:
                return None
        return Match(kind, anchor)


_Row = TypeVar("_Row", sqlite3.Row, dict[str, Any])


def with_context(rows: Iterable[_Row], matcher: Matcher) -> Iterator[tuple[_Row, Match]]:
    """One neighbor on each side, within the same recording and day. Context never seeds more context."""
    previous: _Row | None = None
    previous_hit = False
    emitted = False
    for row in rows:
        hit = matcher.match(row["text"])
        close = previous is not None and row["start_ms"] - previous["end_ms"] <= MAX_GAP_MS
        if hit and close and previous is not None and not emitted:
            yield previous, Match("context")
        emitted = bool(hit or (previous_hit and close))
        if emitted:
            yield row, hit or Match("context")
        previous, previous_hit = row, hit is not None


@dataclass
class DayScan:
    start_ms: int
    end_ms: int
    ambiguous_segments: int = 0

    def _within_day(self, rows: Iterable[sqlite3.Row]) -> Iterator[sqlite3.Row]:
        for row in rows:
            origin = row["occurred_at_ms"]
            if origin + row["chunk_start_ms"] < self.start_ms or origin + row["chunk_end_ms"] > self.end_ms:
                self.ambiguous_segments += 1
                continue
            yield row

    def matches(
        self, conn: sqlite3.Connection, sources: list[sqlite3.Row], terms: list[str],
    ) -> Iterator[tuple[sqlite3.Row, Match]]:
        matcher = Matcher(terms)
        for source in sources:
            rows = queries.overlapping_segments(conn, source["id"], self.start_ms, self.end_ms)
            yield from with_context(self._within_day(rows), matcher)
