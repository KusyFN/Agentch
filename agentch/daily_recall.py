"""Extractive, single-day recall. Never promotes a similar word or an adjacent quote to a fact."""

from __future__ import annotations

import hashlib
import heapq
import re
import sqlite3
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

from agentch import queries
from agentch.task_extraction import has_playback_cue
from agentch.textutil import distinct_terms, normalize_for_search, snippet_at
from agentch.timeutil import iso_from_ms

JST = ZoneInfo("Asia/Tokyo")
MAX_GAP_MS = 5 * 60 * 1000
_KANA = str.maketrans({n: n + 96 for n in range(ord("ぁ"), ord("ゖ") + 1)})
_PLAN = r"(?:買(?:いに[行い](?:く|きます|った|きました|ってきます|ってくる)|う|います|ってくる)|購入(?:する|します))"
_OUTCOME = (
    r"(?:買(?:った|いました|って[き来](?:た|ました)|ってい?(?:ない|ません)|わなかった|えなかった|[いえ]ませんでした"
    r"|え(?:た|ました)|っ(?:てお|と)いた)"
    r"|購入(?:した|しました|できなかった|しなかった|できませんでした))"
)
_PURCHASE = re.compile(rf"{_PLAN}|{_OUTCOME}|買(?:い物|いません|わない)|購入")
_WORD = "一-龯々ァ-ヶーa-z0-9"
# Do not start partway through a longer noun when a spoken object marker is absent.
_ITEM = rf"(?<![{_WORD}])(?P<item>お?[{_WORD}]{{1,24}})"
_PLAN_ITEM = re.compile(rf"{_ITEM}[をもは]?[、, ]?{_PLAN}(?:予定(?:です)?|つもり(?:です)?)?[よねぞ]?$")
_ADVERB = r"(?:(?:さっき|もう|無事に?|結局|売り切れで|やっと|先ほど)[、 ]?){0,2}"
_ITEM_REPORT = re.compile(rf"{_ITEM}[をもはが]?[、, ]?{_ADVERB}{_OUTCOME}(?:んだ|んです)?[よね]?$")
_BARE_REPORT = re.compile(rf"{_ADVERB}{_OUTCOME}(?:んだ|んです)?[よね]?[。!！]?$")
_QUESTION = re.compile(
    rf"(?:(?P<shop>[{_WORD}]{{2,24}}|[ぁ-ゖー]{{4,24}})[でへに][、,]?)?"
    rf"(?:{_ITEM}[をは]?[、,]?)?{_ADVERB}(?P<action>{_OUTCOME}|{_PLAN})(?:っけ|んだっけ|かな|のかな|の|か)?\?"
)
_OTHER_DAY = re.compile(r"昨日|おととい|きのう|昨夜|先週|先月|去年|明日|あした|明後日|来週|来月|来年|\d+日[前後]|\d+月\d+日")
_BREAKS = re.compile(r"[。!\n]|(?<=\?)")
_QUOTED = re.compile(r'[「」『』“”"]')


def recall_terms(query: str) -> list[str]:
    """Split only an explicit Japanese shopping question. Leave literal search and quoted phrases alone."""
    terms = distinct_terms(query)
    if len(terms) == 1 and not terms[0].startswith(("今日", "昨日")):
        question = _QUESTION.fullmatch(terms[0])
        if question and (question["shop"] or question["item"]):
            return list(dict.fromkeys(word for word in question.groups() if word))
    return terms


def purchase_question(text: str) -> str:
    """A reader asking a question may omit '?'. Never broaden an ordinary literal search."""
    verb = text.removesuffix("?")
    if _PURCHASE.fullmatch(verb):
        return verb
    candidate = text + "?"
    return candidate if len(candidate) <= 200 and _QUESTION.fullmatch(candidate) else text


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
    # The brief now prioritizes activities between the first and last hours.
    # A previously sampled page cannot validate that selection, even with unchanged sources.
    selection = "brief-v3" if brief else "overview-v2"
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


@dataclass(frozen=True, order=True)
class Highlight:
    spoken_ms: int
    segment_id: int
    match: Match = field(compare=False)


class TopicHighlights:
    """Bounded selection across the whole day, shared by live queries and complete saved pages.

    Compare absolute speech windows because overlapping recordings need not arrive in
    chronological order. Keep only ids and anchors, never an unbounded list of quotations.
    """

    def __init__(self, limit: int, terms: list[str]) -> None:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("invalid highlight limit")
        self.limit = limit
        self.eligible = 0
        self._purchase = any(_PURCHASE.fullmatch(term) for term in terms)
        self._first: dict[str, Highlight] = {}
        self._last: dict[str, Highlight] = {}
        self._recent: list[tuple[bool, Highlight]] = []

    def consider(self, segment_id: int, spoken_ms: int, match: Match, text: str) -> None:
        self.eligible += 1
        entry = Highlight(spoken_ms, segment_id, match)
        group = match.kind if match.kind in {"context", "later_item", "later_unspecified"} else "direct"
        self._first[group] = min(self._first.get(group, entry), entry)
        self._last[group] = max(self._last.get(group, entry), entry)
        if self._purchase and group == "direct" and re.search(_OUTCOME, text):
            self._last["outcome"] = max(self._last.get("outcome", entry), entry)
        if self._purchase and group == "context" and _BARE_REPORT.fullmatch(normalize_for_search(text).strip()):
            # This may precede the plan or concern something else. Preserve the
            # context label rather than treating it as a linked follow-up.
            self._last["remark"] = max(self._last.get("remark", entry), entry)
        # Plain neighbors fill spare slots only after the actual matches.
        candidate = (group != "context", entry)
        if len(self._recent) < self.limit:
            heapq.heappush(self._recent, candidate)
        else:
            heapq.heappushpop(self._recent, candidate)

    def selected(self) -> list[Highlight]:
        # Keep the first direct evidence alongside the last named report. A bare
        # report must never push a named one out of the answer.
        priority = [
            self._last.get("later_item"),
            self._last.get("outcome"),
            self._first.get("direct") if "later_item" in self._last or "outcome" in self._last else None,
            self._last.get("direct"), self._first.get("direct"),
            self._first.get("later_item"), self._last.get("later_unspecified"),
            self._last.get("remark"),
        ]
        priority.extend(item for _, item in sorted(self._recent, reverse=True))
        distinct = dict.fromkeys(item for item in priority if item is not None)
        return sorted(list(distinct)[:self.limit])


class Matcher:
    def __init__(self, terms: list[str]) -> None:
        self.terms = [(term, _kana_variant(term)) for term in terms]
        self._subjects = {term for term in terms if not _PURCHASE.fullmatch(term)}
        self.track_plans = bool(self._subjects) and any(
            variant or _PURCHASE.fullmatch(term) or term.endswith("店") for term, variant in self.terms
        )
        self._plan_ends: dict[str, str] = {}
        self._first_end: str | None = None

    def note_plans(self, text: str, window_end: str) -> None:
        """Index only matching plans by item. Times are canonical UTC strings from the read projection."""
        if not self.track_plans or ("買" not in text and "購入" not in text):
            return
        if has_playback_cue(text) or _QUOTED.search(text):
            return
        for clause in _BREAKS.split(normalize_for_search(text)):
            plan = _PLAN_ITEM.search(clause.strip())
            if plan and not _OTHER_DAY.search(clause) and self.match(clause):
                item = plan["item"]
                # A single noun can be just the shop. With both shop and item,
                # a substring in another product must not start a follow-up chain.
                if len(self._subjects) > 1 and item not in self._subjects:
                    continue
                self._plan_ends[item] = min(self._plan_ends.get(item, window_end), window_end)
                self._first_end = min(self._first_end or window_end, window_end)

    def later_report(self, row: sqlite3.Row | dict[str, Any]) -> Match | None:
        """A later quote is a lead only. Never transfer the plan's speaker, shop or item to it."""
        text = row["text"]
        if not self._first_end or ("買" not in text and "購入" not in text):
            return None
        if has_playback_cue(text) or _QUOTED.search(text):
            return None
        start = (row["item"]["spoken_within"]["start"] if isinstance(row, dict)
                 else iso_from_ms(row["occurred_at_ms"] + row["chunk_start_ms"]))
        if not start or start < self._first_end:
            return None
        norm = normalize_for_search(text).strip()
        for clause in _BREAKS.split(norm):
            if _OTHER_DAY.search(clause):
                continue
            if action := _ITEM_REPORT.search(clause.strip()):
                end = self._plan_ends.get(action["item"])
                if end and start >= end:
                    return Match("later_item", action.group())
        if _BARE_REPORT.fullmatch(norm):
            return Match("later_unspecified", norm)
        return None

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
        selected = hit or matcher.later_report(row)
        if previous_hit and close and (not selected or selected.kind == "later_unspecified"):
            # Preserve the neighbor label for a bare remark, but do not discard
            # the stronger link of a report explicitly naming the planned item.
            selected = Match("context")
        emitted = selected is not None
        if selected:
            yield row, selected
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
        if matcher.track_plans:
            # Recordings can overlap. A later result may appear first in recording order.
            for source in sources:
                for row in queries.possible_shopping_plans(conn, source["id"], self.start_ms, self.end_ms):
                    end = iso_from_ms(row["window_end"])
                    if end is not None:
                        matcher.note_plans(row["text"], end)
        for source in sources:
            rows = queries.overlapping_segments(conn, source["id"], self.start_ms, self.end_ms)
            yield from with_context(self._within_day(rows), matcher)
