"""Bounded extractive overviews. Rank evidence for reading, never infer an action or its owner."""

from __future__ import annotations

import heapq
import re
import sqlite3
from dataclasses import dataclass, field
from typing import NamedTuple

from agentch import queries
from agentch.task_extraction import has_playback_cue

_HOUR_MS = 60 * 60 * 1000
_DECISION_CUE = re.compile(r"決め|決ま|決定|確定|変更|合意|採用|保留|見送|中止|延期|取り?消")
# These are snippet anchors only. Preserve negative and quoted statements with the same priority.
_ACTIVITY = re.compile(
    r"買[いうっわえ]|購入|決め|決定|提出|行っ|行きま|届[いけ]|送[っりれ]|完了|終[わえ]|"
    r"確かめ|打ち合わせ|相談|作成|予約|連絡|締め?切|期限|中止|取り?消|変更|できなかった"
)


class _Priority(NamedTuple):
    no_playback_cue: bool
    activity: bool
    is_self: bool


@dataclass(frozen=True, order=True)
class _Choice:
    # Higher values win inside an hour. Absolute times make overlapping recordings comparable.
    priority: _Priority
    spoken_ms: int
    segment_id: int


def _spread(hours: list[_Choice], limit: int) -> list[_Choice]:
    if limit == 1:
        return hours[-1:]
    return [hours[round(i * (len(hours) - 1) / (limit - 1))] for i in range(limit)]


def _partial_round(hours: list[_Choice], limit: int) -> list[_Choice]:
    """Reserve the edges of the day. Fill the middle by relevance, spacing ties across hours."""
    ordinary = [hour for hour in hours if hour.priority.no_playback_cue]
    if len(ordinary) < limit:
        playback = [hour for hour in hours if not hour.priority.no_playback_cue]
        return ordinary + _spread(playback, limit - len(ordinary))
    if limit <= 2 or len({hour.priority for hour in ordinary}) == 1:
        return _spread(ordinary, limit)

    middle = ordinary[1:-1]
    slots = limit - 2
    cutoff = sorted((hour.priority for hour in middle), reverse=True)[slots - 1]
    stronger = [hour for hour in middle if hour.priority > cutoff]
    tied = [hour for hour in middle if hour.priority == cutoff]
    return [ordinary[0], *stronger, *_spread(tied, slots - len(stronger)), ordinary[-1]]


@dataclass
class DayBrief:
    """Keep at most 24 × limit small keys, then load only the chosen rows in the same snapshot."""

    start_ms: int
    limit: int
    eligible: int = field(init=False, default=0)
    _hours: dict[int, list[_Choice]] = field(init=False, default_factory=dict)

    def consider(self, row: sqlite3.Row) -> None:
        spoken_ms = row["occurred_at_ms"] + row["chunk_start_ms"]
        self.consider_quote(row["segment_id"], spoken_ms, row["text"], is_self=bool(row["speaker_is_self"]))

    def consider_quote(self, segment_id: int, spoken_ms: int, text: str, *, is_self: bool) -> None:
        """Use the same hourly selection for a shorter display of already validated excerpts."""
        hour = (spoken_ms - self.start_ms) // _HOUR_MS
        self.eligible += 1
        choices = self._hours.setdefault(hour, [])
        priority = _Priority(not has_playback_cue(text), bool(_ACTIVITY.search(text)), is_self)
        choice = _Choice(priority, spoken_ms, segment_id)
        if len(choices) < self.limit:
            heapq.heappush(choices, choice)
        else:
            heapq.heappushpop(choices, choice)

    def selected_ids(self) -> list[int]:
        """One slot per active hour per round. Spread a partial round across the remaining hours."""
        queues = [sorted(self._hours[hour]) for hour in sorted(self._hours)]
        chosen = []
        while queues and len(chosen) < self.limit:
            left = self.limit - len(chosen)
            if left >= len(queues):
                chosen.extend(queue.pop() for queue in queues)
                queues = [queue for queue in queues if queue]
                continue
            chosen.extend(_partial_round([queue[-1] for queue in queues], left))
            break
        return [c.segment_id for c in sorted(chosen, key=lambda c: (c.spoken_ms, c.segment_id))]

    def excerpts(self, conn: sqlite3.Connection) -> list[tuple[sqlite3.Row, str]]:
        chosen = self.selected_ids()
        rows = queries.selected_segments(conn, chosen)
        excerpts = []
        for segment_id in chosen:
            row = rows[segment_id]
            cue = _ACTIVITY.search(row["text"])
            excerpts.append((row, cue.group() if cue else ""))
        return excerpts


@dataclass
class ConversationBrief:
    """One recording in source order. Keep bounded keys for each recording-local slot.

    Unattributed turns share a selection bucket only. They are never reported as
    one speaker and chunk-local ordinals are not identities across chunks.
    """

    limit: int
    eligible: int = field(init=False, default=0)
    _first: dict[str | None, tuple[int, int]] = field(init=False, default_factory=dict)
    _last: dict[str | None, tuple[int, int]] = field(init=False, default_factory=dict)
    _decision: dict[str | None, tuple[int, int]] = field(init=False, default_factory=dict)
    _activity: dict[str | None, tuple[int, int]] = field(init=False, default_factory=dict)
    _stride: int = field(init=False, default=1)
    _spread: list[tuple[int, int]] = field(init=False, default_factory=list)

    def consider(self, segment_id: int, label: str | None, text: str) -> None:
        if label is not None and not re.fullmatch("[A-Z]", label):
            raise ValueError("invalid recording speaker label")
        position = (self.eligible, segment_id)
        self._first.setdefault(label, position)
        self._last[label] = position
        if not has_playback_cue(text):
            # Keep the latest discussion of a decision (including deferrals or
            # negations) even if the same person closes with a routine sign-off.
            if _DECISION_CUE.search(text):
                self._decision[label] = position
            elif _ACTIVITY.search(text):
                self._activity[label] = position
        # Keep uniformly spaced fallback positions without knowing the number of
        # turns in advance. Never retain the full text or every id of a long day.
        if self.eligible % self._stride == 0:
            self._spread.append(position)
            if len(self._spread) > 2 * self.limit:
                self._spread = self._spread[::2]
                self._stride *= 2
        self.eligible += 1

    def selected_ids(self) -> list[int]:
        # Give each slot a turn before selecting another turn from a frequent
        # speaker. Favor the closing turns if there are more slots than places.
        ranked = sorted(self._last.values(), reverse=True)
        if self._first:
            ranked.append(min(self._first.values()))
        ranked.extend(sorted(self._decision.values(), reverse=True))
        ranked.extend(self._first.values())
        ranked.extend(sorted(self._activity.values(), reverse=True))
        chosen = set(list(dict.fromkeys(ranked))[:self.limit])
        rest = [p for p in self._spread if p not in chosen]
        left = min(len(rest), self.limit - len(chosen))
        if left == 1:
            chosen.add(rest[len(rest) // 2])
        elif left > 1:
            for i in range(left):
                chosen.add(rest[round(i * (len(rest) - 1) / (left - 1))])
        return [sid for _, sid in sorted(chosen)]
