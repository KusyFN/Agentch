"""Bounded extractive overviews. Rank evidence for reading, never infer an action or its owner."""

from __future__ import annotations

import heapq
import re
import sqlite3
from dataclasses import dataclass, field

from agentch import queries
from agentch.task_extraction import has_playback_cue

_HOUR_MS = 60 * 60 * 1000
# These are snippet anchors only. Preserve negative and quoted statements with the same priority.
_ACTIVITY = re.compile(
    r"買[いうっわえ]|購入|決め|決定|提出|行っ|行きま|届[いけ]|送[っりれ]|完了|終[わえ]|"
    r"確かめ|打ち合わせ|相談|作成|予約|連絡|締め?切|期限|中止|取り?消|変更|できなかった"
)


@dataclass(frozen=True, order=True)
class _Choice:
    # Higher values win inside an hour. Absolute times make overlapping recordings comparable.
    priority: tuple[bool, bool, bool]
    spoken_ms: int
    segment_id: int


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
        priority = (not has_playback_cue(text), bool(_ACTIVITY.search(text)), is_self)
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
            if left == 1:
                chosen.append(queues[-1].pop())
            elif left > 1:
                for step in range(left):
                    index = round(step * (len(queues) - 1) / (left - 1))
                    chosen.append(queues[index].pop())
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
