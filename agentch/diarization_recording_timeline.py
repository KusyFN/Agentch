"""Recording-local anonymous speaker timeline preview (v0.2 evaluation building block, not wired in).

Offline only. Nothing in the worker, API, MCP server, DB, transcript, notification or
identity code calls this module; it adds no flag or default. It is used by the offline
evaluation harness (:mod:`agentch.diarization_window_eval`), which prints counters only.

Input: the :class:`WindowDiarization` values of ONE recording, fed in order through
:class:`RecordingTimelineBuilder`. Window links come from the unchanged
:func:`agentch.diarization_window_links.link_adjacent_windows` (called exactly once per
adjacent pair, by the builder).

Assumptions / rules (fail closed with :class:`TimelineError` otherwise):

* All windows share one opaque ``scope``; the first has index 0 and starts at sample 0;
  indices are consecutive; every window starts and ends after its predecessor, starts at or
  before its predecessor's end (no gap) and at or after the end of the window two back (no
  sample covered by three windows). Skipped windows, gaps and mixed recordings are errors,
  never joined.
* Chains: a node is ``(window index, window-local cluster)``. Nodes are connected only by a
  confirmed :class:`ClusterLink` between directly adjacent windows. A link naming a cluster
  that is not active in the shared interval, or two links sharing a cluster on one side
  (same-window collision / contradicting association), raises.
* A node with no confirmed link in either direction is ``unknown``: a cluster integer is
  never trusted on its own, not even inside its own window. Each connected chain with >= 2
  nodes becomes one anonymous candidate. Two candidates are NOT a claim of two different
  people (a voice can break into several chains at silence, ambiguity or a missed link), and
  one candidate is not an identity: it is only "the conservative link rule never saw a
  contradiction". No names, embeddings or audio are kept.
* Ownership: each original half-open sample is labelled exactly once. Window ``i`` owns
  ``[first_new_i, end_i)`` where ``first_new_0 = start_0`` and ``first_new_i = end_{i-1}``,
  so each window owns its overlap with the next window.
* Labels per owned sample outside an overlap: no detected turn -> ``silence``; two or more
  clusters active in the owning window -> ``unknown`` (overlap). Inside the shared interval both
  windows must agree: both silent -> ``silence``; exactly one cluster each and that pair is a
  confirmed link -> its candidate; anything else (one side silent, unlinked pair, multiple
  clusters on either side) -> ``unknown`` (disagreement). Outside it: a single active
  cluster -> its candidate, or ``unknown`` if the node is unlinked.

Complexity: every window's turns are swept once for labelling and once as the right side of
an overlap (O(T log T) per window); there is no whole-recording scan and no dense per-sample
array. Memory holds the metadata of at most two windows plus the bounded segment list.

Candidate IDs (``candidate-1``, ``candidate-2``, ...) are assigned in timeline order of their
first node (ties by cluster number) and are only meaningful inside one preview object.

Next integration gap: nothing maps candidates to transcript segments, task owners or
persistent speakers; doing so needs a reviewed product decision, real-recording evaluation
and a consent/identity design. This module deliberately stops at anonymous metadata.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from agentch.diarization_window_links import (
    MAX_WINDOW_CLUSTERS,
    MAX_WINDOW_TURNS,
    AdjacentWindowLinks,
    ClusterLink,
    WindowDiarization,
    WindowTurn,
    link_adjacent_windows,
)

# Small preview ceilings (the evaluation harness allows at most 180 windows).
MAX_TIMELINE_WINDOWS = 180
MAX_TIMELINE_SEGMENTS = 50_000
MAX_TIMELINE_CANDIDATES = MAX_TIMELINE_WINDOWS * MAX_WINDOW_CLUSTERS

SILENCE = "silence"
CANDIDATE = "candidate"
UNKNOWN = "unknown"


class TimelineError(ValueError):
    """Malformed, mixed-recording, contradictory or over-limit timeline input."""


@dataclass(frozen=True)
class TimelineSegment:
    start_sample: int  # inclusive, original 16 kHz timeline
    end_sample: int  # exclusive
    kind: str  # silence, candidate or unknown
    candidate: str | None  # preview-local ID, only for kind == candidate


@dataclass(frozen=True)
class RecordingTimeline:
    start_sample: int
    end_sample: int
    segments: tuple[TimelineSegment, ...]
    candidate_count: int
    linked_nodes: int  # (window, cluster) nodes that belong to a candidate chain
    unlinked_nodes: int  # nodes that stayed unknown
    silence_samples: int
    candidate_samples: int
    unknown_unlinked_samples: int  # single active cluster without any confirmed link
    unknown_overlap_samples: int  # several clusters active in the owning window
    unknown_disagreement_samples: int  # shared interval where the two windows do not agree

    @property
    def unknown_samples(self) -> int:
        return self.unknown_unlinked_samples + self.unknown_overlap_samples + self.unknown_disagreement_samples


def _validate_links(left: WindowDiarization, right: WindowDiarization, result: AdjacentWindowLinks) -> dict[int, int]:
    if not isinstance(result, AdjacentWindowLinks):
        raise TimelineError("link result has the wrong type")
    if (result.left_index, result.right_index) != (left.index, right.index):
        raise TimelineError("link result belongs to other windows")
    start, end = right.start_sample, left.end_sample
    if (result.overlap_start_sample, result.overlap_end_sample) != (start, end):
        raise TimelineError("link result has a different shared interval")
    left_active = {t.cluster for t in left.turns if t.start_sample < end and t.end_sample > start}
    right_active = {t.cluster for t in right.turns if t.start_sample < end and t.end_sample > start}
    forward: dict[int, int] = {}
    seen_right: set[int] = set()
    if not isinstance(result.links, tuple) or len(result.links) > MAX_WINDOW_CLUSTERS:
        raise TimelineError("invalid cluster link collection")
    for link in result.links:
        if not isinstance(link, ClusterLink):
            raise TimelineError("link has the wrong type")
        a, b = link.left_cluster, link.right_cluster
        if a not in left_active or b not in right_active:
            raise TimelineError("link names a cluster that is not active in the shared interval")
        if a in forward or b in seen_right:
            raise TimelineError("contradicting association: a cluster is linked twice")
        forward[a] = b
        seen_right.add(b)
    return forward


class RecordingTimelineBuilder:
    """Streams one recording's windows; call :meth:`add` per window, then :meth:`finish`."""

    def __init__(self) -> None:
        self._scope: str | None = None
        self._pending: WindowDiarization | None = None
        self._owned_start = 0
        self._before_end: int | None = None  # end of the window before ``_pending``
        self._incoming: dict[int, str] = {}  # pending cluster -> candidate via its left link
        self._windows = 0
        self._next_id = 0
        self._segments: list[list[object]] = []  # [start, end, kind, candidate]
        self._counts = {SILENCE: 0, CANDIDATE: 0, "unlinked": 0, "overlap": 0, "disagreement": 0}
        self._linked_nodes = 0
        self._unlinked_nodes = 0
        self._finished = False
        self._failed = False

    def add(self, window: WindowDiarization) -> AdjacentWindowLinks | None:
        """Adds a window; any add failure permanently invalidates the provisional result."""
        if self._failed:
            raise TimelineError("builder failed; discard the entire preview")
        try:
            return self._add(window)
        except BaseException:
            self._failed = True
            raise

    def _add(self, window: WindowDiarization) -> AdjacentWindowLinks | None:
        if self._finished:
            raise TimelineError("builder already finished")
        if not isinstance(window, WindowDiarization):
            raise TimelineError("windows must be WindowDiarization values")
        if self._windows >= MAX_TIMELINE_WINDOWS:
            raise TimelineError(f"more than {MAX_TIMELINE_WINDOWS} windows")
        if len(window.turns) > MAX_WINDOW_TURNS:  # already enforced upstream; re-checked here
            raise TimelineError("too many turns in one window")
        prev = self._pending
        if prev is None:
            if window.index != 0 or window.start_sample != 0:
                raise TimelineError("first window must have index 0 and start at sample 0")
            self._scope = window.scope
            self._pending = window
            self._owned_start = window.start_sample
            self._windows = 1
            return None
        if window.scope != self._scope:
            raise TimelineError("windows belong to different recordings")
        if window.index != prev.index + 1:
            raise TimelineError("windows are not consecutive (skipped or reordered)")
        if not (prev.start_sample < window.start_sample <= prev.end_sample < window.end_sample):
            raise TimelineError("window geometry is not contiguous and increasing")
        if self._before_end is not None and window.start_sample < self._before_end:
            raise TimelineError("a sample is covered by more than two windows")
        try:
            links = link_adjacent_windows(prev, window)
        except ValueError as exc:
            raise TimelineError(f"adjacent windows rejected: {exc}") from None
        forward = _validate_links(prev, window, links)
        chain = self._chain_map(prev, forward)
        self._label(prev, chain, window, forward)
        self._incoming = {forward[a]: chain[a] for a in forward}
        self._before_end = prev.end_sample
        self._owned_start = prev.end_sample
        self._pending = window
        self._windows += 1
        return links

    def finish(self) -> RecordingTimeline:
        if self._failed:
            raise TimelineError("builder failed; discard the entire preview")
        if self._finished:
            raise TimelineError("builder already finished")
        if self._pending is None:
            raise TimelineError("no windows")
        self._finished = True
        last = self._pending
        self._label(last, self._chain_map(last, {}), None, {})
        segments = tuple(TimelineSegment(s, e, k, c) for s, e, k, c in self._segments)  # type: ignore[arg-type]
        end = 0
        totals = {SILENCE: 0, CANDIDATE: 0, UNKNOWN: 0}
        for segment in segments:
            if segment.start_sample != end or segment.end_sample <= end:
                raise TimelineError("timeline segments are not contiguous")
            totals[segment.kind] += segment.end_sample - end
            end = segment.end_sample
        unknown = sum(self._counts[key] for key in ("unlinked", "overlap", "disagreement"))
        if end != last.end_sample or totals != {
            SILENCE: self._counts[SILENCE], CANDIDATE: self._counts[CANDIDATE], UNKNOWN: unknown,
        }:
            raise TimelineError("timeline coverage does not match the source or counters")
        return RecordingTimeline(
            0, last.end_sample, segments, self._next_id, self._linked_nodes, self._unlinked_nodes,
            self._counts[SILENCE], self._counts[CANDIDATE], self._counts["unlinked"], self._counts["overlap"],
            self._counts["disagreement"],
        )

    # --- internals ---------------------------------------------------------------------------

    def _chain_map(self, window: WindowDiarization, forward: dict[int, int]) -> dict[int, str]:
        clusters = sorted({t.cluster for t in window.turns})
        chain: dict[int, str] = {}
        for cluster in clusters:
            if cluster in self._incoming:
                chain[cluster] = self._incoming[cluster]
            elif cluster in forward:
                if self._next_id >= MAX_TIMELINE_CANDIDATES:
                    raise TimelineError("too many candidates")
                self._next_id += 1
                chain[cluster] = f"candidate-{self._next_id}"
        if set(self._incoming) - set(clusters):
            raise TimelineError("incoming link names a cluster missing from its window")
        self._linked_nodes += len(chain)
        self._unlinked_nodes += len(clusters) - len(chain)
        return chain

    def _label(
        self,
        window: WindowDiarization,
        chain: dict[int, str],
        nxt: WindowDiarization | None,
        forward: dict[int, int],
    ) -> None:
        start, end = self._owned_start, window.end_sample
        shared = nxt.start_sample if nxt is not None else end
        deltas: dict[int, tuple[dict[int, int], dict[int, int]]] = {start: ({}, {}), shared: ({}, {})}
        sources: list[tuple[int, Sequence[WindowTurn], int]] = [(0, window.turns, start)]
        if nxt is not None:
            sources.append((1, nxt.turns, shared))
        for side, turns, low in sources:
            for turn in turns:
                s, e = max(turn.start_sample, low), min(turn.end_sample, end)
                if e <= s:
                    continue
                for pos, step in ((s, 1), (e, -1)):
                    d = deltas.setdefault(pos, ({}, {}))[side]
                    d[turn.cluster] = d.get(turn.cluster, 0) + step
        counts: tuple[dict[int, int], dict[int, int]] = ({}, {})
        positions = sorted(p for p in deltas if p < end)
        for pos, stop in zip(positions, positions[1:] + [end]):
            for side in (0, 1):
                for cluster, step in deltas[pos][side].items():
                    value = counts[side].get(cluster, 0) + step
                    if value:
                        counts[side][cluster] = value
                    else:
                        counts[side].pop(cluster, None)
            if stop <= pos:
                continue
            left, right = list(counts[0]), list(counts[1])
            candidate = None
            if pos >= shared:
                if not left and not right:
                    kind, reason = SILENCE, SILENCE
                elif len(left) == 1 and len(right) == 1 and forward.get(left[0]) == right[0]:
                    kind, reason, candidate = CANDIDATE, CANDIDATE, chain[left[0]]
                else:
                    kind, reason = UNKNOWN, "disagreement"
            elif not left:
                kind, reason = SILENCE, SILENCE
            elif len(left) > 1:
                kind, reason = UNKNOWN, "overlap"
            elif left[0] in chain:
                kind, reason, candidate = CANDIDATE, CANDIDATE, chain[left[0]]
            else:
                kind, reason = UNKNOWN, "unlinked"
            self._counts[reason] += stop - pos
            self._append(pos, stop, kind, candidate)

    def _append(self, start: int, end: int, kind: str, candidate: str | None) -> None:
        last = self._segments[-1] if self._segments else None
        if last is not None and last[1] == start and last[2] == kind and last[3] == candidate:
            last[1] = end
            return
        if len(self._segments) >= MAX_TIMELINE_SEGMENTS:
            raise TimelineError(f"more than {MAX_TIMELINE_SEGMENTS} timeline segments")
        self._segments.append([start, end, kind, candidate])


def build_recording_timeline(windows: Sequence[WindowDiarization]) -> RecordingTimeline:
    """Convenience wrapper over :class:`RecordingTimelineBuilder` for an in-memory sequence."""
    if not isinstance(windows, (list, tuple)):
        raise TimelineError("windows must be a list or tuple")
    if len(windows) > MAX_TIMELINE_WINDOWS:
        raise TimelineError(f"more than {MAX_TIMELINE_WINDOWS} windows")
    builder = RecordingTimelineBuilder()
    for window in windows:
        builder.add(window)
    return builder.finish()
