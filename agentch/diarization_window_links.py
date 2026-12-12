"""Conservative cluster matching between two adjacent diarization windows (v0.2 building block, not wired in).

Pure function for a *future* long-recording diarization path. Nothing in the worker, API,
MCP server or short-recording diarizer calls it; it adds no flag, config or model and changes
no default behaviour. It does not stitch more than two windows, assign speaker labels, task
owners or identities, and it never looks at PCM or transcript text.

Input: two :class:`WindowDiarization` values from the *same recording* whose turns the caller
has already converted from model output to original 16 kHz sample offsets. Cross-recording
matching is not supported; a required opaque ``scope`` string must match on both sides. Windows are half-open ``[start_sample, end_sample)`` ranges as produced by
:mod:`agentch.pcm_windows`; turns are half-open and must lie inside their window.

Evidence: only the shared interval ``[right.start, left.end)`` is analysed, with an exact
integer sweep over turn endpoints. Within that interval a cluster's *activity* is the union of
its turns (repeated or overlapping turns of the same cluster count once). Time counts as
*shared support* for a pair ``(a, b)`` only where exactly ``a`` is active on the left and
exactly ``b`` on the right. A pair is linked only if all of these hold:

* shared support >= :data:`MIN_SHARED_SAMPLES` (400 ms);
* shared support >= 80 % of ``a``'s left activity *and* >= 80 % of ``b``'s right activity;
* neither cluster has shared support with any other cluster (reciprocal uniqueness; a
  split, merge or any one-to-many evidence leaves every cluster involved unlinked);
* neither cluster is ever active in the shared interval while another cluster is active on
  the same side, or while two or more clusters are active on the opposite side
  (simultaneous speech is contested evidence, not support).

Everything else (silence, short, partial, quiet, contradictory, tied) stays unlinked. Links
are evidence that two window-local cluster numbers *may* be the same voice; they are not
identities. Malformed or over-limit input raises :class:`WindowLinkError` (fail closed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from agentch.diarization import MAX_DIARIZATION_TURNS, MAX_RAW_SPEAKER_INDEX, MAX_SPEAKER_LABELS
from agentch.pcm_windows import MAX_SOURCE_SAMPLES, MAX_WINDOW_SAMPLES, MAX_WINDOWS, SAMPLE_RATE

MAX_WINDOW_TURNS = MAX_DIARIZATION_TURNS  # 2000 per window
MAX_WINDOW_CLUSTERS = MAX_SPEAKER_LABELS  # 26 distinct cluster numbers per window
MAX_SCOPE_LENGTH = 128
MIN_SHARED_SAMPLES = SAMPLE_RATE * 400 // 1000  # 6400 samples = 400 ms
# Shared support must be >= NUM/DEN of each cluster's own activity in the shared interval.
MIN_SUPPORT_NUMERATOR = 4
MIN_SUPPORT_DENOMINATOR = 5


class WindowLinkError(ValueError):
    """Malformed, inconsistent or over-limit window metadata."""


def _int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise WindowLinkError(f"{name} must be an integer")
    return int(value)


@dataclass(frozen=True)
class WindowTurn:
    """One turn of window-local cluster ``cluster`` on the original sample timeline."""

    start_sample: int  # inclusive
    end_sample: int  # exclusive
    cluster: int  # window-local, anonymous; carries no identity across windows

    def __post_init__(self) -> None:
        start = _int("turn start_sample", self.start_sample)
        end = _int("turn end_sample", self.end_sample)
        cluster = _int("turn cluster", self.cluster)
        if not 0 <= start < end <= MAX_SOURCE_SAMPLES:
            raise WindowLinkError("turn must be a non-empty span on the recording timeline")
        if not 0 <= cluster <= MAX_RAW_SPEAKER_INDEX:
            raise WindowLinkError("turn cluster is out of range")
        object.__setattr__(self, "start_sample", start)
        object.__setattr__(self, "end_sample", end)
        object.__setattr__(self, "cluster", cluster)


@dataclass(frozen=True)
class WindowDiarization:
    """Diarization metadata of one window (no PCM). ``turns`` is copied into a tuple."""

    index: int
    start_sample: int
    end_sample: int
    turns: tuple[WindowTurn, ...]
    scope: str  # opaque same-recording guard, never interpreted

    def __post_init__(self) -> None:
        index = _int("window index", self.index)
        start = _int("window start_sample", self.start_sample)
        end = _int("window end_sample", self.end_sample)
        if not 0 <= index < MAX_WINDOWS:
            raise WindowLinkError("window index is out of range")
        if not 0 <= start < end <= MAX_SOURCE_SAMPLES or end - start > MAX_WINDOW_SAMPLES:
            raise WindowLinkError("window range is empty, negative or too long")
        if not isinstance(self.scope, str) or not 0 < len(self.scope) <= MAX_SCOPE_LENGTH:
            raise WindowLinkError("scope must be a short non-empty string")
        if not isinstance(self.turns, (tuple, list)):
            raise WindowLinkError("turns must be a tuple or list")
        if len(self.turns) > MAX_WINDOW_TURNS:
            raise WindowLinkError(f"more than {MAX_WINDOW_TURNS} turns in one window")
        clusters: set[int] = set()
        for turn in self.turns:
            if not isinstance(turn, WindowTurn):
                raise WindowLinkError("turns must be WindowTurn values")
            if turn.start_sample < start or turn.end_sample > end:
                raise WindowLinkError("turn lies outside its window")
            clusters.add(turn.cluster)
        if len(clusters) > MAX_WINDOW_CLUSTERS:
            raise WindowLinkError(f"more than {MAX_WINDOW_CLUSTERS} clusters in one window")
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "start_sample", start)
        object.__setattr__(self, "end_sample", end)
        object.__setattr__(self, "turns", tuple(self.turns))


@dataclass(frozen=True)
class ClusterLink:
    left_cluster: int
    right_cluster: int
    shared_samples: int  # time where exactly these two were the only active clusters
    left_active_samples: int  # left cluster's union activity in the shared interval
    right_active_samples: int


@dataclass(frozen=True)
class AdjacentWindowLinks:
    left_index: int
    right_index: int
    overlap_start_sample: int
    overlap_end_sample: int  # == start when the windows do not overlap
    links: tuple[ClusterLink, ...]  # sorted by left_cluster; empty when nothing is clear


def link_adjacent_windows(left: WindowDiarization, right: WindowDiarization) -> AdjacentWindowLinks:
    """Conservatively matches clusters of two directly adjacent windows; see the module docstring."""
    if not isinstance(left, WindowDiarization) or not isinstance(right, WindowDiarization):
        raise WindowLinkError("windows must be WindowDiarization values")
    if left.scope != right.scope:
        raise WindowLinkError("windows belong to different scopes")
    if right.index != left.index + 1:
        raise WindowLinkError("windows are not direct neighbours")
    if not (left.start_sample < right.start_sample and left.end_sample < right.end_sample):
        raise WindowLinkError("right window must start and end after the left window")

    start = right.start_sample
    end = left.end_sample
    if start > end:
        raise WindowLinkError("gap between adjacent windows")
    if (end - start) * 2 > left.end_sample - left.start_sample:
        raise WindowLinkError("overlap exceeds half the left window")
    empty = AdjacentWindowLinks(left.index, right.index, start, end, ())
    if end == start:
        return empty

    # Per position, per side: cluster -> net change in active-turn count.
    deltas: dict[int, tuple[dict[int, int], dict[int, int]]] = {}
    for side, window in ((0, left), (1, right)):
        for turn in window.turns:
            s, e = max(turn.start_sample, start), min(turn.end_sample, end)
            if e <= s:
                continue
            for pos, step in ((s, 1), (e, -1)):
                side_delta = deltas.setdefault(pos, ({}, {}))[side]
                side_delta[turn.cluster] = side_delta.get(turn.cluster, 0) + step
    if not deltas:
        return empty

    counts: tuple[dict[int, int], dict[int, int]] = ({}, {})
    activity: tuple[dict[int, int], dict[int, int]] = ({}, {})
    contested: tuple[set[int], set[int]] = (set(), set())
    shared: dict[tuple[int, int], int] = {}
    positions = sorted(deltas)
    for pos, nxt in zip(positions, positions[1:] + [end]):
        for side in (0, 1):
            for cluster, step in deltas[pos][side].items():
                value = counts[side].get(cluster, 0) + step
                if value:
                    counts[side][cluster] = value
                else:
                    counts[side].pop(cluster, None)
        length = nxt - pos
        if length <= 0:
            continue
        active = (sorted(counts[0]), sorted(counts[1]))
        for side in (0, 1):
            for cluster in active[side]:
                activity[side][cluster] = activity[side].get(cluster, 0) + length
        if len(active[0]) == 1 and len(active[1]) == 1:
            pair = (active[0][0], active[1][0])
            shared[pair] = shared.get(pair, 0) + length
        elif len(active[0]) > 1 or len(active[1]) > 1:
            contested[0].update(active[0])
            contested[1].update(active[1])

    degree: tuple[dict[int, int], dict[int, int]] = ({}, {})
    for a, b in shared:
        degree[0][a] = degree[0].get(a, 0) + 1
        degree[1][b] = degree[1].get(b, 0) + 1
    links = []
    for (a, b), support in sorted(shared.items()):
        left_active, right_active = activity[0][a], activity[1][b]
        if (
            support >= MIN_SHARED_SAMPLES
            and support * MIN_SUPPORT_DENOMINATOR >= left_active * MIN_SUPPORT_NUMERATOR
            and support * MIN_SUPPORT_DENOMINATOR >= right_active * MIN_SUPPORT_NUMERATOR
            and degree[0][a] == 1
            and degree[1][b] == 1
            and a not in contested[0]
            and b not in contested[1]
        ):
            links.append(ClusterLink(a, b, support, left_active, right_active))
    return AdjacentWindowLinks(left.index, right.index, start, end, tuple(links))
