"""Offline, synthetic tests for adjacent-window cluster matching (agentch/diarization_window_links.py).

All turns are hand-made synthetic metadata in original 16 kHz sample units. No audio, model,
transcript text, database or network. Results say nothing about real diarization quality.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from agentch.diarization_window_links import (
    MAX_WINDOW_CLUSTERS,
    MAX_WINDOW_TURNS,
    MIN_SHARED_SAMPLES,
    ClusterLink,
    WindowDiarization,
    WindowLinkError,
    WindowTurn,
    link_adjacent_windows,
)
from agentch.pcm_windows import MAX_WINDOW_SAMPLES, MAX_WINDOWS

MS = 16  # samples per millisecond at 16 kHz
# Default-shaped neighbours: 60 s windows, 4 s overlap -> shared interval [56 s, 60 s).
L_START, L_END = 0, 60_000 * MS
R_START, R_END = 56_000 * MS, 116_000 * MS


def t(start_ms: int, end_ms: int, cluster: int) -> WindowTurn:
    return WindowTurn(start_ms * MS, end_ms * MS, cluster)


def left(*turns: WindowTurn, index: int = 0, scope: str = "fixture-recording") -> WindowDiarization:
    return WindowDiarization(index, L_START, L_END, tuple(turns), scope)


def right(*turns: WindowTurn, index: int = 1, end: int = R_END, scope: str = "fixture-recording") -> WindowDiarization:
    return WindowDiarization(index, R_START, end, tuple(turns), scope)


def pairs(result) -> list[tuple[int, int]]:
    return [(link.left_cluster, link.right_cluster) for link in result.links]


def test_clean_single_speaker_links_with_exact_support():
    result = link_adjacent_windows(left(t(50_000, 60_000, 0)), right(t(56_000, 62_000, 0)))
    assert (result.overlap_start_sample, result.overlap_end_sample) == (R_START, L_END)
    assert result.links == (ClusterLink(0, 0, 4_000 * MS, 4_000 * MS, 4_000 * MS),)


def test_label_permutation_is_irrelevant():
    # Two sequential speakers; the right window numbers them the other way round.
    lw = left(t(56_000, 58_000, 0), t(58_000, 60_000, 1))
    rw = right(t(56_000, 58_000, 7), t(58_000, 60_000, 3))
    assert pairs(link_adjacent_windows(lw, rw)) == [(0, 7), (1, 3)]
    # Renumbering the left side permutes the output the same way, nothing else changes.
    lw2 = left(t(56_000, 58_000, 5), t(58_000, 60_000, 2))
    assert pairs(link_adjacent_windows(lw2, rw)) == [(2, 3), (5, 7)]


def test_split_on_one_side_leaves_all_involved_unlinked():
    # Left hears one cluster, right splits the same time into two -> one-to-many.
    lw = left(t(56_000, 60_000, 0))
    rw = right(t(56_000, 58_000, 0), t(58_000, 60_000, 1))
    assert link_adjacent_windows(lw, rw).links == ()


def test_merge_on_one_side_leaves_all_involved_unlinked():
    lw = left(t(56_000, 58_000, 0), t(58_000, 60_000, 1))
    rw = right(t(56_000, 60_000, 4))
    assert link_adjacent_windows(lw, rw).links == ()


def test_merge_does_not_block_an_unrelated_clean_pair():
    lw = left(t(56_000, 57_000, 0), t(57_000, 58_000, 1), t(58_000, 60_000, 2))
    rw = right(t(56_000, 58_000, 4), t(58_000, 60_000, 5))
    assert pairs(link_adjacent_windows(lw, rw)) == [(2, 5)]


def test_short_contradiction_blocks_even_dominant_pair():
    # 3.8 s agree, 0.2 s of the left cluster paired with a different right cluster.
    lw = left(t(56_000, 60_000, 0))
    rw = right(t(56_000, 59_800, 1), t(59_800, 60_000, 2))
    assert link_adjacent_windows(lw, rw).links == ()


def test_simultaneous_speech_contests_every_active_cluster():
    # Long clean agreement for 0/0, but a brief overlap where cluster 1 also speaks on the left.
    lw = left(t(56_000, 60_000, 0), t(59_000, 59_100, 1))
    rw = right(t(56_000, 60_000, 0))
    assert link_adjacent_windows(lw, rw).links == ()
    # Simultaneous speech on the right side only is equally contested.
    rw2 = right(t(56_000, 60_000, 0), t(57_000, 57_050, 3))
    assert link_adjacent_windows(left(t(56_000, 60_000, 0)), rw2).links == ()


def test_equal_boundaries_do_not_create_overlap_or_contest():
    # Half-open turns that touch at 58 s are sequential, not simultaneous.
    lw = left(t(55_000, 58_000, 0), t(58_000, 60_000, 1))
    rw = right(t(56_000, 58_000, 2), t(58_000, 62_000, 3))
    assert pairs(link_adjacent_windows(lw, rw)) == [(0, 2), (1, 3)]


def test_turns_touching_overlap_edges_contribute_nothing():
    lw = left(t(50_000, 56_000, 0))  # ends exactly where the right window starts
    rw = right(t(60_000, 70_000, 0))  # starts exactly where the left window ends
    result = link_adjacent_windows(lw, rw)
    assert result.links == ()


def test_repeated_same_cluster_turns_are_unioned_not_double_counted():
    lw = left(t(56_000, 60_000, 0), t(56_000, 60_000, 0), t(57_000, 59_000, 0))
    rw = right(t(56_000, 58_500, 1), t(57_500, 60_000, 1))
    (link,) = link_adjacent_windows(lw, rw).links
    assert (link.shared_samples, link.left_active_samples, link.right_active_samples) == (
        4_000 * MS, 4_000 * MS, 4_000 * MS)


def test_silence_and_one_sided_speech_produce_no_link():
    assert link_adjacent_windows(left(), right()).links == ()
    assert link_adjacent_windows(left(t(56_000, 60_000, 0)), right()).links == ()
    assert link_adjacent_windows(left(), right(t(56_000, 60_000, 0))).links == ()


def test_too_short_shared_support_stays_unlinked():
    just_below = MIN_SHARED_SAMPLES - 1
    lw = WindowDiarization(0, L_START, L_END, (WindowTurn(R_START, R_START + just_below, 0),), scope="fixture-recording")
    rw = WindowDiarization(1, R_START, R_END, (WindowTurn(R_START, R_START + just_below, 0),), scope="fixture-recording")
    assert link_adjacent_windows(lw, rw).links == ()
    lw = WindowDiarization(0, L_START, L_END, (WindowTurn(R_START, R_START + MIN_SHARED_SAMPLES, 0),), scope="fixture-recording")
    rw = WindowDiarization(1, R_START, R_END, (WindowTurn(R_START, R_START + MIN_SHARED_SAMPLES, 0),), scope="fixture-recording")
    assert len(link_adjacent_windows(lw, rw).links) == 1


def test_missing_complement_and_time_drift_fail_the_80_percent_rule():
    # Right window only heard half of what the left cluster said there (quiet/missed).
    lw = left(t(56_000, 60_000, 0))
    assert link_adjacent_windows(lw, right(t(58_000, 60_000, 0))).links == ()
    # Drift: both see 2.5 s turns, shifted by 1 s -> 1.5 s shared of 2.5 s each (60 %).
    lw = left(t(56_000, 58_500, 0))
    assert link_adjacent_windows(lw, right(t(57_000, 59_500, 0))).links == ()


def test_eighty_percent_boundary_is_exact_integer_arithmetic():
    # Left active 10000 samples; shared exactly 8000 -> 80 % passes, 7999 fails.
    base = R_START
    for shared, expected in ((4000 * 2, 1), (4000 * 2 - 1, 0)):
        lw = WindowDiarization(0, L_START, L_END, (WindowTurn(base, base + 10_000, 0),), scope="fixture-recording")
        rw = WindowDiarization(1, R_START, R_END, (WindowTurn(base, base + shared, 0),), scope="fixture-recording")
        assert len(link_adjacent_windows(lw, rw).links) == expected


def test_tie_between_two_candidates_stays_unlinked():
    lw = left(t(56_000, 60_000, 0))
    rw = right(t(56_000, 58_000, 1), t(58_000, 60_000, 2))
    assert link_adjacent_windows(lw, rw).links == ()


def test_shorter_tail_window_is_supported():
    tail_end = 61_000 * MS  # tail with 1 s of new audio
    result = link_adjacent_windows(left(t(56_000, 60_000, 0)), right(t(56_000, 61_000, 0), end=tail_end))
    assert pairs(result) == [(0, 0)]


def test_gap_between_adjacent_indices_is_rejected():
    lw = left(t(50_000, 60_000, 0))
    rw = WindowDiarization(1, 61_000 * MS, 121_000 * MS, (t(61_000, 62_000, 0),), scope="fixture-recording")
    with pytest.raises(WindowLinkError, match="gap"):
        link_adjacent_windows(lw, rw)


def test_abutting_windows_have_no_overlap():
    rw = WindowDiarization(1, L_END, L_END + 1000, (WindowTurn(L_END, L_END + 1000, 0),), scope="fixture-recording")
    assert link_adjacent_windows(left(t(0, 60_000, 0)), rw).links == ()


@pytest.mark.parametrize("rw", [
    WindowDiarization(2, R_START, R_END, (), scope="fixture-recording"),  # not a direct neighbour
    WindowDiarization(0, R_START, R_END, (), scope="fixture-recording"),  # same index
    WindowDiarization(1, L_START, R_END, (), scope="fixture-recording"),  # same start
    WindowDiarization(1, R_START, L_END, (), scope="fixture-recording"),  # does not end later
    WindowDiarization(1, 10, 20, (), scope="fixture-recording"),  # contained
])
def test_non_adjacent_or_misordered_windows_are_rejected(rw):
    with pytest.raises(WindowLinkError):
        link_adjacent_windows(left(), rw)


def test_reversed_arguments_are_rejected():
    with pytest.raises(WindowLinkError):
        link_adjacent_windows(right(index=1), left(index=0))


def test_scope_is_required_and_must_match():
    with pytest.raises(WindowLinkError, match="scope"):
        left(scope=None)  # type: ignore[arg-type]
    with pytest.raises(WindowLinkError):
        link_adjacent_windows(left(scope="rec-a"), right(scope="rec-b"))
    with pytest.raises(WindowLinkError):
        link_adjacent_windows(left(scope="rec-a"), right())
    assert link_adjacent_windows(left(scope="r"), right(scope="r")).links == ()


@pytest.mark.parametrize("args", [
    (0, 0, 0), (5, 5, 0), (6, 5, 0), (-1, 5, 0), (0, 5, -1), (0, 5, 1000),
    (True, 5, 0), (0, 5.0, 0), (0, 5, "0"), (0, 5, None),
])
def test_malformed_turns_are_rejected(args):
    with pytest.raises(WindowLinkError):
        WindowTurn(*args)


def test_numpy_integers_are_normalized():
    turn = WindowTurn(np.int64(1), np.int32(5), np.uint8(2))
    assert type(turn.start_sample) is int and type(turn.cluster) is int


@pytest.mark.parametrize("kwargs", [
    dict(index=-1, start_sample=0, end_sample=10, turns=()),
    dict(index=MAX_WINDOWS, start_sample=0, end_sample=10, turns=()),
    dict(index=0, start_sample=10, end_sample=10, turns=()),
    dict(index=0, start_sample=0, end_sample=MAX_WINDOW_SAMPLES + 1, turns=()),
    dict(index=0, start_sample=0, end_sample=10, turns=(WindowTurn(5, 11, 0),)),  # outside window
    dict(index=0, start_sample=5, end_sample=10, turns=(WindowTurn(4, 6, 0),)),
    dict(index=0, start_sample=0, end_sample=10, turns=((0, 5, 0),)),  # not a WindowTurn
    dict(index=0, start_sample=0, end_sample=10, turns=iter(())),  # unbounded iterable
    dict(index=0, start_sample=0, end_sample=10, turns=(), scope=""),
    dict(index=0, start_sample=0, end_sample=10, turns=(), scope="x" * 129),
    dict(index=0, start_sample=0, end_sample=10, turns=(), scope=1),
    dict(index=0.0, start_sample=0, end_sample=10, turns=()),
])
def test_malformed_windows_are_rejected(kwargs):
    with pytest.raises(WindowLinkError):
        WindowDiarization(**{"scope": "fixture-recording", **kwargs})


def test_turn_and_cluster_count_bounds():
    ok = tuple(WindowTurn(i, i + 1, i % MAX_WINDOW_CLUSTERS) for i in range(MAX_WINDOW_TURNS))
    WindowDiarization(0, 0, MAX_WINDOW_TURNS, ok, scope="fixture-recording")
    with pytest.raises(WindowLinkError):
        WindowDiarization(0, 0, MAX_WINDOW_TURNS + 1, ok + (WindowTurn(0, 1, 0),), scope="fixture-recording")
    too_many = tuple(WindowTurn(i, i + 1, i) for i in range(MAX_WINDOW_CLUSTERS + 1))
    with pytest.raises(WindowLinkError):
        WindowDiarization(0, 0, 100, too_many, scope="fixture-recording")


def test_non_window_arguments_are_rejected():
    with pytest.raises(WindowLinkError):
        link_adjacent_windows(object(), right())  # type: ignore[arg-type]


def test_worst_case_bounded_input_runs():
    # 2000 interleaved turns per side, all inside the overlap, 26 clusters each.
    lt = tuple(WindowTurn(R_START + i * 31, R_START + i * 31 + 40, i % 26) for i in range(MAX_WINDOW_TURNS))
    rt = tuple(WindowTurn(R_START + i * 31, R_START + i * 31 + 40, (i + 3) % 26) for i in range(MAX_WINDOW_TURNS))
    result = link_adjacent_windows(WindowDiarization(0, L_START, L_END, lt, scope="fixture-recording"), WindowDiarization(1, R_START, R_END, rt, scope="fixture-recording"))
    assert result.links == ()


# --- Independent per-cell oracle on a coarse grid ------------------------------------------------

CELL = 800  # 50 ms; every synthetic endpoint is a multiple of CELL
O_START, O_END = 24 * CELL, 40 * CELL  # left [0, 40 cells), right [24, 64 cells)


def oracle(lw: WindowDiarization, rw: WindowDiarization) -> list[tuple[int, int, int, int, int]]:
    """Recomputes the documented rules cell by cell (no sweep, no shared code)."""
    act = [{}, {}]
    shared: dict[tuple[int, int], int] = {}
    contested = [set(), set()]
    for cell in range(O_START, O_END, CELL):
        sets = [sorted({x.cluster for x in w.turns if x.start_sample <= cell < x.end_sample}) for w in (lw, rw)]
        for side in (0, 1):
            for c in sets[side]:
                act[side][c] = act[side].get(c, 0) + CELL
        if len(sets[0]) == 1 and len(sets[1]) == 1:
            key = (sets[0][0], sets[1][0])
            shared[key] = shared.get(key, 0) + CELL
        elif len(sets[0]) > 1 or len(sets[1]) > 1:
            contested[0].update(sets[0])
            contested[1].update(sets[1])
    out = []
    for (a, b), s in sorted(shared.items()):
        if sum(1 for k in shared if k[0] == a) != 1 or sum(1 for k in shared if k[1] == b) != 1:
            continue
        if a in contested[0] or b in contested[1] or s < MIN_SHARED_SAMPLES:
            continue
        if s * 5 >= act[0][a] * 4 and s * 5 >= act[1][b] * 4:
            out.append((a, b, s, act[0][a], act[1][b]))
    return out


def random_turns(rng: random.Random, lo: int, hi: int, clusters: int) -> tuple[WindowTurn, ...]:
    turns = []
    for _ in range(rng.randint(0, 6)):
        s = rng.randint(lo, hi - 1)
        e = rng.randint(s + 1, min(hi, s + 12))
        turns.append(WindowTurn(s * CELL, e * CELL, rng.randrange(clusters)))
    return tuple(turns)


@pytest.mark.parametrize("seed", range(300))
def test_matches_independent_oracle_and_is_deterministic(seed):
    rng = random.Random(seed)
    lw = WindowDiarization(0, 0, 40 * CELL, random_turns(rng, 0, 40, rng.randint(1, 3)), scope="fixture-recording")
    if rng.random() < 0.3:  # mirror the left turns to make clean links likely
        mapping = list(range(3))
        rng.shuffle(mapping)
        rturns = tuple(WindowTurn(max(x.start_sample, O_START), x.end_sample, mapping[x.cluster])
                       for x in lw.turns if x.end_sample > O_START)
    else:
        rturns = random_turns(rng, 24, 64, rng.randint(1, 3))
    rw = WindowDiarization(1, O_START, 64 * CELL, rturns, scope="fixture-recording")
    result = link_adjacent_windows(lw, rw)
    got = [(x.left_cluster, x.right_cluster, x.shared_samples, x.left_active_samples, x.right_active_samples)
           for x in result.links]
    assert got == oracle(lw, rw)
    # Input order does not matter.
    shuffled = list(rw.turns)
    rng.shuffle(shuffled)
    assert link_adjacent_windows(lw, WindowDiarization(1, O_START, 64 * CELL, tuple(shuffled), scope="fixture-recording")) == result



def test_right_activity_boundary_checked_independently():
    for support, want_count in ((8000, 1), (7999, 0)):
        lw = left(WindowTurn(R_START, R_START + support, 1))
        rw = right(WindowTurn(R_START, R_START + 10000, 7))
        assert len(link_adjacent_windows(lw, rw).links) == want_count


def test_overlap_above_pcm_window_limit_is_rejected():
    overlapping = WindowDiarization(1, 5, R_END, (), scope="fixture-recording")
    with pytest.raises(WindowLinkError, match="overlap"):
        link_adjacent_windows(left(), overlapping)
