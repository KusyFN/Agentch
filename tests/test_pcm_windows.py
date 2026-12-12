"""Offline, synthetic tests for the bounded PCM windowing primitive (agentch/pcm_windows.py).

No audio files, decoder, model or network. Set AGENTCH_PCM_WINDOW_BENCH=1 to also run the
full 18-hour synthetic stream (slow; not part of the default suite).
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass

import numpy as np
import pytest

from agentch.pcm_windows import (
    DEFAULT_OVERLAP_SAMPLES,
    DEFAULT_WINDOW_SAMPLES,
    MAX_SOURCE_SAMPLES,
    MAX_WINDOW_SAMPLES,
    MAX_WINDOWS,
    PcmWindowConfig,
    PcmWindowError,
    iter_pcm_windows,
    window_count,
)
from agentch.streaming_pcm import PcmBlock


def signal(start: int, stop: int) -> np.ndarray:
    """Deterministic content derived from the absolute sample offset."""
    return ((np.arange(start, stop, dtype=np.int64) * 7919) % 65536 - 32768).astype(np.int16)


def partition(total: int, rng: random.Random, max_block: int, start: int = 0) -> list[PcmBlock]:
    blocks, pos = [], start
    while pos < start + total:
        n = min(rng.randint(1, max_block), start + total - pos)
        blocks.append(PcmBlock(start_sample=pos, samples=signal(pos, pos + n)))
        pos += n
    return blocks


def small(window: int = 10, overlap: int = 3, source: int = 1_000) -> PcmWindowConfig:
    return PcmWindowConfig(
        window_samples=window, overlap_samples=overlap, max_source_samples=source,
        max_block_samples=min(source, MAX_WINDOW_SAMPLES), max_windows=MAX_WINDOWS,
    )


def test_defaults_are_explicit_exact_sample_counts() -> None:
    cfg = PcmWindowConfig()
    assert cfg.window_samples == DEFAULT_WINDOW_SAMPLES == 60 * 16000
    assert cfg.overlap_samples == DEFAULT_OVERLAP_SAMPLES == 4 * 16000
    assert cfg.stride_samples == 56 * 16000
    assert cfg.max_source_samples == MAX_SOURCE_SAMPLES == 18 * 3600 * 16000
    assert window_count(MAX_SOURCE_SAMPLES, cfg.window_samples, cfg.overlap_samples) == 1158


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize(("window", "overlap"), [(10, 0), (10, 3), (10, 5), (7, 1), (1, 0)])
def test_random_partition_reconstructs_exactly(seed: int, window: int, overlap: int) -> None:
    rng = random.Random(seed * 1000 + window * 10 + overlap)
    total = rng.randint(1, 200)
    origin = rng.choice([0, 12345])
    blocks = partition(total, rng, max_block=rng.choice([1, 3, 10, 37]), start=origin)
    wins = list(iter_pcm_windows(blocks, small(window, overlap, source=total), start_sample=origin))

    stride = window - overlap
    assert len(wins) == window_count(total, window, overlap)
    pieces = []
    prev_end = origin
    for k, w in enumerate(wins):
        assert w.index == k
        assert w.start_sample == origin + k * stride  # stable, partition-independent
        assert w.end_sample - w.start_sample == len(w.samples)
        assert np.array_equal(w.samples, signal(w.start_sample, w.end_sample))
        assert w.first_new_sample == prev_end and w.end_sample > prev_end
        assert w.is_tail == (len(w.samples) < window)
        assert len(w.samples) == window or k == len(wins) - 1
        pieces.append(w.samples[w.first_new_sample - w.start_sample :])
        prev_end = w.end_sample
    assert wins[-1].end_sample == origin + total
    assert np.array_equal(np.concatenate(pieces), signal(origin, origin + total))

    # Same windows regardless of how the stream was split.
    again = list(iter_pcm_windows(partition(total, random.Random(-seed), 5, origin),
                                  small(window, overlap, source=total), start_sample=origin))
    assert [(w.start_sample, w.end_sample) for w in again] == [(w.start_sample, w.end_sample) for w in wins]


def test_exact_multiple_has_no_overlap_only_tail() -> None:
    # 10 + 7 = 17: windows [0,10) [7,17); the leftover [14,17) is overlap only -> not emitted.
    wins = list(iter_pcm_windows([PcmBlock(0, signal(0, 17))], small(10, 3)))
    assert [(w.start_sample, w.end_sample, w.is_tail) for w in wins] == [(0, 10, False), (7, 17, False)]
    wins = list(iter_pcm_windows([PcmBlock(0, signal(0, 10))], small(10, 3)))
    assert [(w.start_sample, w.end_sample) for w in wins] == [(0, 10)]


def test_tail_with_one_new_sample_and_short_source() -> None:
    wins = list(iter_pcm_windows([PcmBlock(0, signal(0, 18))], small(10, 3)))
    assert [(w.start_sample, w.end_sample, w.first_new_sample, w.is_tail) for w in wins] == [
        (0, 10, 0, False), (7, 17, 10, False), (14, 18, 17, True)]
    (only,) = iter_pcm_windows([PcmBlock(0, signal(0, 3))], small(10, 3))
    assert (only.start_sample, only.end_sample, only.is_tail, len(only.samples)) == (0, 3, True, 3)


def test_empty_source_yields_nothing() -> None:
    assert list(iter_pcm_windows([], small())) == []


def test_odd_lengths_and_single_sample_blocks() -> None:
    blocks = [PcmBlock(i, signal(i, i + 1)) for i in range(23)]
    wins = list(iter_pcm_windows(blocks, small(9, 4)))
    assert [(w.start_sample, w.end_sample) for w in wins] == [(0, 9), (5, 14), (10, 19), (15, 23)]


class _Block:  # compatible duck-typed block
    def __init__(self, start, samples, rate=16000):
        self.start_sample, self.samples, self.sample_rate = start, samples, rate


@pytest.mark.parametrize(
    ("blocks", "message"),
    [
        ([_Block(0, signal(0, 4).astype(np.int32))], "int16"),
        ([_Block(0, signal(0, 4).astype(np.float32))], "int16"),
        ([_Block(0, signal(0, 4), rate=8000)], "sample_rate"),
        ([_Block(0, signal(0, 4), rate=True)], "sample_rate"),
        ([_Block(0, np.zeros((2, 2), np.int16))], "one-dimensional"),
        ([_Block(0, [1, 2])], "numpy"),
        ([_Block(0, np.zeros(0, np.int16))], "empty"),
        ([_Block(0, signal(0, 4)), _Block(5, signal(5, 8))], "gap"),
        ([_Block(0, signal(0, 4)), _Block(3, signal(3, 8))], "overlapping"),
        ([_Block(1, signal(1, 4))], "gap"),
        ([_Block(False, signal(0, 4))], "integer"),
        ([_Block(0.0, signal(0, 4))], "integer"),
        ([_Block(None, signal(0, 4))], "integer"),
        ([_Block(0, np.zeros(5000, np.int16))], "max_block_samples"),
    ],
)
def test_rejects_invalid_blocks(blocks, message) -> None:
    cfg = PcmWindowConfig(window_samples=10, overlap_samples=3, max_source_samples=10_000,
                          max_block_samples=4096, max_windows=MAX_WINDOWS)
    with pytest.raises(PcmWindowError, match=message):
        list(iter_pcm_windows(blocks, cfg))


def test_rejects_invalid_start_sample() -> None:
    for bad in (True, 1.0, "0", -1):
        with pytest.raises(PcmWindowError):
            iter_pcm_windows([], small(), start_sample=bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_samples": 0},
        {"window_samples": MAX_WINDOW_SAMPLES + 1},
        {"window_samples": True},
        {"window_samples": 160.0},
        {"overlap_samples": -1},
        {"overlap_samples": DEFAULT_WINDOW_SAMPLES // 2 + 1},  # near-zero stride
        {"overlap_samples": DEFAULT_WINDOW_SAMPLES},
        {"max_source_samples": MAX_SOURCE_SAMPLES + 1},
        {"max_source_samples": 0},
        {"max_block_samples": MAX_WINDOW_SAMPLES + 1},
        {"max_windows": 0},
        {"max_windows": MAX_WINDOWS + 1},
        {"max_windows": 1000},  # 18 h at defaults needs 1158
        {"window_samples": 16000, "overlap_samples": 0},  # 18 h of 1 s windows: amplification
    ],
)
def test_config_guards(kwargs) -> None:
    with pytest.raises(PcmWindowError):
        PcmWindowConfig(**kwargs)


def test_source_cap_is_enforced_before_buffering_over_cap() -> None:
    cfg = small(10, 3, source=25)
    it = iter_pcm_windows([PcmBlock(0, signal(0, 20)), PcmBlock(20, signal(20, 26))], cfg)
    with pytest.raises(PcmWindowError, match="max_source_samples"):
        list(it)
    assert len(list(iter_pcm_windows([PcmBlock(0, signal(0, 25))], cfg))) == window_count(25, 10, 3)


def test_window_count_cap_matches_config_bound() -> None:
    cfg = PcmWindowConfig(window_samples=10, overlap_samples=5, max_source_samples=20,
                          max_block_samples=20, max_windows=3)
    assert len(list(iter_pcm_windows([PcmBlock(0, signal(0, 20))], cfg))) == 3


def test_windows_are_immutable_copies_not_aliases_of_input_or_buffer() -> None:
    src = signal(0, 30)
    block = PcmBlock(0, src.copy())
    wins = list(iter_pcm_windows([block], small(10, 3)))
    block.samples[:] = 0  # caller reuses its block buffer
    for w in wins:
        assert not w.samples.flags.writeable
        assert not np.shares_memory(w.samples, block.samples)
        assert np.array_equal(w.samples, src[w.start_sample : w.end_sample])
        with pytest.raises(ValueError):
            w.samples[0] = 1
    for a in wins:
        for b in wins:
            assert a is b or not np.shares_memory(a.samples, b.samples)


def test_iteration_is_lazy_and_pulls_one_block_at_a_time() -> None:
    pulled = []

    def source():
        for i in range(0, 1000, 4):
            pulled.append(i)
            yield PcmBlock(i, signal(i, i + 4))

    it = iter_pcm_windows(source(), small(10, 3))
    assert pulled == []  # nothing consumed before iteration
    first = next(it)
    assert (first.start_sample, first.end_sample) == (0, 10)
    assert pulled == [0, 4, 8]  # only what the first window needed
    it.close()
    assert len(pulled) == 3


def test_source_error_propagates_after_provisional_windows() -> None:
    class TransportError(RuntimeError):
        pass

    def source():
        yield PcmBlock(0, signal(0, 25))
        raise TransportError("decoder died")

    seen = []
    with pytest.raises(TransportError):
        for w in iter_pcm_windows(source(), small(10, 3)):
            seen.append((w.start_sample, w.end_sample))
    assert seen == [(0, 10), (7, 17), (14, 24)]  # provisional; caller must discard
    # No tail was emitted for the partially buffered samples.


def test_does_not_close_or_enter_the_callers_stream() -> None:
    @dataclass
    class Stream:
        closed: bool = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.closed = True

        def __iter__(self):
            yield PcmBlock(0, signal(0, 15))

    stream = Stream()
    with stream:
        wins = list(iter_pcm_windows(stream, small(10, 3)))
        assert not stream.closed
    assert stream.closed and len(wins) == 2


def _zero_stream(total: int, block: int, rng: random.Random):
    shared = np.zeros(block, dtype=np.int16)  # reused; nothing proportional to the recording
    pos = 0
    while pos < total:
        n = min(rng.randint(1, block), total - pos)
        yield PcmBlock(pos, shared[:n])
        pos += n


def _run_long(total: int, block: int) -> tuple[int, int, float]:
    cfg = PcmWindowConfig()
    count = 0
    last_end = 0
    started = time.perf_counter()
    for w in iter_pcm_windows(_zero_stream(total, block, random.Random(18)), cfg):
        assert w.start_sample == count * cfg.stride_samples
        assert w.samples.nbytes <= cfg.window_samples * 2
        last_end = w.end_sample
        count += 1
    return count, last_end, time.perf_counter() - started


def test_long_synthetic_smoke_many_irregular_blocks() -> None:
    total = 2 * 3600 * 16000 + 12_345  # 2 h, odd length
    count, end, _ = _run_long(total, block=48_000)
    assert count == window_count(total, DEFAULT_WINDOW_SAMPLES, DEFAULT_OVERLAP_SAMPLES)
    assert end == total


@pytest.mark.skipif(os.environ.get("AGENTCH_PCM_WINDOW_BENCH") != "1", reason="opt-in 18 h benchmark")
def test_opt_in_18h_benchmark() -> None:
    count, end, seconds = _run_long(MAX_SOURCE_SAMPLES, block=16_000)
    assert (count, end) == (1158, MAX_SOURCE_SAMPLES)
    print(f"18h synthetic windowing: {count} windows in {seconds:.1f}s")



def test_numpy_configuration_cannot_wrap_original_offsets() -> None:
    cfg = PcmWindowConfig(window_samples=np.int16(16000), overlap_samples=np.int16(1600),
                          max_source_samples=np.int32(50000), max_block_samples=np.int32(50000))
    results = list(iter_pcm_windows([PcmBlock(0, np.zeros(50000, dtype=np.int16))], cfg))
    assert [w.start_sample for w in results] == [0, 14400, 28800, 43200]
    assert type(results[-1].end_sample) is int and results[-1].end_sample == 50000


def test_immutable_output_and_laziness() -> None:
    events = []

    class Source:
        def __iter__(self):
            events.append("started")
            return iter([PcmBlock(0, signal(0, 10))])

    windows = iter_pcm_windows(Source(), small())
    assert events == []
    window = next(windows)
    assert events == ["started"]
    with pytest.raises(ValueError):
        window.samples.setflags(write=True)
    windows.close()
