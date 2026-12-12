"""Bounded overlapping PCM windows over a block stream (v0.2 building block, not wired in).

This is a pure windowing primitive for a *future* long-recording diarization path. It is not
used by the worker, the short-recording diarizer path or any provider, and running it does not
diarize anything. It makes no quality, speaker-continuity or 18-hour-diarization claim.

Input: an iterable of :class:`agentch.streaming_pcm.PcmBlock` (or any object with
``start_sample``, ``samples`` and ``sample_rate``) that is mono 16 kHz int16 with exactly
contiguous original sample offsets. Block boundaries may be irregular. Gaps, overlaps,
empty blocks, wrong dtype/rate/shape, oversized blocks, bool or non-integer offsets are
rejected with :class:`PcmWindowError`; nothing is merged, padded, resampled or moved on the
timeline, and nothing is converted to wall-clock time.

Output: :class:`PcmWindow` objects with a half-open ``[start_sample, end_sample)`` range on the
original timeline. Full windows have exactly ``window_samples`` samples and start at
``start_sample + k * stride``. A shorter final tail is emitted only when it holds at least one sample that no
earlier window contained; an overlap-only tail is never emitted.

Overlap is *model context only*. ``first_new_sample`` marks where the never-before-emitted
part of a window starts; it is a reconstruction aid, not an ownership, citation or
deduplication rule, and no cross-window speaker labels exist here.

Memory: one fixed ``window_samples`` int16 buffer plus at most one emitted window (a
read-only copy) held by the generator, plus whatever single block the caller's source holds.
The recording is never accumulated and no instance state collects results. Callers that
keep every yielded window are responsible for that memory themselves.

Lifetime: this function neither opens nor closes the source. The caller owns it and must
consume the generator inside the source's context manager (e.g. ``with stream:``), closing
the generator explicitly if it is not exhausted before leaving it. Windows are provisional: if the
source later raises (decoder error, timeout, cap), every earlier window must be treated as
discarded. This primitive never persists or publishes anything.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from agentch.audio import TARGET_SAMPLE_RATE

SAMPLE_RATE = TARGET_SAMPLE_RATE  # 16 kHz only
DEFAULT_WINDOW_SAMPLES = 60 * SAMPLE_RATE  # 60 s
DEFAULT_OVERLAP_SAMPLES = 4 * SAMPLE_RATE  # 4 s
MAX_WINDOW_SAMPLES = 300 * SAMPLE_RATE  # hard ceiling: 300 s per window
MAX_SOURCE_SAMPLES = 18 * 3600 * SAMPLE_RATE  # hard ceiling: 18 h per recording
DEFAULT_MAX_BLOCK_SAMPLES = MAX_WINDOW_SAMPLES  # one source block may not exceed 300 s
# Overlap may be at most half a window, so stride >= window / 2 and total processed audio
# is at most 2x the recording (no near-zero-stride amplification).
MAX_OVERLAP_FRACTION_DENOMINATOR = 2
# Hard ceiling on windows per recording. 18 h at the defaults (56 s stride) is 1158 windows.
MAX_WINDOWS = 4096
DEFAULT_MAX_WINDOWS = 2048


class PcmWindowError(ValueError):
    """Invalid configuration or input stream for windowing."""


def _require_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise PcmWindowError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


@dataclass(frozen=True)
class PcmWindowConfig:
    """Exact sample counts; every value is validated against a hard ceiling."""

    window_samples: int = DEFAULT_WINDOW_SAMPLES
    overlap_samples: int = DEFAULT_OVERLAP_SAMPLES
    max_source_samples: int = MAX_SOURCE_SAMPLES
    max_block_samples: int = DEFAULT_MAX_BLOCK_SAMPLES
    max_windows: int = DEFAULT_MAX_WINDOWS

    def __post_init__(self) -> None:
        window = _require_int("window_samples", self.window_samples)
        overlap = _require_int("overlap_samples", self.overlap_samples)
        source = _require_int("max_source_samples", self.max_source_samples)
        block = _require_int("max_block_samples", self.max_block_samples)
        windows = _require_int("max_windows", self.max_windows)
        if not 0 < window <= MAX_WINDOW_SAMPLES:
            raise PcmWindowError(f"window_samples must be in 1..{MAX_WINDOW_SAMPLES}")
        if not 0 <= overlap <= window // MAX_OVERLAP_FRACTION_DENOMINATOR:
            raise PcmWindowError("overlap_samples must be in 0..window_samples // 2")
        if not 0 < source <= MAX_SOURCE_SAMPLES:
            raise PcmWindowError(f"max_source_samples must be in 1..{MAX_SOURCE_SAMPLES}")
        if not 0 < block <= DEFAULT_MAX_BLOCK_SAMPLES:
            raise PcmWindowError(f"max_block_samples must be in 1..{DEFAULT_MAX_BLOCK_SAMPLES}")
        if not 0 < windows <= MAX_WINDOWS:
            raise PcmWindowError(f"max_windows must be in 1..{MAX_WINDOWS}")
        if window_count(source, window, overlap) > windows:
            raise PcmWindowError(
                "max_source_samples would need more than max_windows windows at this stride"
            )
        # Normalize NumPy scalars before offset arithmetic to avoid narrow-integer overflow.
        for field, value in (
            ("window_samples", window), ("overlap_samples", overlap), ("max_source_samples", source),
            ("max_block_samples", block), ("max_windows", windows),
        ):
            object.__setattr__(self, field, value)

    @property
    def stride_samples(self) -> int:
        return self.window_samples - self.overlap_samples


def window_count(total_samples: int, window_samples: int, overlap_samples: int) -> int:
    """Number of windows emitted for a contiguous source of ``total_samples`` samples."""
    total_samples = _require_int("total_samples", total_samples)
    window_samples = _require_int("window_samples", window_samples)
    overlap_samples = _require_int("overlap_samples", overlap_samples)
    if not 0 <= total_samples <= MAX_SOURCE_SAMPLES:
        raise PcmWindowError("total_samples is outside the supported range")
    if not 0 < window_samples <= MAX_WINDOW_SAMPLES or not 0 <= overlap_samples <= window_samples // 2:
        raise PcmWindowError("window and overlap are outside the supported range")
    if total_samples == 0:
        return 0
    if total_samples <= window_samples:
        return 1
    stride = window_samples - overlap_samples
    # Full windows at k*stride while k*stride + window <= total, plus one tail if it has new samples.
    full = (total_samples - window_samples) // stride + 1
    covered_end = (full - 1) * stride + window_samples
    return full + (1 if total_samples > covered_end else 0)


@dataclass(frozen=True, eq=False)
class PcmWindow:
    """One window on the original timeline. ``samples`` is a read-only copy owned by this object."""

    index: int
    start_sample: int  # inclusive
    end_sample: int  # exclusive
    first_new_sample: int  # first sample not contained in any earlier window (context boundary only)
    samples: np.ndarray
    is_tail: bool  # shorter final window (end of source), never padded
    sample_rate: int = SAMPLE_RATE


def iter_pcm_windows(
    blocks: Iterable[Any], config: PcmWindowConfig | None = None, *, start_sample: int = 0
) -> Iterator[PcmWindow]:
    """Lazily yield overlapping windows; see the module docstring for the full contract.

    ``start_sample`` is the exact original offset the first block must have (default 0).
    An empty source yields nothing.
    """
    cfg = PcmWindowConfig() if config is None else config
    if not isinstance(cfg, PcmWindowConfig):
        raise PcmWindowError("config must be PcmWindowConfig")
    expected = _require_int("start_sample", start_sample)
    if expected < 0:
        raise PcmWindowError("start_sample must be non-negative")
    return _windows(blocks, cfg, expected)


def _windows(blocks: Iterable[Any], cfg: PcmWindowConfig, expected: int) -> Iterator[PcmWindow]:
    window = cfg.window_samples
    overlap = cfg.overlap_samples
    stride = cfg.stride_samples
    origin = expected
    buffer = np.empty(window, dtype=np.int16)
    buffer_start = expected  # original offset of buffer[0]
    fill = 0
    emitted_end = expected  # first sample not yet in any emitted window
    index = 0

    def emit(length: int, tail: bool) -> PcmWindow:
        nonlocal index, emitted_end
        if index >= cfg.max_windows:
            raise PcmWindowError("window count cap exceeded")
        # A bytes backing store prevents a caller from resetting the array's write flag.
        data = np.frombuffer(buffer[:length].tobytes(), dtype=np.int16)
        out = PcmWindow(
            index=index,
            start_sample=buffer_start,
            end_sample=buffer_start + length,
            first_new_sample=emitted_end,
            samples=data,
            is_tail=tail,
        )
        index += 1
        emitted_end = buffer_start + length
        return out

    for block in blocks:
        samples = _validate_block(block, expected, cfg)
        n = len(samples)
        if expected + n - origin > cfg.max_source_samples:
            raise PcmWindowError("source exceeds max_source_samples")
        expected += n
        pos = 0
        while pos < n:
            take = min(window - fill, n - pos)
            buffer[fill : fill + take] = samples[pos : pos + take]
            fill += take
            pos += take
            if fill == window:
                out = emit(window, tail=False)
                yield out
                del out  # hold at most one emitted window
                if overlap:
                    buffer[:overlap] = buffer[stride:]
                buffer_start += stride
                fill = overlap
        del samples, block

    if fill > 0 and buffer_start + fill > emitted_end:
        yield emit(fill, tail=True)


def _validate_block(block: Any, expected: int, cfg: PcmWindowConfig) -> np.ndarray:
    start = _require_int("block start_sample", getattr(block, "start_sample", None))
    rate = getattr(block, "sample_rate", None)
    if isinstance(rate, bool) or not isinstance(rate, (int, np.integer)) or int(rate) != SAMPLE_RATE:
        raise PcmWindowError(f"sample_rate must be {SAMPLE_RATE}")
    samples = getattr(block, "samples", None)
    if not isinstance(samples, np.ndarray):
        raise PcmWindowError("samples must be a numpy array")
    if samples.dtype != np.int16:
        raise PcmWindowError(f"samples must be int16, got {samples.dtype}")
    if samples.ndim != 1:
        raise PcmWindowError("samples must be one-dimensional (mono)")
    if samples.size == 0:
        raise PcmWindowError("empty block")
    if samples.size > cfg.max_block_samples:
        raise PcmWindowError("block exceeds max_block_samples")
    if start < expected:
        raise PcmWindowError(f"overlapping block: start {start} < expected {expected}")
    if start > expected:
        raise PcmWindowError(f"gap in block stream: start {start} > expected {expected}")
    return samples
