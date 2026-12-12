"""Bounded-memory speech chunking over two sequential decode passes (v0.2, Issue #18).

Why two passes instead of one sliding window: the VAD threshold depends on a
noise-floor percentile over *every* frame of the recording, and regions are
merged across silences shorter than ``min_silence_ms`` and padded on both sides.
A single windowed pass would have to either guess the threshold early or buffer
an unbounded amount of PCM until it knew whether a silence ended a region. Two
passes keep the existing detector exactly (same levels, same threshold, same
regions on short inputs and across any block boundary) while holding only:

* pass 1 (:func:`analyze_pcm_stream`): one decoder block, a carry of fewer than
  one VAD frame of samples, and one float64 level per 30 ms frame (about 1.9 MB
  for 2 h, preallocated from the duration cap). The VAD then runs on those levels.
* pass 2 (:func:`write_planned_chunks`): one decoder block; samples inside a
  planned chunk are written straight to that chunk's WAV file, everything else
  is dropped. The full PCM is never stored in RAM or on disk.

Decoding twice costs CPU, not memory. Pass 2 must reproduce pass 1 exactly
(same sample count and CRC-32 of the PCM), otherwise the chunks would not match
what VAD analysed and :class:`DecodeMismatchError` is raised.

The worker may store a completed pass 1 as a small validated checkpoint
(:mod:`agentch.analysis_checkpoint`) so a retry during pass 2 skips it; pass 2 itself
always runs from the first sample and still verifies the stored count and CRC-32.

All sample/ms conversions are integer: a chunk [start_ms, end_ms) covers samples
[start_ms * rate // 1000, end_ms * rate // 1000), the same as ``write_wav_slice``.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import shutil
import wave
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from agentch.audio import (
    AudioTooLongError,
    ChunkPlan,
    DecoderUnavailableError,
    FfmpegDecoder,
    VadResult,
    detect_speech_regions_from_levels,
    frame_length_samples,
    frame_rows_dbfs,
    ms_to_sample,
    samples_to_ms,
)
from agentch.config import VadSettings
from agentch.streaming_pcm import PcmBlock, PcmStreamSummary, open_ffmpeg_pcm_stream

WAV_HEADER_BYTES = 44  # RIFF + fmt (16-byte PCM) + data chunk headers written by the wave module
BYTES_PER_SAMPLE = 2

Progress = Callable[[], None]


def _no_progress() -> None:
    return None


class BlockStream(Protocol):
    """What the pipeline needs from a decoder stream (satisfied by ``PcmBlockStream``)."""

    summary: PcmStreamSummary | None

    def __enter__(self) -> BlockStream: ...
    def __exit__(self, *exc_info: object) -> None: ...
    def blocks(self) -> Iterator[PcmBlock]: ...


class PcmBlockSource(Protocol):
    """Opens a fresh (not yet started) decoder stream over a stored original; called once per pass.

    A source may also define ``checkpoint_fingerprint() -> str`` describing its decode semantics.
    Only such sources get a durable pass-1 checkpoint; without it both passes always run.
    """

    def open(self, path: Path) -> BlockStream: ...


class FfmpegBlockSource:
    """Production source: the hardened ffmpeg command with explicit sample cap, idle and absolute timeouts."""

    def __init__(
        self, decoder: FfmpegDecoder, *, max_samples: int, idle_timeout_seconds: float, absolute_timeout_seconds: float
    ) -> None:
        self._decoder = decoder
        self._max_samples = max_samples
        self._idle = idle_timeout_seconds
        self._absolute = absolute_timeout_seconds

    def open(self, path: Path) -> BlockStream:
        return open_ffmpeg_pcm_stream(
            self._decoder, path, max_samples=self._max_samples,
            idle_timeout_seconds=self._idle, absolute_timeout_seconds=self._absolute,
        )

    def checkpoint_fingerprint(self) -> str:
        """Identity of the decode semantics, for reusing a stored pass-1 result (agentch.analysis_checkpoint).

        Covers the exact ffmpeg argv (binary path, thread counts, whitelists, -t cap, output format and
        rate) with a fixed placeholder input, plus the stream's sample cap and this module's version.
        Timeouts are excluded: they bound a run but do not change its output. An ffmpeg binary upgraded
        in place at the same path is not visible here; pass 2's sample-count and CRC-32 check against the
        stored analysis catches any output change and discards the checkpoint.
        """
        payload = {
            "source": "ffmpeg-block-stream/1",
            "argv": self._decoder.command(Path("<original>")),
            "max_samples": self._max_samples,
        }
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


class DecodeMismatchError(DecoderUnavailableError):
    """The second decode pass did not reproduce the first. Operational; the job may be retried."""


class ChunkBudgetExceededError(Exception):
    """The planned chunks exceed the configured count or byte budget. Retrying will not help."""


class InsufficientStorageError(Exception):
    """Not enough free disk space to reserve the planned chunk files. Operational; may be retried."""


# --- pass 1 ---------------------------------------------------------------------------


class FrameLevelAccumulator:
    """Incremental equivalent of ``frame_levels_dbfs`` over blocks of any size."""

    def __init__(self, sample_rate: int, frame_ms: int, max_samples: int) -> None:
        self._frame_length = frame_length_samples(sample_rate, frame_ms)
        self._max_samples = max_samples
        # Preallocated from the duration cap, so memory is fixed before decoding starts.
        self._levels = np.empty(math.ceil(max_samples / self._frame_length), dtype=np.float64)
        self._count = 0
        self._carry = np.empty(0, dtype=np.int16)
        self.total_samples = 0

    def add(self, samples: np.ndarray) -> None:
        self.total_samples += len(samples)
        if self.total_samples > self._max_samples:
            raise AudioTooLongError(f"decoded audio is longer than {self._max_samples} samples")
        data = np.concatenate((self._carry, samples)) if self._carry.size else samples
        full = len(data) // self._frame_length
        if full:
            rows = data[: full * self._frame_length].reshape(full, self._frame_length)
            self._levels[self._count : self._count + full] = frame_rows_dbfs(rows)
            self._count += full
        self._carry = data[full * self._frame_length :].copy()

    def finish(self) -> np.ndarray:
        if self._carry.size:
            row = np.zeros((1, self._frame_length), dtype=np.int16)
            row[0, : self._carry.size] = self._carry
            self._levels[self._count] = frame_rows_dbfs(row)[0]
            self._count += 1
            self._carry = np.empty(0, dtype=np.int16)
        return self._levels[: self._count]


@dataclass(frozen=True)
class StreamAnalysis:
    total_samples: int
    sample_rate: int
    crc32: int
    vad: VadResult

    @property
    def duration_ms(self) -> int:
        return samples_to_ms(self.total_samples, self.sample_rate)


def analyze_pcm_stream(
    stream: BlockStream, settings: VadSettings, *, max_samples: int, sample_rate: int, progress: Progress = _no_progress
) -> StreamAnalysis:
    """Pass 1: frame energy over the whole decode, then the unchanged VAD on the original timeline."""
    accumulator = FrameLevelAccumulator(sample_rate, settings.frame_ms, max_samples)
    crc = 0
    expected_start = 0
    with stream:
        for block in stream.blocks():
            _check_block(block, expected_start, sample_rate)
            expected_start = block.end_sample
            accumulator.add(block.samples)
            crc = zlib.crc32(block.samples.astype("<i2", copy=False).tobytes(), crc)
            progress()
        summary = _require_summary(stream, accumulator.total_samples)
    levels = accumulator.finish()
    vad = detect_speech_regions_from_levels(levels, samples_to_ms(summary.total_samples, sample_rate), settings)
    return StreamAnalysis(summary.total_samples, sample_rate, crc, vad)


# --- budget and reservation -------------------------------------------------------------


@dataclass(frozen=True)
class PlannedFile:
    plan: ChunkPlan
    first_sample: int
    last_sample: int  # exclusive

    @property
    def sample_count(self) -> int:
        return self.last_sample - self.first_sample

    @property
    def expected_bytes(self) -> int:
        return WAV_HEADER_BYTES + BYTES_PER_SAMPLE * self.sample_count


def plan_files(
    plans: Sequence[ChunkPlan], *, sample_rate: int, total_samples: int, max_chunks: int, max_derived_bytes: int
) -> list[PlannedFile]:
    """Maps chunk plans to sample ranges and enforces the chunk-count and derived-byte budgets."""
    if len(plans) > max_chunks:
        raise ChunkBudgetExceededError(f"recording needs {len(plans)} chunks; the limit is {max_chunks}")
    files: list[PlannedFile] = []
    previous_end = 0
    for plan in plans:
        first, last = ms_to_sample(plan.start_ms, sample_rate), ms_to_sample(plan.end_ms, sample_rate)
        if first < previous_end or last <= first or last > total_samples:
            raise ValueError(f"chunk plan {plan.index} is not an ordered, non-empty range inside the audio")
        files.append(PlannedFile(plan, first, last))
        previous_end = last
    total_bytes = sum(item.expected_bytes for item in files)
    if total_bytes > max_derived_bytes:
        raise ChunkBudgetExceededError(
            f"speech chunks would need {total_bytes} bytes; the limit is {max_derived_bytes}"
        )
    return files


def reserve_chunk_files(paths: Sequence[Path], files: Sequence[PlannedFile], *, min_free_bytes: int) -> None:
    """Reserves disk space for every chunk before any audio is written.

    Free space must cover all chunks plus ``min_free_bytes`` of headroom. Where the
    platform supports it (Linux), each file is then preallocated with
    ``posix_fallocate`` so the writes cannot hit ENOSPC midway; elsewhere the
    free-space check is the reservation. Files are created 0600.
    """
    if not paths:
        return
    total = sum(item.expected_bytes for item in files)
    free = shutil.disk_usage(paths[0].parent).free
    if free - total < min_free_bytes:
        raise InsufficientStorageError(
            f"chunks need {total} bytes with {min_free_bytes} bytes headroom, only {free} bytes free"
        )
    fallocate = getattr(os, "posix_fallocate", None)
    for path, item in zip(paths, files, strict=True):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            if fallocate is not None:
                try:
                    fallocate(fd, 0, item.expected_bytes)
                except OSError as exc:
                    if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                        raise InsufficientStorageError("could not reserve disk space for speech chunks") from exc
                    if exc.errno not in (errno.EOPNOTSUPP, errno.EINVAL):  # filesystem cannot preallocate
                        raise
        finally:
            os.close(fd)


# --- pass 2 ---------------------------------------------------------------------------


class PcmSink(Protocol):
    """Receives, in order, exactly the PCM payload bytes a chunk writer hands to the file (no header).

    Must not raise: it observes the write and may never abort it. Satisfied by
    ``agentch.wav_block_commitments.BlockCommitmentBuilder``.
    """

    def update(self, pcm: bytes) -> None: ...


class _ChunkFileWriter:
    def __init__(self, path: Path, item: PlannedFile, sample_rate: int, sink: PcmSink | None = None) -> None:
        self._sink = sink
        # No O_TRUNC: the file was reserved (possibly preallocated) at its exact final size.
        self._raw = os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600), "wb")
        try:
            self._wav = wave.open(self._raw, "wb")
            self._wav.setnchannels(1)
            self._wav.setsampwidth(BYTES_PER_SAMPLE)
            self._wav.setframerate(sample_rate)
            self._wav.setnframes(item.sample_count)  # header is final; no patching needed
        except BaseException:
            self._raw.close()
            raise
        self.written = 0

    def write(self, samples: np.ndarray) -> None:
        pcm = samples.astype("<i2", copy=False).tobytes()
        self._wav.writeframes(pcm)
        self.written += len(samples)
        if self._sink is not None:
            self._sink.update(pcm)  # the same bytes object that was just written

    def close(self) -> None:
        try:
            self._wav.close()
        finally:
            self._raw.close()


def write_planned_chunks(
    stream: BlockStream,
    files: Sequence[PlannedFile],
    paths: Sequence[Path],
    expected: StreamAnalysis,
    *,
    progress: Progress = _no_progress,
    pcm_sinks: Sequence[PcmSink] | None = None,
) -> list[int]:
    """Pass 2: writes each planned sample range straight from the decoder into its WAV file.

    Returns the byte size of each file. Blocks are provisional until the stream
    finishes cleanly; on any exception the caller must delete the partial files.
    ``pcm_sinks``, when given, holds one sink per planned file; each receives that file's payload bytes as they
    are written. Without sinks the output is unchanged.
    """
    if pcm_sinks is not None and len(pcm_sinks) != len(files):
        raise ValueError("pcm_sinks must hold exactly one sink per planned file")
    sizes: list[int] = []
    index = 0
    writer: _ChunkFileWriter | None = None
    crc = 0
    expected_start = 0
    try:
        with stream:
            for block in stream.blocks():
                _check_block(block, expected_start, expected.sample_rate)
                expected_start = block.end_sample
                if expected_start > expected.total_samples:
                    raise DecodeMismatchError("second decode pass produced more audio than the first")
                crc = zlib.crc32(block.samples.astype("<i2", copy=False).tobytes(), crc)
                start, end = block.start_sample, block.end_sample
                while index < len(files):
                    item = files[index]
                    if item.first_sample >= end:
                        break
                    low, high = max(item.first_sample, start), min(item.last_sample, end)
                    if high > low:
                        if writer is None:
                            sink = None if pcm_sinks is None else pcm_sinks[index]
                            writer = _ChunkFileWriter(paths[index], item, expected.sample_rate, sink)
                        writer.write(block.samples[low - start : high - start])
                    if item.last_sample > end:
                        break
                    sizes.append(_finish_file(writer, paths[index], item))
                    writer = None
                    index += 1
                progress()
            summary = _require_summary(stream, expected_start)
    finally:
        if writer is not None:
            writer.close()
    if summary.total_samples != expected.total_samples or crc != expected.crc32:
        raise DecodeMismatchError("second decode pass did not reproduce the analysed audio")
    if index != len(files):
        raise DecodeMismatchError("decoded audio ended before every planned chunk was written")
    return sizes


def _finish_file(writer: _ChunkFileWriter | None, path: Path, item: PlannedFile) -> int:
    if writer is None:
        raise ValueError(f"chunk {item.plan.index} received no samples")
    writer.close()
    if writer.written != item.sample_count:
        raise DecodeMismatchError(f"chunk {item.plan.index} received {writer.written} of {item.sample_count} samples")
    size = path.stat().st_size
    if size != item.expected_bytes:
        raise OSError(f"chunk {item.plan.index} has {size} bytes, expected {item.expected_bytes}")
    return size


def _check_block(block: PcmBlock, expected_start: int, sample_rate: int) -> None:
    if block.start_sample != expected_start:
        raise DecoderUnavailableError(f"decoder block starts at sample {block.start_sample}, expected {expected_start}")
    if block.sample_rate != sample_rate:
        raise DecoderUnavailableError(f"decoder block sample rate {block.sample_rate} differs from {sample_rate}")


def _require_summary(stream: BlockStream, counted_samples: int) -> PcmStreamSummary:
    summary = stream.summary
    if summary is None or summary.total_samples != counted_samples:
        raise DecoderUnavailableError("decoder stream ended without a verified summary")
    return summary
