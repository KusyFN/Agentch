"""Bounded read of one short span from a trusted canonical PCM WAV (Issue #66 building block, not wired in).

Only one exact layout is accepted: RIFF/WAVE, a plain PCM ``fmt `` chunk (format tag 1, 16 bytes),
mono, 16 kHz, 16-bit little-endian, followed by one ``data`` chunk. Anything else (stereo, another
rate, 8/24/32-bit, float, WAVE_FORMAT_EXTENSIBLE, compressed, RF64) is refused with
:class:`WavSpanError`. Nothing is converted, resampled or downmixed, and there is no fallback that
decodes the whole file.

Before reading audio, the header is parsed from a bounded prefix and the whole file is preflighted:
the declared ``data`` chunk must fit inside the file (otherwise it is truncated), the whole recording
must be at most :data:`MAX_SOURCE_SAMPLES`, and the requested span must lie inside it. Then the reader
seeks to the span and reads exactly that many bytes, so memory is bounded by the span length
(at most :data:`MAX_SPAN_MS`), not by the file length. A short read (file shrank after the
preflight) is refused.

The file is opened with ``O_NOFOLLOW`` and must be a regular file. :func:`read_wav_span_from_descriptor`
applies the same rules to a descriptor that the caller opened and keeps open. Paths and file contents
never appear in error messages.
"""

from __future__ import annotations

import os
import stat
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import numpy as np

from agentch.audio import TARGET_SAMPLE_RATE, ms_to_sample
from agentch.pcm_windows import MAX_SOURCE_SAMPLES

SAMPLE_RATE = TARGET_SAMPLE_RATE  # 16 kHz only
BYTES_PER_SAMPLE = 2  # int16 mono
MAX_SPAN_MS = 15_000  # longer spans are refused, never trimmed
MAX_HEADER_BYTES = 64 * 1024  # the data chunk must start within this prefix
MAX_HEADER_CHUNKS = 16  # e.g. fmt, LIST, data; more chunks before data is refused
_WAVE_FORMAT_PCM = 1
_CANONICAL_FMT_SIZE = 16


class WavSpanError(ValueError):
    """The file or span is not acceptable. Messages never contain the path or audio values."""


@dataclass(frozen=True, eq=False)
class WavSpan:
    """Exact span ``[start_sample, end_sample)`` of the source. ``samples`` is a read-only int16 copy."""

    start_sample: int
    end_sample: int
    source_samples: int  # length of the whole source recording, from the preflighted header
    samples: np.ndarray = field(repr=False)
    sample_rate: int = SAMPLE_RATE

    @property
    def duration_ms(self) -> int:
        return (self.end_sample - self.start_sample) * 1000 // self.sample_rate


@dataclass(frozen=True)
class _DataChunk:
    offset: int  # byte offset of the first sample
    samples: int


def _require_ms(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WavSpanError(f"{name} must be an integer number of milliseconds")
    if value < 0:
        raise WavSpanError(f"{name} must be non-negative")
    return value


def _parse_header(file: BinaryIO, file_size: int) -> _DataChunk:
    """Walks the chunk list within MAX_HEADER_BYTES and returns the validated data chunk."""
    head = file.read(12)
    if len(head) != 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise WavSpanError("source is not a RIFF/WAVE file (RF64 and other containers are not supported)")
    riff_end = 8 + struct.unpack("<I", head[4:8])[0]
    if not 12 <= riff_end <= file_size:
        raise WavSpanError("WAV RIFF length is invalid or truncated")
    position = 12
    fmt_ok = False
    for _ in range(MAX_HEADER_CHUNKS):
        if position + 8 > riff_end:
            raise WavSpanError("WAV RIFF ends before a data chunk (truncated)")
        chunk_header = file.read(8)
        if len(chunk_header) != 8:
            raise WavSpanError("WAV header ended before a data chunk (truncated)")
        chunk_id = chunk_header[:4]
        (chunk_size,) = struct.unpack("<I", chunk_header[4:])
        position += 8
        if chunk_id == b"fmt ":
            if fmt_ok:
                raise WavSpanError("WAV has more than one fmt chunk")
            if chunk_size != _CANONICAL_FMT_SIZE:
                raise WavSpanError("WAV fmt chunk is not plain PCM (extensible or compressed formats are not supported)")
            if position + _CANONICAL_FMT_SIZE > riff_end:
                raise WavSpanError("WAV fmt chunk is truncated")
            body = file.read(_CANONICAL_FMT_SIZE)
            if len(body) != _CANONICAL_FMT_SIZE:
                raise WavSpanError("WAV fmt chunk is truncated")
            tag, channels, rate, byte_rate, block_align, bits = struct.unpack("<HHIIHH", body)
            if tag != _WAVE_FORMAT_PCM:
                raise WavSpanError("WAV must be uncompressed integer PCM")
            if channels != 1:
                raise WavSpanError("WAV must be mono; no downmix is performed")
            if rate != SAMPLE_RATE:
                raise WavSpanError(f"WAV must be {SAMPLE_RATE} Hz; no resampling is performed")
            if bits != 16 or block_align != BYTES_PER_SAMPLE or byte_rate != SAMPLE_RATE * BYTES_PER_SAMPLE:
                raise WavSpanError("WAV must be 16-bit PCM with a consistent byte rate")
            fmt_ok = True
            position += _CANONICAL_FMT_SIZE
            continue
        if chunk_id == b"data":
            if not fmt_ok:
                raise WavSpanError("WAV data chunk comes before its fmt chunk")
            if chunk_size % BYTES_PER_SAMPLE:
                raise WavSpanError("WAV data chunk is not a whole number of samples")
            if position + chunk_size > riff_end:
                raise WavSpanError("WAV ends before its declared data length (truncated)")
            samples = chunk_size // BYTES_PER_SAMPLE
            if samples == 0:
                raise WavSpanError("WAV declares no samples")
            if samples > MAX_SOURCE_SAMPLES:
                raise WavSpanError("WAV is longer than the supported source length")
            return _DataChunk(offset=position, samples=samples)
        # Skip an unrelated chunk (e.g. LIST) without reading it; RIFF pads odd sizes to even.
        position += chunk_size + (chunk_size & 1)
        if position > MAX_HEADER_BYTES or position > riff_end:
            raise WavSpanError("WAV data chunk does not start within the header limit")
        file.seek(position)
    raise WavSpanError("WAV has too many chunks before its data chunk")


def _span_samples(start_ms: object, end_ms: object) -> tuple[int, int]:
    """Validates a ``[start_ms, end_ms)`` request and returns its floored sample range."""
    start_ms = _require_ms("start_ms", start_ms)
    end_ms = _require_ms("end_ms", end_ms)
    if end_ms <= start_ms:
        raise WavSpanError("end_ms must be greater than start_ms")
    if end_ms - start_ms > MAX_SPAN_MS:
        raise WavSpanError(f"span is longer than {MAX_SPAN_MS} ms; it is refused, not trimmed")
    return ms_to_sample(start_ms, SAMPLE_RATE), ms_to_sample(end_ms, SAMPLE_RATE)


def read_wav_span(path: Path, start_ms: int, end_ms: int) -> WavSpan:
    """Reads only the samples of ``[start_ms, end_ms)`` from a canonical 16 kHz mono int16 WAV.

    ``start_ms``/``end_ms`` are offsets on the source timeline; boundaries are floored to samples with
    :func:`agentch.audio.ms_to_sample`. The span must be non-empty, at most :data:`MAX_SPAN_MS` long
    and lie fully inside the recording; it is never clamped. Raises :class:`WavSpanError`.
    """
    if not isinstance(path, Path) or not path.is_absolute():
        raise WavSpanError("source path must be an absolute pathlib.Path")
    start_sample, end_sample = _span_samples(start_ms, end_ms)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        raise WavSpanError("source WAV could not be opened (missing, symlink or unreadable)") from None
    try:
        return _read_open_span(fd, start_sample, end_sample)
    finally:
        os.close(fd)


def read_wav_span_from_descriptor(fd: int, start_ms: int, end_ms: int) -> WavSpan:
    """Like :func:`read_wav_span`, but reads through a descriptor that the caller opened and still owns.

    For callers that must bind the read to one exact opened file (for example a file opened relative to a
    directory descriptor with ``O_NOFOLLOW``) and compare its identity again afterwards; reopening a path
    could name a different file. ``start_ms``/``end_ms`` are offsets on that file's own timeline. The
    descriptor is not closed, and its file offset changes. Raises :class:`WavSpanError`.
    """
    if isinstance(fd, bool) or not isinstance(fd, int) or fd < 0:
        raise WavSpanError("source descriptor must be a non-negative integer")
    start_sample, end_sample = _span_samples(start_ms, end_ms)
    return _read_open_span(fd, start_sample, end_sample)


def _read_open_span(fd: int, start_sample: int, end_sample: int) -> WavSpan:
    """Reads the span through ``fd`` without closing it. ``fd`` must name a regular file."""
    try:
        info = os.fstat(fd)
    except OSError as exc:
        raise WavSpanError(f"source WAV could not be inspected ({type(exc).__name__})") from None
    if not stat.S_ISREG(info.st_mode):
        raise WavSpanError("source WAV is not a regular file")
    # Buffered reads loop until `want` bytes or EOF, so a short read really means the file is shorter.
    with os.fdopen(fd, "rb", closefd=False) as file:
        try:
            file.seek(0)  # a caller-owned descriptor may have been read before
            data = _parse_header(file, info.st_size)
            if end_sample > data.samples:
                raise WavSpanError("span ends after the end of the recording")
            file.seek(data.offset + start_sample * BYTES_PER_SAMPLE)
            want = (end_sample - start_sample) * BYTES_PER_SAMPLE
            raw = file.read(want)
        except OSError as exc:
            raise WavSpanError(f"source WAV could not be read ({type(exc).__name__})") from None
    if len(raw) != want:
        raise WavSpanError("source WAV ended before the requested span (truncated after preflight)")
    # A bytes backing store keeps the array read-only even if a caller tries to reset the flag.
    samples = np.frombuffer(raw, dtype="<i2").astype(np.int16, copy=False)
    samples.flags.writeable = False  # also covers the copy made on a big-endian host
    return WavSpan(start_sample=start_sample, end_sample=end_sample, source_samples=data.samples, samples=samples)
