"""Bounded-memory streaming of decoded PCM from an ffmpeg subprocess (v0.2, Issue #18).

This is decoder *transport* only. The production worker consumes it through
:mod:`agentch.streaming_chunks` (two sequential passes: analysis, then chunk writing);
``FfmpegDecoder.decode`` (whole recording in memory) remains only for an optional diarizer.

Guarantees of :class:`PcmBlockStream`:

* Uses exactly ``FfmpegDecoder.command(path)`` (16 kHz mono s16le on stdout, file-only
  protocol and format whitelists, single-threaded), via :func:`open_ffmpeg_pcm_stream`.
* Never retains the whole PCM: memory is one fixed ``block_samples`` buffer plus the
  copy handed to the caller. Each ``os.read`` asks for at most ``read_size_bytes``
  and never more than the space left in the current block.
* Partial and odd-sized pipe reads are accumulated into the block buffer, so sample
  alignment and the source-sample offset (``PcmBlock.start_sample``) are deterministic
  regardless of how the kernel splits the pipe data.
* ``max_samples`` is explicit; one sample beyond it kills the process and raises
  :class:`AudioTooLongError`.
* An idle timeout (no bytes from ffmpeg; time the consumer spends between blocks is
  not counted) and an absolute wall-clock timeout (counted from process start,
  including consumer time) both kill the process.
* Stdout EOF and process exit are checked separately: EOF followed by exit 0 is
  success; a nonzero exit, a signal death, a trailing odd byte, or no samples at all
  are distinct errors.
* The process is killed (if still running), its pipe closed and it is reaped on normal
  completion, on error, on timeout and on context-manager exit or explicit ``close()``.
  Consumers must use the context manager so early breaks reap the process promptly.
  No threads are used.

Contract for consumers: full blocks are yielded as soon as they are filled, *before*
the decoder's exit status is known, so they are provisional. Nothing derived from
them (chunks, transcripts) may be published until iteration finishes without an
exception, at which point ``stream.summary`` is set. The trailing partial block is
yielded only after EOF and a clean exit have been verified.

POSIX only (Linux, macOS): it relies on ``selectors`` over a non-blocking pipe.
"""

from __future__ import annotations

import os
import selectors
import subprocess
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agentch.audio import (
    TARGET_SAMPLE_RATE,
    AudioDecodeError,
    AudioTooLongError,
    DecoderUnavailableError,
    FfmpegDecoder,
)

BYTES_PER_SAMPLE = 2  # s16le mono
DEFAULT_BLOCK_SAMPLES = TARGET_SAMPLE_RATE  # 1 s = 32 kB per block
DEFAULT_READ_SIZE_BYTES = 64 * 1024
# How long close() waits for a killed process to be reaped before giving up.
KILL_WAIT_SECONDS = 5.0


class DecoderTimeoutError(DecoderUnavailableError):
    """The decoder was idle too long or exceeded its absolute time budget."""

    def __init__(self, kind: str, seconds: float) -> None:
        super().__init__(f"ffmpeg {kind} timeout after {seconds:.1f}s")
        self.kind = kind  # "idle" or "absolute"


class DecoderExitError(AudioDecodeError):
    """ffmpeg closed stdout and exited with a nonzero status."""

    def __init__(self, returncode: int) -> None:
        super().__init__(f"ffmpeg could not decode the audio (exit {returncode})")
        self.returncode = returncode


class DecoderKilledError(DecoderUnavailableError):
    """ffmpeg was terminated by a signal (e.g. OOM killer); operational, may be retried."""

    def __init__(self, signal_number: int) -> None:
        super().__init__(f"ffmpeg was terminated by signal {signal_number}")
        self.signal_number = signal_number


class TruncatedPcmError(AudioDecodeError):
    """ffmpeg exited cleanly but its output ended inside a sample (odd byte count)."""


class EmptyPcmError(AudioDecodeError):
    """ffmpeg exited cleanly but produced no samples."""


@dataclass(frozen=True)
class PcmBlock:
    start_sample: int  # offset in the decoded source timeline, in samples
    samples: np.ndarray  # mono int16, owned by the caller (a copy)
    sample_rate: int = TARGET_SAMPLE_RATE

    @property
    def end_sample(self) -> int:
        return self.start_sample + len(self.samples)

    @property
    def start_ms(self) -> int:
        return self.start_sample * 1000 // self.sample_rate


@dataclass(frozen=True)
class PcmStreamSummary:
    """Set only after EOF, a clean exit and all integrity checks passed."""

    total_samples: int
    block_count: int
    sample_rate: int = TARGET_SAMPLE_RATE


class PcmBlockStream:
    """Context manager that runs a decoder command and yields fixed-size PCM blocks."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        max_samples: int,
        idle_timeout_seconds: float,
        absolute_timeout_seconds: float,
        block_samples: int = DEFAULT_BLOCK_SAMPLES,
        read_size_bytes: int = DEFAULT_READ_SIZE_BYTES,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> None:
        if os.name != "posix":
            raise NotImplementedError("PcmBlockStream requires a POSIX platform (Linux or macOS)")
        if max_samples <= 0 or block_samples <= 0:
            raise ValueError("max_samples and block_samples must be positive")
        if read_size_bytes < BYTES_PER_SAMPLE:
            raise ValueError("read_size_bytes must be at least one sample")
        if idle_timeout_seconds <= 0 or absolute_timeout_seconds <= 0:
            raise ValueError("timeouts must be positive")
        self._command = list(command)
        self._max_samples = max_samples
        self._idle = float(idle_timeout_seconds)
        self._absolute = float(absolute_timeout_seconds)
        self._block_samples = block_samples
        self._block_bytes = block_samples * BYTES_PER_SAMPLE
        self._read_size = read_size_bytes
        self._sample_rate = sample_rate

        self._proc: subprocess.Popen[bytes] | None = None
        self._selector: selectors.BaseSelector | None = None
        self._started_at = 0.0
        self._iterated = False
        self._closed = False

        self.summary: PcmStreamSummary | None = None
        # Instrumentation for bounded-memory assertions.
        self.max_read_bytes = 0
        self.read_calls = 0

    @property
    def command(self) -> list[str]:
        return list(self._command)

    @property
    def block_bytes(self) -> int:
        return self._block_bytes

    @property
    def returncode(self) -> int | None:
        return None if self._proc is None else self._proc.returncode

    @property
    def pid(self) -> int | None:
        return None if self._proc is None else self._proc.pid

    # -- lifecycle -----------------------------------------------------------------

    def start(self) -> PcmBlockStream:
        if self._proc is not None or self._closed:
            raise RuntimeError("stream already started")
        try:
            self._proc = subprocess.Popen(
                self._command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                # Discarded: stderr can echo paths and container metadata.
                stderr=subprocess.DEVNULL,
                bufsize=0,
                close_fds=True,
            )
        except FileNotFoundError as exc:
            self._closed = True
            raise DecoderUnavailableError("ffmpeg executable not found at the configured path") from exc
        self._started_at = time.monotonic()
        try:
            assert self._proc.stdout is not None
            fd = self._proc.stdout.fileno()
            os.set_blocking(fd, False)
            self._selector = selectors.DefaultSelector()
            self._selector.register(fd, selectors.EVENT_READ)
        except BaseException:
            self.close()
            raise
        return self

    def __enter__(self) -> PcmBlockStream:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Kill (if running), close the pipe and reap. Idempotent and safe on any path."""
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        if self._selector is not None:
            self._selector.close()
            self._selector = None
        if proc is not None:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.returncode is None:
                try:
                    proc.wait(timeout=KILL_WAIT_SECONDS)
                except subprocess.TimeoutExpired:
                    pass  # unkillable (e.g. uninterruptible I/O); nothing more can be done here

    # -- iteration -----------------------------------------------------------------

    def blocks(self) -> Iterator[PcmBlock]:
        if self._proc is None or self._closed:
            raise RuntimeError("stream is not active; use it as a context manager")
        if self._iterated:
            raise RuntimeError("blocks() can only be iterated once")
        self._iterated = True
        return self._iterate()

    def __iter__(self) -> Iterator[PcmBlock]:
        return self.blocks()

    def _iterate(self) -> Iterator[PcmBlock]:
        proc = self._proc
        selector = self._selector
        assert proc is not None and proc.stdout is not None and selector is not None
        fd = proc.stdout.fileno()
        buffer = bytearray(self._block_bytes)
        view = memoryview(buffer)
        filled = 0
        total_bytes = 0
        max_bytes = self._max_samples * BYTES_PER_SAMPLE
        next_start = 0
        block_count = 0
        deadline = self._started_at + self._absolute
        last_progress = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                if now >= deadline:
                    raise DecoderTimeoutError("absolute", self._absolute)
                idle_deadline = last_progress + self._idle
                if now >= idle_deadline:
                    raise DecoderTimeoutError("idle", self._idle)
                if not selector.select(min(deadline, idle_deadline) - now):
                    continue  # the top of the loop decides which timeout fired
                want = min(self._read_size, self._block_bytes - filled)
                try:
                    chunk = os.read(fd, want)
                except BlockingIOError:
                    continue
                if not chunk:
                    break  # EOF on stdout; exit status is checked below
                size = len(chunk)
                self.read_calls += 1
                self.max_read_bytes = max(self.max_read_bytes, size)
                total_bytes += size
                if total_bytes > max_bytes:
                    raise AudioTooLongError(f"decoded audio is longer than {self._max_samples} samples")
                view[filled : filled + size] = chunk
                filled += size
                last_progress = time.monotonic()
                if filled == self._block_bytes:
                    block = self._make_block(buffer, filled, next_start)
                    next_start += self._block_samples
                    block_count += 1
                    filled = 0
                    yield block
                    last_progress = time.monotonic()  # consumer time is not decoder idleness

            self._wait_for_exit(proc, deadline)
            if filled % BYTES_PER_SAMPLE:
                raise TruncatedPcmError("decoded audio ends inside a sample (odd byte count)")
            if total_bytes == 0:
                raise EmptyPcmError("decoded audio contains no samples")
            final = self._make_block(buffer, filled, next_start) if filled else None
            self.summary = PcmStreamSummary(
                total_samples=total_bytes // BYTES_PER_SAMPLE,
                block_count=block_count + (1 if final is not None else 0),
                sample_rate=self._sample_rate,
            )
            if final is not None:
                yield final
        finally:
            view.release()
            self.close()

    def _wait_for_exit(self, proc: subprocess.Popen[bytes], deadline: float) -> None:
        remaining = min(deadline - time.monotonic(), self._idle)
        try:
            returncode = proc.wait(timeout=max(remaining, 0.0))
        except subprocess.TimeoutExpired:
            kind = "absolute" if time.monotonic() >= deadline else "idle"
            raise DecoderTimeoutError(kind, self._absolute if kind == "absolute" else self._idle) from None
        if returncode < 0:
            raise DecoderKilledError(-returncode)
        if returncode != 0:
            raise DecoderExitError(returncode)

    def _make_block(self, buffer: bytearray, filled: int, start_sample: int) -> PcmBlock:
        count = filled // BYTES_PER_SAMPLE
        samples = np.frombuffer(buffer, dtype="<i2", count=count).astype(np.int16, copy=True)
        return PcmBlock(start_sample=start_sample, samples=samples, sample_rate=self._sample_rate)


def open_ffmpeg_pcm_stream(
    decoder: FfmpegDecoder,
    path: Path,
    *,
    max_samples: int,
    idle_timeout_seconds: float,
    absolute_timeout_seconds: float,
    block_samples: int = DEFAULT_BLOCK_SAMPLES,
    read_size_bytes: int = DEFAULT_READ_SIZE_BYTES,
) -> PcmBlockStream:
    """Build a (not yet started) stream over the production ffmpeg command for ``path``.

    ``max_samples`` is explicit and independent of the decoder's ``-t`` cap; callers
    should pass at most ``max_duration_seconds * TARGET_SAMPLE_RATE``.
    """
    return PcmBlockStream(
        decoder.command(path),
        max_samples=max_samples,
        idle_timeout_seconds=idle_timeout_seconds,
        absolute_timeout_seconds=absolute_timeout_seconds,
        block_samples=block_samples,
        read_size_bytes=read_size_bytes,
        sample_rate=TARGET_SAMPLE_RATE,
    )
