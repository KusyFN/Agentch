"""Bounded-memory PCM transport (agentch.streaming_pcm). Not a worker integration test."""

from __future__ import annotations

import math
import os
import shutil
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from agentch.audio import TARGET_SAMPLE_RATE, AudioTooLongError, DecoderUnavailableError, FfmpegDecoder
from agentch.streaming_pcm import (
    DecoderExitError,
    DecoderKilledError,
    DecoderTimeoutError,
    EmptyPcmError,
    PcmBlockStream,
    TruncatedPcmError,
    open_ffmpeg_pcm_stream,
)

pytestmark = pytest.mark.skipif(os.name != "posix", reason="streaming PCM transport is POSIX-only")

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not installed")


def _child(script: str, *args: object) -> list[str]:
    return [sys.executable, "-I", "-c", script, *map(str, args)]


def _stream(command: list[str], **overrides: object) -> PcmBlockStream:
    options: dict[str, object] = {
        "max_samples": 10_000_000,
        "idle_timeout_seconds": 5.0,
        "absolute_timeout_seconds": 20.0,
        "block_samples": 1000,
        "read_size_bytes": 4096,
    }
    options.update(overrides)
    return PcmBlockStream(command, **options)  # type: ignore[arg-type]


def _assert_reaped(stream: PcmBlockStream) -> None:
    assert stream.returncode is not None, "decoder process was not reaped"


# --- fake decoder children -------------------------------------------------------

WRITE_THEN_EXIT = r"""
import sys
data = bytes.fromhex(sys.argv[1]); code = int(sys.argv[2])
sys.stdout.buffer.write(data); sys.stdout.buffer.flush()
sys.exit(code)
"""

# Streams `total` bytes of the pattern sample[i] = i mod 65536 (u16 LE) in irregular,
# mostly odd-sized writes, so the reader sees partial samples at arbitrary positions.
STRESS = r"""
import sys
from array import array
total = int(sys.argv[1])
period = array("H", range(65536))
if sys.byteorder != "little":
    period.byteswap()
period = period.tobytes()
sizes = (1, 3, 4097, 65537, 7, 131071, 2, 999)
out = sys.stdout.buffer
sent = 0
i = 0
while sent < total:
    n = min(sizes[i % len(sizes)], total - sent)
    start = sent % len(period)
    piece = (period[start:] + period)[:n] if start + n > len(period) else period[start:start + n]
    out.write(piece); out.flush()
    sent += n; i += 1
"""


def test_stress_stream_is_bounded_aligned_and_contiguous() -> None:
    total_bytes = 32 * 1024 * 1024 + 1234  # ~17 min of audio, streamed, never stored
    block_samples = 4000
    read_size = 4096
    stream = _stream(
        _child(STRESS, total_bytes), block_samples=block_samples, read_size_bytes=read_size,
        max_samples=total_bytes // 2, absolute_timeout_seconds=120.0,
    )
    expected_next = 0
    blocks = 0
    with stream:
        for block in stream:
            assert block.start_sample == expected_next
            assert block.samples.dtype == np.int16
            assert len(block.samples) <= block_samples
            expected = (np.arange(block.start_sample, block.end_sample) % 65536).astype(np.uint16).view(np.int16)
            assert np.array_equal(block.samples, expected)
            expected_next = block.end_sample
            blocks += 1
            if expected_next < total_bytes // 2:
                assert len(block.samples) == block_samples  # only the final block may be short
    assert stream.summary is not None
    assert stream.summary.total_samples == total_bytes // 2 == expected_next
    assert stream.summary.block_count == blocks == math.ceil((total_bytes // 2) / block_samples)
    assert 0 < stream.max_read_bytes <= min(read_size, stream.block_bytes)
    assert stream.read_calls >= (total_bytes // read_size)
    _assert_reaped(stream)


def test_partial_final_block_only_after_clean_exit() -> None:
    data = np.arange(2500, dtype="<i2").tobytes()
    with _stream(_child(WRITE_THEN_EXIT, data.hex(), 0)) as stream:
        blocks = list(stream)
    assert [b.start_sample for b in blocks] == [0, 1000, 2000]
    assert len(blocks[-1].samples) == 500
    assert np.array_equal(np.concatenate([b.samples for b in blocks]), np.arange(2500, dtype=np.int16))
    assert stream.summary is not None and stream.summary.total_samples == 2500
    assert blocks[2].start_ms == 125


def test_nonzero_exit_is_distinct_and_withholds_final_block() -> None:
    data = np.arange(1500, dtype="<i2").tobytes()
    seen = []
    with _stream(_child(WRITE_THEN_EXIT, data.hex(), 3)) as stream:
        with pytest.raises(DecoderExitError) as info:
            for block in stream:
                seen.append(block.start_sample)
    assert info.value.returncode == 3
    assert seen == [0]  # full block was provisional; the 500-sample tail was never yielded
    assert stream.summary is None
    _assert_reaped(stream)


def test_odd_trailing_byte_is_truncation_not_silent_drop() -> None:
    data = np.arange(10, dtype="<i2").tobytes() + b"\x01"
    with _stream(_child(WRITE_THEN_EXIT, data.hex(), 0)) as stream:
        with pytest.raises(TruncatedPcmError):
            list(stream)
    assert stream.summary is None


def test_empty_output_is_an_error() -> None:
    with _stream(_child(WRITE_THEN_EXIT, "", 0)) as stream:
        with pytest.raises(EmptyPcmError):
            list(stream)


def test_signal_death_is_operational() -> None:
    script = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
    with _stream(_child(script)) as stream:
        with pytest.raises(DecoderKilledError):
            list(stream)


def test_max_samples_kills_decoder() -> None:
    with _stream(_child(STRESS, 10_000_000), max_samples=5000) as stream:
        with pytest.raises(AudioTooLongError):
            list(stream)
    _assert_reaped(stream)
    assert stream.max_read_bytes <= 4096


def test_idle_timeout_kills_silent_decoder() -> None:
    started = time.monotonic()
    with _stream(_child("import time; time.sleep(60)"), idle_timeout_seconds=0.3) as stream:
        with pytest.raises(DecoderTimeoutError) as info:
            list(stream)
    assert info.value.kind == "idle"
    assert time.monotonic() - started < 10
    _assert_reaped(stream)


def test_absolute_timeout_kills_trickling_decoder() -> None:
    script = "import sys, time\nwhile True:\n    sys.stdout.buffer.write(b'\\0\\0'); sys.stdout.buffer.flush(); time.sleep(0.02)"
    started = time.monotonic()
    with _stream(_child(script), idle_timeout_seconds=2.0, absolute_timeout_seconds=0.5) as stream:
        with pytest.raises(DecoderTimeoutError) as info:
            list(stream)
    assert info.value.kind == "absolute"
    assert time.monotonic() - started < 10
    _assert_reaped(stream)


def test_eof_without_exit_is_bounded() -> None:
    script = "import os, time; os.close(1); time.sleep(60)"
    started = time.monotonic()
    with _stream(_child(script), idle_timeout_seconds=0.3) as stream:
        with pytest.raises(DecoderTimeoutError):
            list(stream)
    assert time.monotonic() - started < 10
    _assert_reaped(stream)


def test_caller_break_inside_context_kills_and_reaps() -> None:
    with _stream(_child(STRESS, 50_000_000)) as stream:
        for _ in stream:
            break
    _assert_reaped(stream)
    assert stream.summary is None


def test_explicit_close_with_a_partial_iterator_reaps() -> None:
    stream = _stream(_child(STRESS, 50_000_000)).start()
    blocks = stream.blocks()
    next(blocks)
    stream.close()
    blocks.close()
    _assert_reaped(stream)


def test_close_before_iteration_reaps() -> None:
    stream = _stream(_child("import time; time.sleep(60)")).start()
    stream.close()
    stream.close()  # idempotent
    _assert_reaped(stream)


def test_missing_executable_is_operational(tmp_path: Path) -> None:
    with pytest.raises(DecoderUnavailableError):
        _stream([str(tmp_path / "no-such-ffmpeg")]).start()


def test_invalid_limits_rejected() -> None:
    for bad in ({"max_samples": 0}, {"block_samples": 0}, {"read_size_bytes": 1}, {"idle_timeout_seconds": 0}):
        with pytest.raises(ValueError):
            _stream(["true"], **bad)


# --- real ffmpeg on short synthetic media ------------------------------------------


def _write_wav(path: Path, seconds: float, rate: int, channels: int) -> None:
    t = np.arange(int(seconds * rate)) / rate
    tone = (8000 * np.sin(2 * np.pi * 440 * t)).astype("<i2")
    frames = np.repeat(tone[:, None], channels, axis=1).tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(frames)


def _decoder() -> FfmpegDecoder:
    assert FFMPEG is not None
    return FfmpegDecoder(FFMPEG, timeout_seconds=30.0, max_duration_seconds=60)


@needs_ffmpeg
def test_uses_production_command(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    stream = open_ffmpeg_pcm_stream(
        _decoder(), path, max_samples=60 * TARGET_SAMPLE_RATE, idle_timeout_seconds=5, absolute_timeout_seconds=30
    )
    assert stream.command == _decoder().command(path)


@needs_ffmpeg
@pytest.mark.parametrize(("rate", "channels"), [(16_000, 1), (44_100, 2)])
def test_matches_in_memory_decoder(tmp_path: Path, rate: int, channels: int) -> None:
    path = tmp_path / "tone.wav"
    _write_wav(path, 1.37, rate, channels)
    reference = _decoder().decode(path).samples
    stream = open_ffmpeg_pcm_stream(
        _decoder(), path, max_samples=60 * TARGET_SAMPLE_RATE,
        idle_timeout_seconds=10, absolute_timeout_seconds=30, block_samples=4000, read_size_bytes=1000,
    )
    with stream:
        blocks = list(stream)
    assert np.array_equal(np.concatenate([b.samples for b in blocks]), reference)
    assert [b.start_sample for b in blocks] == list(range(0, len(reference), 4000))
    assert stream.summary is not None and stream.summary.total_samples == len(reference)
    assert stream.max_read_bytes <= 1000
    _assert_reaped(stream)


@needs_ffmpeg
def test_real_ffmpeg_max_samples(tmp_path: Path) -> None:
    path = tmp_path / "tone.wav"
    _write_wav(path, 2.0, 16_000, 1)
    stream = open_ffmpeg_pcm_stream(
        _decoder(), path, max_samples=TARGET_SAMPLE_RATE, idle_timeout_seconds=10, absolute_timeout_seconds=30
    )
    with stream, pytest.raises(AudioTooLongError):
        list(stream)
    _assert_reaped(stream)


@needs_ffmpeg
def test_real_ffmpeg_garbage_input_exits_nonzero(tmp_path: Path) -> None:
    path = tmp_path / "garbage.wav"
    path.write_bytes(b"RIFF\x00\x00\x00\x00not really a wave file" * 10)
    stream = open_ffmpeg_pcm_stream(
        _decoder(), path, max_samples=TARGET_SAMPLE_RATE, idle_timeout_seconds=10, absolute_timeout_seconds=30
    )
    with stream, pytest.raises(DecoderExitError):
        list(stream)
    assert stream.summary is None
