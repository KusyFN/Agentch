"""Issue #66 building block: per-block commitments for a canonical chunk WAV (library only, not wired in).

Every WAV here is synthetic random int16 PCM written by the real chunk writer (`write_wav_slice`). No recording,
person, model, network, database or secret is involved. The tests check that a span is returned only when every
block it overlaps matches the commitments made right after writing, that the samples come from those checked bytes,
and that the reads stay bounded.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from agentch import wav_block_commitments as wbc
from agentch.audio import PcmAudio, write_wav_slice
from agentch.wav_span import MAX_SPAN_MS, WavSpan, read_wav_span_from_descriptor

RATE = 16_000
# 9.27 s, a whole number of ms because write_wav_slice takes ms. The last block is partial for every block size.
TOTAL = 9 * RATE + 4_320
CONTEXT = b"\x0cchunk-test-a\x00\x00\x00\x03"
OTHER_CONTEXT = b"\x0cchunk-test-b\x00\x00\x00\x03"
BLOCK_SIZES = (wbc.MIN_BLOCK_SAMPLES, wbc.DEFAULT_BLOCK_SAMPLES, wbc.MAX_BLOCK_SAMPLES)


def _samples(seed: int, count: int = TOTAL) -> np.ndarray:
    return np.random.default_rng(seed).integers(-32768, 32768, count, dtype=np.int16)


def _write_chunk(path: Path, samples: np.ndarray) -> Path:
    write_wav_slice(path, PcmAudio(samples=samples, sample_rate=RATE), 0, len(samples) * 1000 // RATE)
    return path


@pytest.fixture
def original(tmp_path: Path) -> np.ndarray:
    samples = _samples(1)
    _write_chunk(tmp_path / "0000.wav", samples)
    return samples


@pytest.fixture
def chunk(tmp_path: Path, original: np.ndarray) -> Iterator[int]:
    fd = os.open(tmp_path / "0000.wav", os.O_RDONLY)
    try:
        yield fd
    finally:
        os.close(fd)


def _commit(fd: int, block: int = wbc.DEFAULT_BLOCK_SAMPLES, context: bytes = CONTEXT) -> wbc.BlockCommitments:
    return wbc.commit_wav_blocks(fd, expected_samples=TOTAL, context=context, block_samples=block)


def _read(fd: int, commitments: wbc.BlockCommitments, start_ms: int, end_ms: int, *,
          context: bytes = CONTEXT, expected: int = TOTAL) -> WavSpan:
    return wbc.read_committed_span(fd, commitments, expected_samples=expected, context=context,
                                   start_ms=start_ms, end_ms=end_ms)


def _rewrite(path: Path, offset: int, data: bytes) -> None:
    """Changes bytes in place, keeping the file and its size (an in-place edit of an installed chunk)."""
    with open(path, "r+b") as file:
        file.seek(offset)
        file.write(data)


def _flip_sample(path: Path, sample_index: int) -> None:
    offset = wbc.WAV_HEADER_BYTES + 2 * sample_index
    with open(path, "rb") as file:
        file.seek(offset)
        byte = file.read(1)
    _rewrite(path, offset, bytes([byte[0] ^ 0x01]))


def _code(excinfo: pytest.ExceptionInfo[wbc.BlockCommitmentError]) -> str:
    return excinfo.value.code


# --- success ---------------------------------------------------------------------------------------------------


def test_canonical_header_is_exactly_what_the_chunk_writer_produces(tmp_path: Path, chunk: int) -> None:
    head = (tmp_path / "0000.wav").read_bytes()[: wbc.WAV_HEADER_BYTES]
    assert head == wbc.canonical_header(TOTAL)


@pytest.mark.parametrize("block", BLOCK_SIZES)
@pytest.mark.parametrize(
    ("start_ms", "end_ms"),
    [
        (0, 1),                      # first sample range of the first block
        (900, 3_100),                # crosses block boundaries
        (2_000, 4_000),              # starts and ends on 1 s / 2 s boundaries
        (8_100, TOTAL * 1000 // RATE),  # through the partial tail block up to the last sample
        (0, MAX_SPAN_MS - 6_000),    # long span
    ],
)
def test_returns_exact_samples_from_the_checked_blocks(chunk: int, original: np.ndarray, block: int,
                                                       start_ms: int, end_ms: int) -> None:
    span = _read(chunk, _commit(chunk, block), start_ms, end_ms)

    first, last = start_ms * RATE // 1000, end_ms * RATE // 1000
    assert (span.start_sample, span.end_sample, span.source_samples) == (first, last, TOTAL)
    assert span.samples.dtype == np.int16 and not span.samples.flags.writeable
    np.testing.assert_array_equal(span.samples, original[first:last])
    reference = read_wav_span_from_descriptor(chunk, start_ms, end_ms)  # same result as the existing reader
    np.testing.assert_array_equal(span.samples, reference.samples)


def test_commitments_round_trip_through_the_explicit_format_and_hide_digests(chunk: int) -> None:
    commitments = _commit(chunk, wbc.MIN_BLOCK_SAMPLES)
    encoded = commitments.encode()

    assert len(encoded) == 26 + 10 * wbc.DIGEST_BYTES  # 10 blocks of 1 s for 9.27 s
    assert wbc.BlockCommitments.decode(encoded) == commitments
    assert commitments.digests[0].hex() not in repr(commitments)


def test_commitments_are_deterministic_and_bound_to_context(chunk: int) -> None:
    assert _commit(chunk) == _commit(chunk)
    assert set(_commit(chunk).digests).isdisjoint(_commit(chunk, context=OTHER_CONTEXT).digests)


# --- the case this exists for: a same-sized canonical WAV ------------------------------------------------------


def test_same_sized_canonical_replacement_is_refused(tmp_path: Path, chunk: int) -> None:
    commitments = _commit(chunk)
    swapped = _write_chunk(tmp_path / "swapped.wav", _samples(2))
    assert swapped.stat().st_size == (tmp_path / "0000.wav").stat().st_size

    fd = os.open(swapped, os.O_RDONLY)
    try:
        read_wav_span_from_descriptor(fd, 1_000, 2_000)  # the plain reader cannot tell the difference
        with pytest.raises(wbc.BlockCommitmentError) as excinfo:
            _read(fd, commitments, 1_000, 2_000)
    finally:
        os.close(fd)
    assert _code(excinfo) == "content_mismatch"


# --- changed bytes ---------------------------------------------------------------------------------------------

BLOCK = wbc.DEFAULT_BLOCK_SAMPLES
SPAN_MS = (2_500, 5_000)  # samples 40000..80000: overlaps blocks 1 and 2 (32000..96000)


@pytest.mark.parametrize(
    "sample_index",
    [
        50_000,                # inside the span
        32_000,                # first sample of the first overlapped block, before the span
        39_999,                # just before the span, same block
        80_000,                # just after the span, same block
        95_999,                # last sample of the last overlapped block
    ],
)
def test_changed_byte_in_an_overlapped_block_is_refused(tmp_path: Path, chunk: int, sample_index: int) -> None:
    commitments = _commit(chunk, BLOCK)
    _flip_sample(tmp_path / "0000.wav", sample_index)

    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _read(chunk, commitments, *SPAN_MS)
    assert _code(excinfo) == "content_mismatch"


@pytest.mark.parametrize("sample_index", [31_999, 96_000])
def test_blocks_outside_the_span_are_not_checked(tmp_path: Path, chunk: int, original: np.ndarray,
                                                 sample_index: int) -> None:
    """Documented scope: only overlapped blocks are read, so a change one sample past them is not seen."""
    commitments = _commit(chunk, BLOCK)
    _flip_sample(tmp_path / "0000.wav", sample_index)

    span = _read(chunk, commitments, *SPAN_MS)
    np.testing.assert_array_equal(span.samples, original[40_000:80_000])


def test_changed_tail_partial_block_is_refused(tmp_path: Path, chunk: int) -> None:
    commitments = _commit(chunk, BLOCK)
    _flip_sample(tmp_path / "0000.wav", TOTAL - 1)

    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _read(chunk, commitments, 8_500, 9_000)
    assert _code(excinfo) == "content_mismatch"


def test_changed_header_is_refused(tmp_path: Path, chunk: int) -> None:
    commitments = _commit(chunk)
    _rewrite(tmp_path / "0000.wav", 24, (8_000).to_bytes(4, "little"))  # sample rate field

    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _read(chunk, commitments, *SPAN_MS)
    assert _code(excinfo) == "layout_mismatch"


def test_reordered_blocks_in_the_file_are_refused(tmp_path: Path, chunk: int, original: np.ndarray) -> None:
    commitments = _commit(chunk, BLOCK)
    second, third = slice(BLOCK, 2 * BLOCK), slice(2 * BLOCK, 3 * BLOCK)
    reordered = original.copy()
    reordered[second], reordered[third] = original[third], original[second]
    _rewrite(tmp_path / "0000.wav", wbc.WAV_HEADER_BYTES, reordered.astype("<i2").tobytes())

    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _read(chunk, commitments, *SPAN_MS)
    assert _code(excinfo) == "content_mismatch"


def test_reordered_digests_are_refused(chunk: int) -> None:
    commitments = _commit(chunk, BLOCK)
    digests = list(commitments.digests)
    digests[1], digests[2] = digests[2], digests[1]
    reordered = wbc.BlockCommitments(total_samples=TOTAL, block_samples=BLOCK, digests=tuple(digests))

    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _read(chunk, reordered, *SPAN_MS)
    assert _code(excinfo) == "content_mismatch"


# --- foreign commitments and mismatched length ----------------------------------------------------------------


def test_commitments_under_another_context_are_refused(chunk: int) -> None:
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _read(chunk, _commit(chunk), *SPAN_MS, context=OTHER_CONTEXT)
    assert _code(excinfo) == "content_mismatch"


def test_commitments_of_another_chunk_of_the_same_length_are_refused(tmp_path: Path, chunk: int) -> None:
    other = _write_chunk(tmp_path / "0001.wav", _samples(3))
    fd = os.open(other, os.O_RDONLY)
    try:
        foreign = _commit(fd)
    finally:
        os.close(fd)

    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _read(chunk, foreign, *SPAN_MS)
    assert _code(excinfo) == "content_mismatch"


def test_commitments_with_another_block_size_are_refused(chunk: int) -> None:
    one_second = _commit(chunk, wbc.MIN_BLOCK_SAMPLES)
    relabelled = wbc.BlockCommitments(total_samples=TOTAL, block_samples=wbc.MAX_BLOCK_SAMPLES,
                                      digests=one_second.digests[:3])
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _read(chunk, relabelled, 0, 1_000)
    assert _code(excinfo) == "content_mismatch"


def test_mismatched_lengths_are_refused(tmp_path: Path, chunk: int) -> None:
    commitments = _commit(chunk)
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _read(chunk, commitments, *SPAN_MS, expected=TOTAL - 1)  # caller's record differs from the commitments
    assert _code(excinfo) == "layout_mismatch"
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        wbc.commit_wav_blocks(chunk, expected_samples=TOTAL + 1, context=CONTEXT)  # file differs from the plan
    assert _code(excinfo) == "layout_mismatch"

    longer = _write_chunk(tmp_path / "longer.wav", _samples(4, TOTAL + RATE))
    fd = os.open(longer, os.O_RDONLY)
    try:
        with pytest.raises(wbc.BlockCommitmentError) as excinfo:
            _read(fd, commitments, *SPAN_MS)  # commitments and record agree, the file does not
    finally:
        os.close(fd)
    assert _code(excinfo) == "layout_mismatch"


def test_truncated_file_is_refused(tmp_path: Path, chunk: int) -> None:
    commitments = _commit(chunk)
    os.truncate(tmp_path / "0000.wav", wbc.WAV_HEADER_BYTES + 2 * (TOTAL - 1))
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _read(chunk, commitments, *SPAN_MS)
    assert _code(excinfo) == "layout_mismatch"


# --- malformed input -------------------------------------------------------------------------------------------


def _encoded(chunk: int) -> bytes:
    return _commit(chunk, wbc.MIN_BLOCK_SAMPLES).encode()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: b"XXXX" + raw[4:],                                   # unknown magic
        lambda raw: raw[:4] + (2).to_bytes(2, "little") + raw[6:],       # unknown version
        lambda raw: raw[:-1],                                            # truncated digest
        lambda raw: raw + b"\x00" * wbc.DIGEST_BYTES,                    # extra digest
        lambda raw: raw[:22] + (11).to_bytes(4, "little") + raw[26:] + b"\x00" * 32,  # count is not ceil(total/block)
        lambda raw: raw[:18] + (RATE // 2).to_bytes(4, "little") + raw[22:],  # block shorter than 1 s
        lambda raw: raw[:22] + (2**32 - 1).to_bytes(4, "little") + raw[26:],  # huge declared count
        lambda raw: raw[:10] + (0).to_bytes(8, "little") + raw[18:],     # zero samples
        lambda raw: b"",
    ],
)
def test_malformed_encodings_are_refused(chunk: int, mutate) -> None:
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        wbc.BlockCommitments.decode(mutate(_encoded(chunk)))
    assert _code(excinfo) == "malformed_commitments"


def test_oversized_encoding_is_refused_before_parsing() -> None:
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        wbc.BlockCommitments.decode(b"\x00" * (wbc.MAX_ENCODED_BYTES + 1))
    assert _code(excinfo) == "malformed_commitments"


@pytest.mark.parametrize(
    "fields",
    [
        {"block_samples": 5 * RATE},
        {"digests": ()},
        {"digests": (b"\x00" * 31,) * 5},
        {"digests": [b"\x00" * 32] * 5},
        {"total_samples": True},
        {"format_version": 2},
        {"sample_rate": 8_000},
    ],
)
def test_malformed_structures_are_refused(fields: dict) -> None:
    base = {"total_samples": TOTAL, "block_samples": BLOCK, "digests": (b"\x00" * 32,) * 5}
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        wbc.BlockCommitments(**{**base, **fields})
    assert _code(excinfo) == "malformed_commitments"


@pytest.mark.parametrize(
    "call",
    [
        lambda fd, c: _read(fd, c, 0, 1_000, context=b""),
        lambda fd, c: _read(fd, c, 0, 1_000, context=b"x" * (wbc.MAX_CONTEXT_BYTES + 1)),
        lambda fd, c: _read(fd, c, 0, 1_000, context="text"),
        lambda fd, c: _read(fd, c, 0, MAX_SPAN_MS + 1),
        lambda fd, c: _read(fd, c, 9_000, 9_500),  # ends after the chunk; never clamped
        lambda fd, c: _read(fd, c, 1_000, 1_000),
        lambda fd, c: wbc.commit_wav_blocks(fd, expected_samples=TOTAL, context=CONTEXT, block_samples=RATE - 1),
        lambda fd, c: wbc.commit_wav_blocks(fd, expected_samples=0, context=CONTEXT),
        lambda fd, c: wbc.commit_wav_blocks(-1, expected_samples=TOTAL, context=CONTEXT),
    ],
)
def test_invalid_requests_are_refused(chunk: int, call) -> None:
    commitments = _commit(chunk)
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        call(chunk, commitments)
    assert _code(excinfo) == "invalid_request"


def test_non_regular_file_is_refused(tmp_path: Path) -> None:
    fd = os.open(tmp_path, os.O_RDONLY)
    try:
        with pytest.raises(wbc.BlockCommitmentError) as excinfo:
            wbc.commit_wav_blocks(fd, expected_samples=TOTAL, context=CONTEXT)
    finally:
        os.close(fd)
    assert _code(excinfo) == "source_unavailable"


def test_errors_do_not_reveal_context_digests_or_paths(tmp_path: Path, chunk: int) -> None:
    commitments = _commit(chunk)
    _flip_sample(tmp_path / "0000.wav", 50_000)
    with pytest.raises(wbc.BlockCommitmentError) as excinfo:
        _read(chunk, commitments, *SPAN_MS)
    message = str(excinfo.value)
    assert "chunk-test" not in message and str(tmp_path) not in message
    assert all(digest.hex()[:16] not in message for digest in commitments.digests)


# --- bounded, one-pass reading without a reopen ---------------------------------------------------------------


def _record_preads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    calls: list[tuple[int, int]] = []
    real = os.pread

    def recording(fd: int, size: int, offset: int) -> bytes:
        calls.append((size, offset))
        return real(fd, size, offset)

    monkeypatch.setattr(wbc.os, "pread", recording)
    return calls


@pytest.mark.parametrize("block", BLOCK_SIZES)
def test_commit_reads_each_byte_once_in_bounded_blocks(monkeypatch: pytest.MonkeyPatch, chunk: int,
                                                       block: int) -> None:
    calls = _record_preads(monkeypatch)
    _commit(chunk, block)

    assert max(size for size, _ in calls) <= 2 * block
    data_reads = sorted((offset, size) for size, offset in calls if offset >= wbc.WAV_HEADER_BYTES)
    assert sum(size for _, size in data_reads) == 2 * TOTAL
    assert all(a + n == b for (a, n), (b, _) in zip(data_reads, data_reads[1:]))  # contiguous, no overlap


def test_span_read_is_bounded_by_the_span_plus_two_blocks(monkeypatch: pytest.MonkeyPatch, chunk: int) -> None:
    commitments = _commit(chunk, wbc.MAX_BLOCK_SAMPLES)
    calls = _record_preads(monkeypatch)
    _read(chunk, commitments, 3_000, 3_000 + MAX_SPAN_MS - 9_000)

    data_bytes = sum(size for size, offset in calls if offset >= wbc.WAV_HEADER_BYTES)
    assert data_bytes <= 2 * ((MAX_SPAN_MS - 9_000) * RATE // 1000 + 2 * wbc.MAX_BLOCK_SAMPLES)


def test_returned_samples_come_from_the_checked_bytes_not_a_later_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, chunk: int, original: np.ndarray,
) -> None:
    """The file is overwritten right after the one data read; the result must still be the checked content."""
    commitments = _commit(chunk, BLOCK)
    real = os.pread

    def then_overwrite(fd: int, size: int, offset: int) -> bytes:
        data = real(fd, size, offset)
        if offset >= wbc.WAV_HEADER_BYTES:
            _rewrite(tmp_path / "0000.wav", wbc.WAV_HEADER_BYTES, _samples(5).astype("<i2").tobytes())
        return data

    def no_open(*args, **kwargs):
        raise AssertionError("the span must not be read by reopening the file")

    monkeypatch.setattr(wbc.os, "pread", then_overwrite)
    monkeypatch.setattr(wbc.os, "open", no_open)
    span = _read(chunk, commitments, *SPAN_MS)
    np.testing.assert_array_equal(span.samples, original[40_000:80_000])


def test_descriptor_offset_and_ownership_are_left_to_the_caller(chunk: int) -> None:
    os.lseek(chunk, 7, os.SEEK_SET)
    _read(chunk, _commit(chunk), *SPAN_MS)
    assert os.lseek(chunk, 0, os.SEEK_CUR) == 7  # pread only; the descriptor is still open
