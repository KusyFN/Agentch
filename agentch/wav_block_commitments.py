"""Per-block content commitments for one canonical chunk WAV (Issue #66 building block, not wired in).

Why: the voice reference probe (:mod:`agentch.voice_reference_probe`) can show that the file it opened is the file
named by the database and that it did not change while open, but it cannot tell the original chunk apart from a
same-sized canonical WAV that was installed before the first open. A later enrollment step can close that gap if the
worker records, right after writing each chunk, what the chunk's PCM bytes were. This module provides only the two
primitives for that; nothing in Agentch calls it, stores its output or exposes it yet.

* :func:`commit_wav_blocks` reads a finished chunk once, through a descriptor the caller holds, and returns
  :class:`BlockCommitments`: one SHA-256 digest per fixed-size block of 1 to 4 seconds of PCM.
* :func:`read_committed_span` reads only the blocks that overlap a requested span, checks each one against its
  recorded digest, and returns the span's samples cut from those same checked bytes. It never checks first and
  reads again afterwards, so a write between the check and the read cannot slip in.

Each block digest covers a fixed domain string, the format version, the sample rate, the chunk's total sample count,
the block size, the block index, the block's own sample count (the last block may be shorter), a caller-supplied
*context* and the block's raw little-endian PCM bytes. Therefore a block moved to another position, a commitment
made for another chunk or another context, a different total length and a changed byte anywhere inside an overlapped
block all fail. The 44-byte header has no free fields once the sample count is fixed, so it is compared byte for
byte with the header that the chunk writer produces instead of being hashed.

Limits of what this proves (also in docs/wav-block-commitments.md):

* It proves only that the bytes read now equal the bytes that were read when the commitments were made. It proves
  nothing about where those bytes came from. Commitments made from an already replaced file commit to the
  replacement, so there is no trust in recordings written before commitments existed (no backfill).
* The commitments and the context are only as trustworthy as where they are kept. Whoever can rewrite both the file
  and its commitments defeats the check. Protecting them (for example under a worker or database lease) is the
  caller's job, and nothing here guards a writable database.
* Blocks that do not overlap the span are not read or checked.

Memory and I/O: committing reads the file once, one block (at most 128,000 bytes) at a time. Reading a span reads
the span plus less than one block on each side, at most :data:`agentch.wav_span.MAX_SPAN_MS` plus two blocks
(608,000 bytes with the default 2 s blocks). Encoded commitments are bounded by :data:`MAX_ENCODED_BYTES`, and :meth:`BlockCommitments.decode`
checks the exact length before it allocates anything.

Errors are :class:`BlockCommitmentError` with one fixed ``code``; messages never contain paths, digests, context or
audio values.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import stat
import struct
from dataclasses import dataclass, field

import numpy as np

from agentch.pcm_windows import MAX_SOURCE_SAMPLES
from agentch.streaming_chunks import BYTES_PER_SAMPLE, WAV_HEADER_BYTES
from agentch.wav_span import SAMPLE_RATE, WavSpan, WavSpanError, _span_samples

FORMAT_VERSION = 1
# Fixed prefix used by nothing else, so a digest of this kind is never computed over the same input as another
# SHA-256 in Agentch (and a future version-2 domain will not accept version-1 digests).
DOMAIN = b"agentch.wav-block-commitment.v1\x00"
DIGEST_BYTES = 32  # SHA-256
MIN_BLOCK_SAMPLES = 1 * SAMPLE_RATE  # 1 s
MAX_BLOCK_SAMPLES = 4 * SAMPLE_RATE  # 4 s
DEFAULT_BLOCK_SAMPLES = 2 * SAMPLE_RATE  # 2 s: an at most 15 s span then reads at most 19 s of PCM
MAX_CONTEXT_BYTES = 256
MAX_COMMITTED_SAMPLES = MAX_SOURCE_SAMPLES  # the same ceiling the WAV span reader applies
MAX_BLOCKS = -(-MAX_COMMITTED_SAMPLES // MIN_BLOCK_SAMPLES)  # 64,800 for 18 h of 1 s blocks

# Encoded layout, little-endian: magic, format version, sample rate, total samples, block samples, block count,
# followed by block-count digests in block order.
_MAGIC = b"AWBC"
_ENCODED_HEAD = struct.Struct("<4sHIQII")
MAX_ENCODED_BYTES = _ENCODED_HEAD.size + MAX_BLOCKS * DIGEST_BYTES
# Fields hashed before the context and the PCM of every block.
_BLOCK_PREFIX = struct.Struct("<HIQIQIH")

ERROR_CODES = (
    "invalid_request",        # a bad argument: context, block size, sample count, span or descriptor
    "malformed_commitments",  # the commitments are not a valid version-1 structure
    "source_unavailable",     # the descriptor is not a readable regular file
    "layout_mismatch",        # size, header or sample count differs from the canonical chunk
    "source_changed",         # the file changed while the commitments were being made
    "content_mismatch",       # an overlapped block differs from its commitment (or the context differs)
)


class BlockCommitmentError(ValueError):
    """One fixed ``code`` from :data:`ERROR_CODES`. Messages never contain paths, digests, context or audio."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class BlockCommitments:
    """Version-1 commitments for one chunk. Immutable; ``digests`` is hidden from ``repr`` to keep it out of logs.

    Holds no context: the caller supplies the same context again when reading, so commitments made for another
    chunk fail even when they are structurally valid.
    """

    total_samples: int
    block_samples: int
    digests: tuple[bytes, ...] = field(repr=False)
    format_version: int = FORMAT_VERSION
    sample_rate: int = SAMPLE_RATE

    def __post_init__(self) -> None:
        if (not _is_int_in(self.format_version, FORMAT_VERSION, FORMAT_VERSION)
                or not _is_int_in(self.sample_rate, SAMPLE_RATE, SAMPLE_RATE)):
            raise _malformed("unsupported commitment version or sample rate")
        if not _is_int_in(self.block_samples, MIN_BLOCK_SAMPLES, MAX_BLOCK_SAMPLES):
            raise _malformed("block size is outside 1 to 4 seconds")
        if not _is_int_in(self.total_samples, 1, MAX_COMMITTED_SAMPLES):
            raise _malformed("total sample count is out of range")
        expected_count = _block_count(self.total_samples, self.block_samples)
        if not isinstance(self.digests, tuple) or len(self.digests) != expected_count:
            raise _malformed("digest count does not match the blocks")
        if any(type(digest) is not bytes or len(digest) != DIGEST_BYTES for digest in self.digests):
            raise _malformed("a digest is not 32 bytes")

    def encode(self) -> bytes:
        """The explicit version-1 byte form described in the module docstring. Not stored anywhere by Agentch."""
        head = _ENCODED_HEAD.pack(_MAGIC, self.format_version, self.sample_rate, self.total_samples,
                                  self.block_samples, len(self.digests))
        return head + b"".join(self.digests)

    @classmethod
    def decode(cls, encoded: bytes) -> BlockCommitments:
        """Parses :meth:`encode` output. The length is checked against the declared block count before slicing."""
        if type(encoded) is not bytes or not _ENCODED_HEAD.size <= len(encoded) <= MAX_ENCODED_BYTES:
            raise _malformed("encoded commitments have an invalid length")
        magic, version, rate, total, block, count = _ENCODED_HEAD.unpack_from(encoded)
        if magic != _MAGIC:
            raise _malformed("encoded commitments have an unknown format")
        if (
            version != FORMAT_VERSION or rate != SAMPLE_RATE
            or not _is_int_in(total, 1, MAX_COMMITTED_SAMPLES)
            or not _is_int_in(block, MIN_BLOCK_SAMPLES, MAX_BLOCK_SAMPLES)
            or count != _block_count(total, block)
        ):
            raise _malformed("encoded commitments have invalid format or block geometry")
        if len(encoded) != _ENCODED_HEAD.size + count * DIGEST_BYTES:
            raise _malformed("encoded commitments do not hold exactly the declared digests")
        body = memoryview(encoded)[_ENCODED_HEAD.size:]
        digests = tuple(bytes(body[i * DIGEST_BYTES:(i + 1) * DIGEST_BYTES]) for i in range(count))
        return cls(total_samples=total, block_samples=block, digests=digests, format_version=version,
                   sample_rate=rate)


def commit_wav_blocks(
    fd: int, *, expected_samples: int, context: bytes, block_samples: int = DEFAULT_BLOCK_SAMPLES,
) -> BlockCommitments:
    """Reads the whole chunk behind ``fd`` once and returns its block commitments.

    Call only after the chunk writer has closed the file, while the caller still holds this exact descriptor (the
    one it will later bind to the database row). ``expected_samples`` is the chunk's sample count from the plan
    (``end_ms * 16 - start_ms * 16``), and the file must be the canonical 44-byte-header WAV of exactly that length.
    ``context`` (1 to 256 bytes) must encode unambiguously which chunk this is, for example recording id, chunk
    index, audio file id and lease generation with length prefixes. The descriptor is not closed, and its file
    offset is not used. Raises :class:`BlockCommitmentError`.
    """
    _require_fd(fd)
    _require_context(context)
    if not _is_int_in(block_samples, MIN_BLOCK_SAMPLES, MAX_BLOCK_SAMPLES):
        raise BlockCommitmentError("invalid_request", "block size must be 1 to 4 seconds of samples")
    total = _require_total(expected_samples)
    before = _inspect(fd, total)
    _require_header(fd, total)
    digests = []
    for index in range(_block_count(total, block_samples)):
        first = index * block_samples
        count = min(block_samples, total - first)
        raw = _pread_exact(fd, BYTES_PER_SAMPLE * count, WAV_HEADER_BYTES + BYTES_PER_SAMPLE * first)
        digests.append(_block_digest(context, total, block_samples, index, raw))
    if _identity(fd) != before:
        raise BlockCommitmentError("source_changed", "chunk changed while its commitments were being made")
    return BlockCommitments(total_samples=total, block_samples=block_samples, digests=tuple(digests))


def read_committed_span(
    fd: int, commitments: BlockCommitments, *, expected_samples: int, context: bytes, start_ms: int, end_ms: int,
) -> WavSpan:
    """Returns the samples of ``[start_ms, end_ms)`` on the chunk's own timeline, read only from checked blocks.

    ``expected_samples`` and ``context`` come from the caller's own record of the chunk, not from the commitments,
    and both must match. Span rules (integer milliseconds, floored to samples, at most
    :data:`agentch.wav_span.MAX_SPAN_MS`, never clamped) are those of :func:`agentch.wav_span.read_wav_span`. Every
    block that overlaps the span is read in one bounded read, and its digest is compared in constant time. The
    returned samples are a read-only copy of those same bytes. The descriptor is not closed. Raises
    :class:`BlockCommitmentError`.
    """
    _require_fd(fd)
    _require_context(context)
    if not isinstance(commitments, BlockCommitments):
        raise _malformed("commitments must be BlockCommitments")
    try:
        start_sample, end_sample = _span_samples(start_ms, end_ms)
    except WavSpanError as exc:
        raise BlockCommitmentError("invalid_request", str(exc)) from None
    total = _require_total(expected_samples)
    if commitments.total_samples != total:
        raise BlockCommitmentError("layout_mismatch", "commitments describe a chunk of another length")
    if end_sample > total:
        raise BlockCommitmentError("invalid_request", "span ends after the end of the chunk")
    _inspect(fd, total)
    _require_header(fd, total)

    block = commitments.block_samples
    first_block, last_block = start_sample // block, (end_sample - 1) // block
    covered_start = first_block * block
    covered_end = min((last_block + 1) * block, total)
    raw = _pread_exact(fd, BYTES_PER_SAMPLE * (covered_end - covered_start),
                       WAV_HEADER_BYTES + BYTES_PER_SAMPLE * covered_start)
    view = memoryview(raw)
    mismatched = False
    for index in range(first_block, last_block + 1):
        low = (index * block - covered_start) * BYTES_PER_SAMPLE
        high = (min((index + 1) * block, total) - covered_start) * BYTES_PER_SAMPLE
        actual = _block_digest(context, total, block, index, view[low:high])
        # Check every overlapped block (no early exit), so the time taken does not show which block differed.
        mismatched |= not hmac.compare_digest(actual, commitments.digests[index])
    if mismatched:
        raise BlockCommitmentError("content_mismatch", "chunk content does not match its commitments")

    low, high = ((start_sample - covered_start) * BYTES_PER_SAMPLE,
                 (end_sample - covered_start) * BYTES_PER_SAMPLE)
    samples = np.frombuffer(raw[low:high], dtype="<i2").astype(np.int16, copy=False)
    samples.flags.writeable = False
    return WavSpan(start_sample=start_sample, end_sample=end_sample, source_samples=total, samples=samples)


def canonical_header(total_samples: int) -> bytes:
    """The exact 44 bytes the chunk writers (``wave`` module, 16 kHz mono 16-bit PCM) put before the samples."""
    data_bytes = BYTES_PER_SAMPLE * total_samples
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + data_bytes, b"WAVE", b"fmt ", 16, 1, 1, SAMPLE_RATE,
                       SAMPLE_RATE * BYTES_PER_SAMPLE, BYTES_PER_SAMPLE, 8 * BYTES_PER_SAMPLE, b"data", data_bytes)


# --- helpers ---------------------------------------------------------------------------------------------------


def _block_digest(context: bytes, total: int, block_samples: int, index: int, pcm: bytes | memoryview) -> bytes:
    digest = hashlib.sha256(DOMAIN)
    digest.update(_BLOCK_PREFIX.pack(FORMAT_VERSION, SAMPLE_RATE, total, block_samples, index,
                                     len(pcm) // BYTES_PER_SAMPLE, len(context)))
    digest.update(context)
    digest.update(pcm)
    return digest.digest()


def _block_count(total: int, block_samples: int) -> int:
    return -(-total // block_samples)


def _is_int_in(value: object, low: int, high: int) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and low <= value <= high


def _malformed(message: str) -> BlockCommitmentError:
    return BlockCommitmentError("malformed_commitments", message)


def _require_fd(fd: object) -> None:
    if not _is_int_in(fd, 0, 2**31 - 1):
        raise BlockCommitmentError("invalid_request", "descriptor must be a non-negative integer")


def _require_context(context: object) -> None:
    if type(context) is not bytes or not 1 <= len(context) <= MAX_CONTEXT_BYTES:
        raise BlockCommitmentError("invalid_request", f"context must be 1 to {MAX_CONTEXT_BYTES} bytes")


def _require_total(expected_samples: object) -> int:
    if not _is_int_in(expected_samples, 1, MAX_COMMITTED_SAMPLES):
        raise BlockCommitmentError("invalid_request", "expected sample count is out of range")
    return expected_samples  # type: ignore[return-value]


def _identity(fd: int) -> tuple[int, ...]:
    try:
        info = os.fstat(fd)
    except OSError:
        raise BlockCommitmentError("source_unavailable", "chunk could not be inspected") from None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode


def _inspect(fd: int, total: int) -> tuple[int, ...]:
    identity = _identity(fd)
    if not stat.S_ISREG(identity[5]):
        raise BlockCommitmentError("source_unavailable", "chunk is not a regular file")
    if identity[2] != WAV_HEADER_BYTES + BYTES_PER_SAMPLE * total:
        raise BlockCommitmentError("layout_mismatch", "chunk size differs from the expected sample count")
    return identity


def _require_header(fd: int, total: int) -> None:
    if not hmac.compare_digest(_pread_exact(fd, WAV_HEADER_BYTES, 0), canonical_header(total)):
        raise BlockCommitmentError("layout_mismatch", "chunk header is not the canonical header for its length")


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Reads exactly ``size`` bytes at ``offset`` without moving the descriptor's offset. Short reads are refused."""
    parts = []
    remaining = size
    while remaining:
        try:
            part = os.pread(fd, remaining, offset + size - remaining)
        except OSError:
            raise BlockCommitmentError("source_unavailable", "chunk could not be read") from None
        if not part:
            raise BlockCommitmentError("layout_mismatch", "chunk ended early (truncated)")
        parts.append(part)
        remaining -= len(part)
    return b"".join(parts)
