"""Versioned plaintext payload of one retained voice reference (Issue #66, library only, not wired in).

Nothing in the worker, API, MCP server, CLI or scheduler imports this module. It adds no setting, schema, route,
default or dependency, and it never reads or writes a key, a file or a database. It defines only the bytes that the
caller seals into one :mod:`agentch.voice_reference_envelope` envelope: the speaker vector and the quality of the
speech span the vector was extracted from.

Why the span quality lives inside the sealed payload
-----------------------------------------------------
The match preview needs the span quality of every reference, rivals included. Keeping it inside the payload means
the AES-GCM tag authenticates it together with the vector, and the envelope's associated data binds both to the
reference's person, consent, recording, extractor and deadline. A metadata column could be edited without breaking
any tag, and adding one would change the store schema.

Format (version 1, fixed size for a given dimension)
----------------------------------------------------
``magic "AGVP" | version u8 = 1 | dimension u16 | speech_ms u32 | flags u8 | dimension x float32``. Integers are
big-endian; the vector is little-endian IEEE-754 float32. Flag bit 0 is ``overlap`` and bit 1 is ``noisy``; any other
bit set is refused. There is no fallback to another version or encoding.

* :func:`encode_reference_payload` refuses anything that could never be scored (wrong dimension, a non-finite,
  out-of-range or near-zero vector, or a short, overlapped or noisy span). A reference that
  can never be scored would make every later snapshot that contains it unusable.
* :func:`decode_reference_payload` checks the structure only: magic, version, the expected dimension, the exact
  length, the flag bits and the speech duration bound. It deliberately does not judge vector usability, so the
  candidate flow (``agentch.voice_speaker_candidate``) still classifies an authenticated but unusable vector as
  ``references_unusable`` instead of silently dropping it.

Errors name fields, never values, and never echo payload bytes.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from agentch.voice_match_preview import (
    MAX_SPAN_MS,
    ExtractorSpec,
    SpanQuality,
    VoiceMatchInputError,
    _check_extractor,
    _check_span,
    _span_eligible,
    _unit_vector,
)

PAYLOAD_VERSION = 1
_MAGIC = b"AGVP"
# magic, version, dimension, speech_ms, flags; followed by dimension little-endian float32 values.
_HEADER = struct.Struct(">4sBHIB")
_FLOAT32_LE = np.dtype("<f4")
_FLAG_OVERLAP = 0x01
_FLAG_NOISY = 0x02
_KNOWN_FLAGS = _FLAG_OVERLAP | _FLAG_NOISY


class VoiceReferencePayloadError(ValueError):
    """The payload cannot be encoded or decoded. Messages name the field or rule, never a value."""


@dataclass(frozen=True)
class DecodedReferencePayload:
    """One decoded payload. ``vector`` is a read-only float32 array of the binding's dimension."""

    span: SpanQuality
    vector: np.ndarray = field(repr=False, compare=False)


def payload_size(dimension: int) -> int:
    """The exact byte length of a version 1 payload for ``dimension``."""
    return _HEADER.size + dimension * _FLOAT32_LE.itemsize


def encode_reference_payload(
    vector: Sequence[float] | np.ndarray, *, extractor: ExtractorSpec, span: SpanQuality
) -> bytes:
    """Returns the version 1 payload for one scoreable reference; raises VoiceReferencePayloadError otherwise."""
    try:
        extractor = _check_extractor("extractor", extractor)
        span = _check_span("span", span)
    except VoiceMatchInputError as exc:
        raise VoiceReferencePayloadError(str(exc)) from None
    if not _span_eligible(span):
        raise VoiceReferencePayloadError("span must be clean (long enough, not overlapped, not noisy)")
    # The preview's own rule first: it rejects strings, booleans, other shapes and non-finite values without casting.
    if _unit_vector(vector, extractor.dimension) is None:
        raise VoiceReferencePayloadError("vector must be finite, of the extractor's dimension, bounded and not near zero")
    # The preview's bounds (|component| <= 1e6, norm >= 1e-6) lie well inside float32's normal range, so the cast
    # keeps every accepted vector finite and non-zero.
    as_float32 = np.asarray(vector, dtype=np.float64).astype(_FLOAT32_LE)
    flags = (_FLAG_OVERLAP if span.overlap else 0) | (_FLAG_NOISY if span.noisy else 0)
    header = _HEADER.pack(_MAGIC, PAYLOAD_VERSION, extractor.dimension, span.speech_ms, flags)
    return header + as_float32.tobytes()


def decode_reference_payload(payload: bytes, *, extractor: ExtractorSpec) -> DecodedReferencePayload:
    """Decodes a version 1 payload sealed for a reference of ``extractor``. Structure only; see the module notes."""
    try:
        extractor = _check_extractor("extractor", extractor)
    except VoiceMatchInputError as exc:
        raise VoiceReferencePayloadError(str(exc)) from None
    if not isinstance(payload, bytes):
        raise VoiceReferencePayloadError("payload must be bytes")
    if len(payload) != payload_size(extractor.dimension):
        raise VoiceReferencePayloadError("payload length does not match the extractor's dimension")
    magic, version, dimension, speech_ms, flags = _HEADER.unpack_from(payload)
    if magic != _MAGIC or version != PAYLOAD_VERSION:
        raise VoiceReferencePayloadError("payload magic or version is not supported")
    if dimension != extractor.dimension:
        raise VoiceReferencePayloadError("payload dimension does not match the extractor")
    if flags & ~_KNOWN_FLAGS:
        raise VoiceReferencePayloadError("payload flags hold unknown bits")
    if speech_ms > MAX_SPAN_MS:
        raise VoiceReferencePayloadError("payload speech_ms is out of range")
    span = SpanQuality(speech_ms=speech_ms, overlap=bool(flags & _FLAG_OVERLAP), noisy=bool(flags & _FLAG_NOISY))
    vector = np.frombuffer(payload, dtype=_FLOAT32_LE, offset=_HEADER.size)
    return DecodedReferencePayload(span=span, vector=vector)
