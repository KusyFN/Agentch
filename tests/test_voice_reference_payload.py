"""SYNTHETIC-only tests for the versioned voice reference payload (agentch/voice_reference_payload.py).

Vectors are hand-made 8-dimensional values; nothing is derived from audio. The codec needs no crypto dependency.
"""

from __future__ import annotations

import struct
from dataclasses import replace

import numpy as np
import pytest

from agentch.voice_match_preview import MAX_SPAN_MS, ExtractorSpec, SpanQuality
from agentch.voice_reference_payload import (
    PAYLOAD_VERSION,
    VoiceReferencePayloadError,
    decode_reference_payload,
    encode_reference_payload,
    payload_size,
)

EXTRACTOR = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ab" * 16, dimension=8)
CLEAN = SpanQuality(speech_ms=6_000, overlap=False, noisy=False)
VECTOR = [1.0, 0.05, 0, 0, 0, 0, 0, -0.25]
HEADER = struct.Struct(">4sBHIB")


def _raw_payload(*, magic=b"AGVP", version=PAYLOAD_VERSION, dimension=8, speech_ms=6_000, flags=0, values=None):
    """Hand-built payload bytes that bypass the encoder's checks."""
    vector = np.asarray(values if values is not None else VECTOR, dtype="<f4")
    return HEADER.pack(magic, version, dimension, speech_ms, flags) + vector.tobytes()


def test_round_trip_keeps_span_quality_and_float32_vector():
    payload = encode_reference_payload(VECTOR, extractor=EXTRACTOR, span=CLEAN)

    decoded = decode_reference_payload(payload, extractor=EXTRACTOR)

    assert len(payload) == payload_size(8) == HEADER.size + 32
    assert decoded.span == CLEAN
    assert decoded.vector.dtype == np.dtype("<f4")
    np.testing.assert_array_equal(decoded.vector, np.asarray(VECTOR, dtype="<f4"))
    assert not decoded.vector.flags.writeable  # a view over the opened bytes, never modified in place


def test_numpy_vector_encodes_like_a_list():
    assert encode_reference_payload(np.asarray(VECTOR), extractor=EXTRACTOR, span=CLEAN) == \
        encode_reference_payload(VECTOR, extractor=EXTRACTOR, span=CLEAN)


@pytest.mark.parametrize("vector", [
    VECTOR[:7],                       # wrong dimension
    [float("nan")] + VECTOR[1:],      # not finite
    [2e6] + VECTOR[1:],               # beyond the preview's component bound
    [0.0] * 8,                        # no direction
    ["1.0"] + VECTOR[1:],             # a string is not a number, even if numpy could cast it
    [True] + VECTOR[1:],              # booleans are not components
    np.ones((2, 4)),                  # wrong shape
    "not a vector",
])
def test_encoder_refuses_a_vector_that_could_never_be_scored(vector):
    with pytest.raises(VoiceReferencePayloadError):
        encode_reference_payload(vector, extractor=EXTRACTOR, span=CLEAN)


@pytest.mark.parametrize("span", [
    replace(CLEAN, speech_ms=2_999),
    replace(CLEAN, overlap=True),
    replace(CLEAN, noisy=True),
])
def test_encoder_refuses_an_ineligible_span_so_it_cannot_block_every_later_snapshot(span):
    with pytest.raises(VoiceReferencePayloadError, match="span must be clean"):
        encode_reference_payload(VECTOR, extractor=EXTRACTOR, span=span)


def test_encoder_refuses_malformed_extractor_and_span_by_field_name():
    with pytest.raises(VoiceReferencePayloadError, match="extractor"):
        encode_reference_payload(VECTOR, extractor="synthetic", span=CLEAN)
    with pytest.raises(VoiceReferencePayloadError, match="span"):
        encode_reference_payload(VECTOR, extractor=EXTRACTOR, span=(6_000, False, False))


def test_decoder_reports_recorded_flags_without_judging_usability():
    """An authenticated noisy span or zero vector must reach the candidate flow, which refuses the whole snapshot."""
    decoded = decode_reference_payload(_raw_payload(flags=0b11, speech_ms=100, values=[0.0] * 8), extractor=EXTRACTOR)

    assert decoded.span == SpanQuality(speech_ms=100, overlap=True, noisy=True)
    assert not decoded.vector.any()


@pytest.mark.parametrize("payload", [
    _raw_payload(magic=b"AGVX"),
    _raw_payload(version=2),
    _raw_payload(dimension=9),                     # the header disagrees with the binding's extractor
    _raw_payload(flags=0b100),                     # unknown flag bits are never ignored
    _raw_payload(speech_ms=MAX_SPAN_MS + 1),
    _raw_payload()[:-1],                           # truncated
    _raw_payload() + b"\x00",                      # trailing bytes
    b"TEST-ONLY-OPAQUE-DUMMY-PAYLOAD-1",           # the older opaque dummy used by store tests
    bytearray(_raw_payload()),                     # not bytes
])
def test_decoder_refuses_anything_but_an_exact_version_1_payload(payload):
    with pytest.raises(VoiceReferencePayloadError) as caught:
        decode_reference_payload(payload, extractor=EXTRACTOR)
    assert "AGVP" not in str(caught.value) and "TEST-ONLY" not in str(caught.value)


def test_decoder_refuses_a_payload_of_another_dimension_extractor():
    payload = encode_reference_payload(VECTOR, extractor=EXTRACTOR, span=CLEAN)

    with pytest.raises(VoiceReferencePayloadError):
        decode_reference_payload(payload, extractor=replace(EXTRACTOR, dimension=16))
