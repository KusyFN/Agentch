"""SYNTHETIC-only tests for the voice reference envelope (agentch/voice_reference_envelope.py).

The payload is a fixed ASCII dummy, not a vector. The keys are fixed TEST-ONLY byte patterns made up here; no real
key is read, generated for storage or written anywhere. There is no audio, database, file, network or real person.

The module needs the optional ``voice-references`` extra. Without it these tests are skipped locally, but CI sets
``AGENTCH_REQUIRE_VOICE_REFERENCES=1`` so a missing extra fails the run instead of skipping silently.
"""

from __future__ import annotations

import dataclasses
import os

import pytest

if os.environ.get("AGENTCH_REQUIRE_VOICE_REFERENCES") == "1":
    import cryptography.hazmat.primitives.ciphers.aead  # noqa: F401  (fail, never skip, when required)
else:
    pytest.importorskip("cryptography.hazmat.primitives.ciphers.aead")

from agentch import voice_reference_envelope as envelope_module  # noqa: E402
from agentch.voice_match_preview import ExtractorSpec  # noqa: E402
from agentch.voice_reference_eligibility import ReferenceBinding  # noqa: E402
from agentch.voice_reference_envelope import (  # noqa: E402
    MAX_ENVELOPE_BYTES,
    MAX_PAYLOAD_BYTES,
    NONCE_BYTES,
    ReferenceEnvelopeInputError,
    ReferenceEnvelopeOpenError,
    open_reference_payload,
    seal_reference_payload,
)

PAYLOAD = b"TEST-ONLY-OPAQUE-DUMMY-PAYLOAD-1"
KEY = bytes.fromhex("11" * 32)  # TEST-ONLY synthetic key
OTHER_KEY = bytes.fromhex("22" * 32)  # TEST-ONLY synthetic key
KEY_ID = "test-key-a"
OTHER_KEY_ID = "test-key-b"  # same length as KEY_ID, so a header swap keeps the layout
OPEN_FAILED = "voice reference envelope cannot be opened"

BINDING = ReferenceBinding(
    reference_id="vrr_" + "1" * 32,
    person_id="per_" + "1" * 32,
    consent_id="vrc_" + "1" * 32,
    source_intent_id="vri_" + "1" * 32,
    source_recording_id="rec_" + "a1" * 16,
    extractor=ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ab" * 16, dimension=8),
    audio_deadline_ms=1_700_000_000_000,
)

# Header offsets: magic (4), version, algorithm, key id length, then the key id and the nonce.
VERSION_OFFSET = 4
ALGORITHM_OFFSET = 5
KEY_ID_LENGTH_OFFSET = 6
KEY_ID_OFFSET = 7
NONCE_OFFSET = KEY_ID_OFFSET + len(KEY_ID)
CIPHERTEXT_OFFSET = NONCE_OFFSET + NONCE_BYTES


def seal(payload: bytes = PAYLOAD, binding: ReferenceBinding = BINDING) -> bytes:
    return seal_reference_payload(payload, binding, key=KEY, key_id=KEY_ID)


def open_(envelope: bytes, binding: ReferenceBinding = BINDING, *, key: bytes = KEY, key_id: str = KEY_ID) -> bytes:
    return open_reference_payload(envelope, binding, key=key, key_id=key_id)


def with_byte(data: bytes, index: int, value: int) -> bytes:
    return data[:index] + bytes([value]) + data[index + 1:]


def assert_refused(envelope: bytes, binding: ReferenceBinding = BINDING, **kwargs: object) -> None:
    with pytest.raises(ReferenceEnvelopeOpenError) as caught:
        open_(envelope, binding, **kwargs)  # type: ignore[arg-type]
    assert str(caught.value) == OPEN_FAILED


@pytest.fixture
def no_decrypt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails the test if the envelope reaches AES-GCM decryption, to show a check ran before it. Sealing still works."""
    real_aesgcm = envelope_module.AESGCM

    class RefusingAESGCM:
        def __init__(self, key: bytes) -> None:
            self._real = real_aesgcm(key)

        def encrypt(self, *args: object) -> bytes:
            return self._real.encrypt(*args)

        def decrypt(self, *args: object) -> bytes:
            raise AssertionError("decrypt must not be reached")

    monkeypatch.setattr(envelope_module, "AESGCM", RefusingAESGCM)


def test_sealed_payload_opens_with_the_same_binding_key_and_key_id() -> None:
    envelope = seal()

    assert open_(envelope) == PAYLOAD
    assert PAYLOAD not in envelope


def test_largest_allowed_payload_round_trips() -> None:
    payload = b"D" * MAX_PAYLOAD_BYTES

    assert open_(seal(payload)) == payload


def test_each_seal_uses_a_new_nonce_and_ciphertext() -> None:
    first, second = seal(), seal()

    assert first[NONCE_OFFSET:CIPHERTEXT_OFFSET] != second[NONCE_OFFSET:CIPHERTEXT_OFFSET]
    assert first[CIPHERTEXT_OFFSET:] != second[CIPHERTEXT_OFFSET:]
    assert open_(first) == open_(second) == PAYLOAD


BINDING_SUBSTITUTIONS = {
    "reference_id": {"reference_id": "vrr_" + "2" * 32},
    "person_id": {"person_id": "per_" + "2" * 32},
    "consent_id": {"consent_id": "vrc_" + "2" * 32},
    "source_intent_id": {"source_intent_id": "vri_" + "2" * 32},
    "source_recording_id": {"source_recording_id": "rec_" + "a2" * 16},
    "extractor_namespace": {"extractor": dataclasses.replace(BINDING.extractor, namespace="synthetic.voice.v2")},
    "extractor_fingerprint": {"extractor": dataclasses.replace(BINDING.extractor, fingerprint="cd" * 16)},
    "extractor_dimension": {"extractor": dataclasses.replace(BINDING.extractor, dimension=9)},
    "audio_deadline_ms": {"audio_deadline_ms": BINDING.audio_deadline_ms + 1},
}


@pytest.mark.parametrize("changes", list(BINDING_SUBSTITUTIONS.values()), ids=list(BINDING_SUBSTITUTIONS))
def test_envelope_does_not_open_for_a_binding_that_differs_in_one_field(changes: dict[str, object]) -> None:
    other_binding = dataclasses.replace(BINDING, **changes)
    envelope = seal()

    assert_refused(envelope, other_binding)
    # The same substitution sealed on its own opens, so the refusal is caused by the binding, not the value.
    assert open_(seal(binding=other_binding), other_binding) == PAYLOAD


def test_envelope_does_not_open_with_another_key() -> None:
    assert_refused(seal(), key=OTHER_KEY)


def test_envelope_does_not_open_when_another_key_id_is_expected(no_decrypt: None) -> None:
    assert_refused(seal(), key_id=OTHER_KEY_ID)


def test_rewritten_key_id_in_the_header_fails_authentication() -> None:
    envelope = seal()
    rewritten = envelope[:KEY_ID_OFFSET] + OTHER_KEY_ID.encode("ascii") + envelope[NONCE_OFFSET:]

    assert_refused(rewritten, key_id=OTHER_KEY_ID)


def test_every_single_byte_change_is_refused() -> None:
    envelope = seal()

    for index in range(len(envelope)):
        assert_refused(with_byte(envelope, index, envelope[index] ^ 0x01))


@pytest.mark.parametrize(
    "region", [NONCE_OFFSET, CIPHERTEXT_OFFSET, -1], ids=["nonce", "ciphertext", "tag"]
)
def test_tampered_nonce_ciphertext_or_tag_fails_authentication(region: int) -> None:
    envelope = seal()
    index = region % len(envelope)

    assert_refused(with_byte(envelope, index, envelope[index] ^ 0x80))


@pytest.mark.parametrize(
    ("offset", "value"),
    [(VERSION_OFFSET, 0), (VERSION_OFFSET, 2), (ALGORITHM_OFFSET, 0), (ALGORITHM_OFFSET, 2), (0, ord("X"))],
    ids=["version-0", "version-2", "algorithm-0", "algorithm-2", "magic"],
)
def test_unknown_version_algorithm_or_magic_is_refused_before_decryption(
    offset: int, value: int, no_decrypt: None
) -> None:
    assert_refused(with_byte(seal(), offset, value))


@pytest.mark.parametrize("length", [0, 33, 255], ids=["zero", "over-limit", "max-byte"])
def test_malformed_key_id_length_is_refused_before_decryption(length: int, no_decrypt: None) -> None:
    assert_refused(with_byte(seal(), KEY_ID_LENGTH_OFFSET, length))


def test_truncated_or_extended_envelope_is_refused() -> None:
    envelope = seal()

    for length in range(len(envelope)):
        assert_refused(envelope[:length])
    assert_refused(envelope + b"\x00")


def test_oversize_envelope_is_refused_before_decryption(no_decrypt: None) -> None:
    envelope = seal()

    assert_refused(envelope + b"\x00" * (MAX_ENVELOPE_BYTES + 1 - len(envelope)))


def test_oversize_payload_with_short_key_id_is_refused_before_decryption(no_decrypt: None) -> None:
    # Overall length can still fit the largest header; enforce the payload's own bound too.
    envelope = seal(b"D" * MAX_PAYLOAD_BYTES) + b"x"
    assert len(envelope) <= MAX_ENVELOPE_BYTES
    assert_refused(envelope)


@pytest.mark.parametrize("payload", [b"", b"D" * (MAX_PAYLOAD_BYTES + 1), "text", bytearray(PAYLOAD)],
                         ids=["empty", "oversize", "str", "bytearray"])
def test_seal_rejects_payload_that_is_not_bounded_bytes(payload: object) -> None:
    with pytest.raises(ReferenceEnvelopeInputError, match="payload"):
        seal_reference_payload(payload, BINDING, key=KEY, key_id=KEY_ID)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "key", [KEY[:31], KEY + b"\x00", bytearray(KEY), KEY.hex(), None], ids=["short", "long", "bytearray", "hex", "none"]
)
def test_key_that_is_not_exactly_32_bytes_is_rejected_without_echoing_it(key: object) -> None:
    for call in (
        lambda: seal_reference_payload(PAYLOAD, BINDING, key=key, key_id=KEY_ID),  # type: ignore[arg-type]
        lambda: open_reference_payload(seal(), BINDING, key=key, key_id=KEY_ID),  # type: ignore[arg-type]
    ):
        with pytest.raises(ReferenceEnvelopeInputError) as caught:
            call()
        assert str(caught.value) == "key must be exactly 32 bytes"


@pytest.mark.parametrize(
    "key_id", ["", "Upper", "-leading", "a" * 33, "tab\tkey", "key\n", "ключ", None],
    ids=["empty", "upper", "leading-dash", "too-long", "control", "newline", "non-ascii", "none"],
)
def test_malformed_key_id_is_rejected(key_id: object) -> None:
    with pytest.raises(ReferenceEnvelopeInputError, match="key_id"):
        seal_reference_payload(PAYLOAD, BINDING, key=KEY, key_id=key_id)  # type: ignore[arg-type]
    with pytest.raises(ReferenceEnvelopeInputError, match="key_id"):
        open_reference_payload(seal(), BINDING, key=KEY, key_id=key_id)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "binding",
    [
        dataclasses.replace(BINDING, reference_id="vrr_SECRET"),
        dataclasses.replace(BINDING, audio_deadline_ms=-1),
        dataclasses.replace(BINDING, audio_deadline_ms=2**64),
        dataclasses.replace(BINDING, extractor=dataclasses.replace(BINDING.extractor, dimension=1)),
        "not a binding",
    ],
    ids=["reference-id", "negative-deadline", "deadline-over-64-bits", "dimension", "type"],
)
def test_malformed_binding_is_rejected_by_field_name_only(binding: object) -> None:
    for call in (
        lambda: seal_reference_payload(PAYLOAD, binding, key=KEY, key_id=KEY_ID),  # type: ignore[arg-type]
        lambda: open_reference_payload(seal(), binding, key=KEY, key_id=KEY_ID),  # type: ignore[arg-type]
    ):
        with pytest.raises(ReferenceEnvelopeInputError, match="binding") as caught:
            call()
        assert "SECRET" not in str(caught.value)


def test_envelope_that_is_not_bytes_is_rejected() -> None:
    with pytest.raises(ReferenceEnvelopeInputError, match="envelope"):
        open_reference_payload(bytearray(seal()), BINDING, key=KEY, key_id=KEY_ID)  # type: ignore[arg-type]
