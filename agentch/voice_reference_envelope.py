"""Versioned AES-256-GCM envelope for one opaque voice reference payload (Issue #66, library only, not wired in).

Nothing in the worker, API, MCP server, CLI or scheduler imports this module. It adds no setting, schema, route
or storage, and it never reads or writes a key, a file or a database. It needs the optional
``voice-references`` extra (PyCA ``cryptography``); an ordinary install does not have it and never imports this.

What it does
------------
:func:`seal_reference_payload` encrypts caller-supplied opaque bytes with AES-256-GCM
(``cryptography.hazmat.primitives.ciphers.aead.AESGCM``) under a raw 32-byte key and a separate opaque key id,
both injected by the caller. :func:`open_reference_payload` returns the bytes only if the envelope's version,
algorithm, key id and every field of the expected :class:`ReferenceBinding` match what was sealed and the GCM tag
verifies under the given key.

The associated data is a canonical, length-prefixed encoding of a fixed domain string, the version, the algorithm
name, the key id and every binding field (reference, person, consent, source intent, source recording, extractor
namespace, fingerprint and dimension, audio deadline). A ciphertext moved to another row, person, consent,
recording, extractor, deadline or key id therefore fails to open.

What it does not do
-------------------
* It does not decide eligibility. Decrypting is not permission to use. Before calling
  :func:`open_reference_payload` the caller must already have an allowed decision from
  ``agentch.voice_reference_eligibility``, including a current consent and freshness evidence read from the
  revocation authority outside the database at decision time.
* It does not protect against rollback. An envelope restored from an old backup still opens with its key; only
  the external ledger check above can refuse it.
* It does not manage keys: no generation, storage, loading, rotation or destruction. Rotation (a new key id and
  re-sealing) is future work.
* Nonces are 96 random bits per seal. Random nonces are safe only while the number of seals under one key stays
  far below the collision bound (NIST SP 800-38D limits random-IV GCM to 2**32 invocations per key). A repeated
  nonce under one key breaks confidentiality and authenticity for the affected envelopes. Nothing here counts
  seals; the future key management must rotate keys well before that bound.

Errors
------
Invalid caller input to either function (wrong types, malformed binding, key or key id) raises
:class:`ReferenceEnvelopeInputError`, whose message names a field, never a value. Every failure to open an
envelope (malformed or oversize bytes, unknown version or algorithm, other key id, wrong key, wrong binding,
tampering) raises :class:`ReferenceEnvelopeOpenError` with one fixed message, so the error does not tell which
check failed. There is no fallback to another version, algorithm or key.
"""

from __future__ import annotations

import os
import re
import struct

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from agentch.voice_reference_eligibility import ReferenceBinding, ReuseEligibilityInputError, _check_reference

ENVELOPE_VERSION = 1
ALGORITHM_AES_256_GCM = 1
ALGORITHM_NAME = b"AES-256-GCM"
KEY_BYTES = 32  # AES-256
NONCE_BYTES = 12  # 96 bits, the GCM nonce length NIST recommends
TAG_BYTES = 16  # AESGCM appends a 128-bit tag to the ciphertext
MAX_PAYLOAD_BYTES = 65_536  # far above a float32 vector of the largest allowed dimension (4 KiB)
KEY_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,31}$"
MAX_KEY_ID_BYTES = 32

# Distinguishes this envelope's associated data from any other use of the same key or encoding.
_AAD_DOMAIN = b"agentch.voice-reference-envelope"
_MAGIC = b"AGVR"
# magic, version, algorithm, key id length; then the key id, the nonce, and ciphertext with tag.
_HEADER = struct.Struct(">4sBBB")
MIN_ENVELOPE_BYTES = _HEADER.size + 1 + NONCE_BYTES + 1 + TAG_BYTES
MAX_ENVELOPE_BYTES = _HEADER.size + MAX_KEY_ID_BYTES + NONCE_BYTES + MAX_PAYLOAD_BYTES + TAG_BYTES
_MAX_U64 = 2**64 - 1

_KEY_ID = re.compile(KEY_ID_PATTERN)
_OPEN_FAILED = "voice reference envelope cannot be opened"


class ReferenceEnvelopeInputError(ValueError):
    """Invalid caller input. Messages name the field, never a value or key material."""


class ReferenceEnvelopeOpenError(ValueError):
    """The envelope did not open. Always the same message, whatever the reason."""

    def __init__(self) -> None:
        super().__init__(_OPEN_FAILED)


def seal_reference_payload(payload: bytes, binding: ReferenceBinding, *, key: bytes, key_id: str) -> bytes:
    """Returns a new envelope for ``payload`` bound to ``binding`` and ``key_id``. A fresh random nonce each call.

    ``payload`` is 1 to :data:`MAX_PAYLOAD_BYTES` opaque bytes. ``key`` is exactly 32 raw bytes; it is used for
    this call only and never stored, logged or included in an error.
    """
    if not isinstance(payload, bytes) or not 1 <= len(payload) <= MAX_PAYLOAD_BYTES:
        raise ReferenceEnvelopeInputError(f"payload must be 1-{MAX_PAYLOAD_BYTES} bytes")
    _check_binding(binding)
    _check_key(key)
    _check_key_id(key_id)
    key_id_bytes = key_id.encode("ascii")
    nonce = os.urandom(NONCE_BYTES)
    associated_data = _associated_data(ENVELOPE_VERSION, ALGORITHM_AES_256_GCM, key_id_bytes, binding)
    sealed = AESGCM(key).encrypt(nonce, payload, associated_data)
    header = _HEADER.pack(_MAGIC, ENVELOPE_VERSION, ALGORITHM_AES_256_GCM, len(key_id_bytes))
    return header + key_id_bytes + nonce + sealed


def open_reference_payload(envelope: bytes, binding: ReferenceBinding, *, key: bytes, key_id: str) -> bytes:
    """Returns the payload if ``envelope`` was sealed for exactly ``binding`` and ``key_id`` under ``key``.

    This only decrypts. The caller must have checked eligibility, consent and current external ledger freshness
    before calling, and must not treat a successful open as any of those.
    """
    _check_binding(binding)
    _check_key(key)
    _check_key_id(key_id)
    if not isinstance(envelope, bytes):
        raise ReferenceEnvelopeInputError("envelope must be bytes")
    # Bound the size before parsing anything.
    if not MIN_ENVELOPE_BYTES <= len(envelope) <= MAX_ENVELOPE_BYTES:
        raise ReferenceEnvelopeOpenError()
    magic, version, algorithm, key_id_length = _HEADER.unpack_from(envelope)
    if magic != _MAGIC or version != ENVELOPE_VERSION or algorithm != ALGORITHM_AES_256_GCM:
        raise ReferenceEnvelopeOpenError()
    key_id_end = _HEADER.size + key_id_length
    nonce_end = key_id_end + NONCE_BYTES
    sealed_length = len(envelope) - nonce_end
    if not 1 <= key_id_length <= MAX_KEY_ID_BYTES or not (
        1 + TAG_BYTES <= sealed_length <= MAX_PAYLOAD_BYTES + TAG_BYTES
    ):
        raise ReferenceEnvelopeOpenError()
    if envelope[_HEADER.size:key_id_end] != key_id.encode("ascii"):
        raise ReferenceEnvelopeOpenError()
    nonce = envelope[key_id_end:nonce_end]
    associated_data = _associated_data(version, algorithm, envelope[_HEADER.size:key_id_end], binding)
    try:
        return AESGCM(key).decrypt(nonce, envelope[nonce_end:], associated_data)
    except InvalidTag:
        raise ReferenceEnvelopeOpenError() from None


def _associated_data(version: int, algorithm: int, key_id: bytes, binding: ReferenceBinding) -> bytes:
    """Canonical encoding: fixed field order, each field as a 1-byte name length, name, 2-byte value length, value.

    Lengths make the encoding unambiguous, so no two different bindings produce the same bytes.
    """
    fields = (
        (b"domain", _AAD_DOMAIN),
        (b"version", struct.pack(">B", version)),
        (b"algorithm", struct.pack(">B", algorithm) + ALGORITHM_NAME),
        (b"key_id", key_id),
        (b"reference_id", binding.reference_id.encode("ascii")),
        (b"person_id", binding.person_id.encode("ascii")),
        (b"consent_id", binding.consent_id.encode("ascii")),
        (b"source_intent_id", binding.source_intent_id.encode("ascii")),
        (b"source_recording_id", binding.source_recording_id.encode("ascii")),
        (b"extractor_namespace", binding.extractor.namespace.encode("ascii")),
        (b"extractor_fingerprint", binding.extractor.fingerprint.encode("ascii")),
        (b"extractor_dimension", struct.pack(">I", binding.extractor.dimension)),
        (b"audio_deadline_ms", struct.pack(">Q", binding.audio_deadline_ms)),
    )
    return b"".join(
        struct.pack(">B", len(name)) + name + struct.pack(">H", len(value)) + value for name, value in fields
    )


def _check_binding(binding: object) -> None:
    # The eligibility module's own validation, so every binding it accepts encodes here, and nothing else does.
    try:
        _check_reference("binding", binding)
    except ReuseEligibilityInputError as exc:
        raise ReferenceEnvelopeInputError(str(exc)) from exc
    if isinstance(binding, ReferenceBinding) and binding.audio_deadline_ms > _MAX_U64:
        raise ReferenceEnvelopeInputError("binding.audio_deadline_ms must fit in 64 bits")


def _check_key(key: object) -> None:
    if not isinstance(key, bytes) or len(key) != KEY_BYTES:
        raise ReferenceEnvelopeInputError(f"key must be exactly {KEY_BYTES} bytes")


def _check_key_id(key_id: object) -> None:
    if not isinstance(key_id, str) or not _KEY_ID.fullmatch(key_id):
        raise ReferenceEnvelopeInputError(f"key_id must match {KEY_ID_PATTERN}")
