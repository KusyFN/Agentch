# Voice reference envelope (Issue #66, library only, not wired in)

[日本語](voice-reference-envelope.ja.md)

`agentch/voice_reference_envelope.py` encrypts one opaque voice reference payload with AES-256-GCM, using
`AESGCM` from PyCA cryptography ([AEAD documentation](https://cryptography.io/en/46.0.0/hazmat/primitives/aead/)).
Nothing in the worker, API, MCP server, CLI or scheduler imports it. It adds no setting, schema, storage or
migration, and production defaults are unchanged: nothing persists a derived feature.

It needs the optional extra: `pip install -e '.[voice-references]'`. An ordinary install does not include
`cryptography`. CI installs the extra and sets `AGENTCH_REQUIRE_VOICE_REFERENCES=1`, so the tests fail instead of
being skipped if the extra is missing.

## What it does

- `seal_reference_payload(payload, binding, key=..., key_id=...)` encrypts 1 to 65,536 bytes. The caller injects a
  raw 32-byte key and a separate key id (`^[a-z0-9][a-z0-9_-]{0,31}$`). Each call generates a new 96-bit nonce
  with `os.urandom`.
- `open_reference_payload(envelope, binding, key=..., key_id=...)` returns the payload only if the version, the
  algorithm, the key id and every field of the expected `ReferenceBinding` match, and the GCM tag verifies.
- The associated data is a length-prefixed encoding with a fixed field order. It contains a domain string, the
  version, the algorithm, the key id, and the binding's reference id, person id, consent id, source intent id,
  source recording id, extractor namespace, fingerprint and dimension, and audio deadline. A ciphertext moved to
  another reference, person, consent, recording, extractor, deadline or key id does not open.
- Envelope layout (version 1): `AGVR`, version (1 byte), algorithm (1 byte, `1` = AES-256-GCM), key id length
  (1 byte), key id, nonce (12 bytes), ciphertext with a 16-byte tag. The size is checked before parsing.
- Every failure to open, whether from malformed or oversize bytes, an unknown version or algorithm, another key id,
  a wrong key, a wrong binding or tampering, raises `ReferenceEnvelopeOpenError` with one fixed message. Invalid
  caller input raises `ReferenceEnvelopeInputError`, which names the field but never a value or key material. There
  is no fallback to another version, algorithm or key.

## What it does not do

- **It does not decide eligibility.** Opening an envelope is not permission to use the reference. Before calling
  `open_reference_payload`, the caller must have an allowed decision from
  [the eligibility policy](voice-reference-eligibility.md). That decision requires a current consent and
  freshness evidence read from the revocation authority outside the database at decision time.
- **It does not protect against rollback.** An envelope restored from an old backup still opens with its key. Only
  the external ledger check can refuse it.
- **It does not manage keys.** It does not generate, store, load, rotate or destroy keys. Key rotation with a new key
  id and re-sealing is future work.
- **Random nonces have a limit.** NIST SP 800-38D limits GCM with random 96-bit nonces to 2^32 encryptions per
  key. If a nonce repeats under one key, confidentiality and authenticity are lost for the affected envelopes. The
  module does not count encryptions, so future key management must rotate keys well before that limit.

## Tests

`tests/test_voice_reference_envelope.py` uses a fixed ASCII dummy payload and fixed test-only keys. It covers the
round trip, a new nonce on every seal, a substitution of each binding field, a wrong key and key id, a change to
every single byte, tampering with the nonce, ciphertext and tag, unknown versions and algorithms, truncated and
oversize envelopes, and malformed input.
