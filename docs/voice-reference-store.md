# Encrypted voice reference store (Issue #66, local pilot)

[日本語](voice-reference-store.ja.md)

`agentch/voice_reference_store.py` stores retained voice references in a separate SQLite file. Each reference is
binding metadata plus one [envelope](voice-reference-envelope.md), and the envelope is the only persisted payload.
Only the default-off operator pilot uses it. The worker, API, MCP server and scheduler do not. It adds no setting, route, default or
dependency, and it needs the existing optional `voice-references` extra. It is a storage integration library tested
with synthetic fixtures. It is not production-ready and does not replace the
[test-only testbed](voice-reference-store-testbed.md).

## Explicit connection and initialization

- `initialize_reference_store(path, store_id=..., trusted_source=..., clock_ms=...)` creates a new file and refuses
  any existing path, so it never touches the main Agentch database. It creates the `vrs_` tables and records the
  store id (`vrs_` plus 32 hex digits) and the checkpoint of a validated trusted stamp as the applied checkpoint.
  If the witness already contains individual ends, a new store starts at genesis and requires replay first.
- `open_reference_store(...)` opens the file read-write but never creates it. A missing file, a foreign or partial
  schema, another store id or a missing applied checkpoint raises `ReferenceStoreError`. Nothing is created,
  migrated or repaired on open or read. Messages contain no path, id or key.
- `ReferenceStore` wraps one connection. Each operation runs in its own explicit transaction.

## Writes and reads

- `retain(binding, payload, key=..., key_id=...)` runs `check_retain` in a write transaction. Only if it allows does
  the store seal the payload and insert the metadata and envelope. Just before COMMIT it reads a new stamp and
  checks again. A refusal, an exception or an interruption rolls back both rows.
- `open_for_match(reference_id, request, key=..., key_id=...)` runs `check_match` in one read transaction. A
  refusal never reads the envelope table and never decrypts. After an allowed decision, the store checks the
  stored key id and the envelope's type and size, and only then selects and opens the bytes. Before returning, it
  reads a new stamp and checks again. If that recheck fails, the opened bytes are not returned.
- The key is a parameter. It is never stored or logged. A wrong key, another key id or a tampered envelope is
  refused with `envelope_rejected`.
- `read_match_snapshot(request, key=..., key_id=..., max_references=...)` returns the stored binding and opened
  payload of every reference that `check_match` allows, read in one transaction between two fresh stamps, or a
  refusal and no bytes. `confirm_match_snapshot(snapshot)` later checks that set again. See
  [voice-reference-snapshot.md](voice-reference-snapshot.md).

## Trusted stamp and restore

The caller injects a `TrustedCheckpointSource`. Its `TrustedCheckpointStamp` names the store id and carries the
checkpoint and the source's own observation time. The store refuses access in these cases:

| Case | Code |
| --- | --- |
| The source raises or is unavailable | `trusted_stamp_unavailable` |
| Not a stamp, malformed, or for another store id | `trusted_stamp_invalid` |
| Older than `MAX_TRUSTED_STAMP_AGE_MS` (5 s, proposed) or in the future, by the local clock | `trusted_stamp_stale` |
| The file's applied checkpoint is behind the stamp, for example a restored older copy | `store_behind_authority` |
| Any other difference between the checkpoints | `checkpoint_mismatch` |

The checkpoint comparison happens in the same read transaction as the metadata, before any envelope access. The
policy runs at the stamp's own time, and that time is never replaced by a newer one. The injected local clock must
also be before the consent expiry and the audio deadline. Other store codes are `reference_unknown`,
`stored_metadata_invalid`, `envelope_invalid` and `envelope_rejected`. All other codes come from the
[eligibility policy](voice-reference-eligibility.md).

The trusted source must belong to this deployment and live outside every file that can be restored with the store.
The module cannot prove this. The rechecks narrow races but do not remove them: a stop published after the last
recheck is not seen by a caller that already holds the bytes.

## Stopping reuse

`ReferenceStore.register_consent` checks the witness before recording [explicit consent](voice-reference-enrollment.md).
The [local witness](voice-reference-revocation-witness.md) publishes and replays stops.
`ReferenceStore.apply_consent_revocation` removes every encrypted envelope under the consent.
`ReferenceStore.apply_reference_end` removes just the specified envelope. Both preserve the first end reason
for each id. Older tests still insert consent rows as controlled SQL fixtures.

## Not implemented

- Automatic sweeping, key management, key rotation and a non-local trusted checkpoint backend.
- Secure deletion. SQLite may keep old pages, and Python cannot wipe the returned bytes.

## Tests

`tests/test_voice_reference_store.py` uses new SQLite files under `tmp_path`, a fixed ASCII dummy payload, ephemeral
random keys and independent fake trusted sources and clocks. It covers a round trip after reconnecting, a raw file
without the plaintext or key, a wrong key, a tampered or non-blob envelope, each unusable stamp, an unknown
reference, a policy refusal, local expiry, a restored older copy with an independently newer stamp, a stop or
expiry during the read, a failed COMMIT and rollback, a checkpoint disappearing after open, and initialization and open refusals. SQL tracing and a decrypt counter
show that initial policy or freshness refusals never query the envelope or decrypt. A refusal at the second check
can occur after decryption and suppresses delivery. Each deployment must use a dedicated encryption key; the
envelope does not authenticate the store ID. The component does not defend against arbitrary edits to the live
SQLite file or control of the trusted source.
