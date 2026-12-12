# Revocation witness recovery tests (Issue #66, tests only)

[日本語](voice-reference-revocation-witness.ja.md)

`tests/test_voice_reference_revocation_witness.py` is a **test-only** fixture. It is not a production witness,
ledger or authority, and it must not be copied into `agentch/`. It adds no setting, route, schema migration, key
management, dependency or default. It checks how the real encrypted [reference store](voice-reference-store.md)
behaves when revocations come from a separate SQLite file and are applied, interrupted and replayed.

## What is modelled

- **Two files on one host.** Each test creates a data file for the real `ReferenceStore` and a separate witness
  file under `tmp_path`. The witness refuses any path that resolves to the data file, including a symbolic link.
  The payload is a fixed ASCII dummy, the key is a fixed test-only constant, and every id is synthetic.
- **Explicit initialization.** `initialize_witness` creates a new file only, and records the store id and a
  sequence-0 digest. `open_witness` never creates or repairs a file and never issues a new starting digest. It
  refuses a missing file, a file that is not SQLite, a foreign schema, another store id, a dropped trigger or a
  broken chain. The witness also refuses a stamp request for another store id.
- **One append-only event type.** `consent_revoked` revokes one consent. Each event has a committed sequence, a
  time from the injected clock, the previous digest and its own SHA-256 digest over a canonical encoding. Triggers
  refuse updates and deletes. The digest chain detects damaged or reordered rows inside the witness file. It is
  **not** authentication: anyone who can write the file can recompute every digest. Each witness operation uses
  one short transaction with `synchronous = FULL`.
- **The witness as the trusted source.** The witness implements `TrustedCheckpointSource`, so the store compares
  its applied checkpoint with the latest witness checkpoint before any envelope access.

## Flow

1. `revoke_consent` (the test entry point) commits the event to the witness first.
2. Then one controlled fixture transaction on the data file writes the tombstones, marks the consent revoked,
   deletes the sealed envelopes of that consent and sets the applied checkpoint. All four commit together. The
   library does not apply stops, so this fixture writes the store's tables directly.
3. After a restart, `replay_revocations` applies the events that the data file lacks, one transaction each, in
   witness order. An event applies only directly after its predecessor. Replaying an applied event changes nothing.
   A local checkpoint that is not on the witness chain is refused, and the witness never adopts it.

## What the tests show

| Case | Result |
| --- | --- |
| Revocation without interruption | The data file is revoked, and access is refused with `reference_ended`. |
| Reopening the witness | The committed event is read back unchanged. An independent file with the same inputs reproduces the digests. |
| Interruption after the witness commit, before the local apply or before its COMMIT | The data file is unchanged. After a restart, access is refused with `store_behind_authority` before any envelope query or decryption. One replay converges, a second replay changes nothing, and the reopened store refuses access and a new retain (`reuse_consent_revoked`). |
| The old data file restored alone | It holds the old envelope again, but access is refused with `store_behind_authority`. Replay revokes it again. |
| A local checkpoint that is not on the chain, a missing predecessor, or a different event | Refused; nothing is applied. |
| The old witness restored alone | Access is refused with `checkpoint_mismatch`, replay is refused, and the witness stays at its older state. |
| A dropped trigger, a broken link, a foreign or missing file | Opening is refused and the file is left as it was. |
| Update or delete of a committed event | Refused by the triggers. |

## Boundaries

- **Restoring both old files together is not detected.** A boundary test restores the data file and the witness
  from backups taken before the revocation. The pair agrees with itself, so the dummy payload opens again. This
  same-host fixture cannot attest monotonicity. Detecting that case needs an authority outside everything that is
  restored together; these tests do not model or recommend one.
- "Crash" means an exception that leaves the transaction uncommitted and closes the connection. "Restart" means new
  connections to both files. The tests do not kill an operating system process or simulate power loss, so they do
  not verify durability on disk.
- The tests do not cover concurrent writers, several stores sharing one witness, other event types, erasure,
  authentication of the witness, or key management.

## Running

```sh
python -m pip install -e '.[dev,voice-references]'
AGENTCH_REQUIRE_VOICE_REFERENCES=1 python -m pytest -q tests/test_voice_reference_revocation_witness.py
```

The module reuses the constants, fake clock and helpers of `tests/test_voice_reference_store.py`, so it is skipped,
or fails when the variable above is set, without the optional `voice-references` extra.
