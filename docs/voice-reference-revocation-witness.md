# Local revocation witness (Issue #66, library only)

[日本語](voice-reference-revocation-witness.ja.md)

`agentch/voice_reference_revocation_witness.py` is a local, independent witness for stops (revocations) of the
[encrypted reference store](voice-reference-store.md). It replaces the earlier test-only stand-in. Nothing in the
worker, API, MCP server, CLI or scheduler imports it. It adds no setting, route, default, dependency, key, schedule
or deployment step, and it never reads the main Agentch database, a recording archive, audio or voice data.

## What it stores

- **One SQLite file in a caller-named directory.** The file is `voice-reference-revocation-witness.sqlite3`. The
  caller passes the directory as an absolute path; there is no environment default. The directory must be a real
  directory (not a symbolic link), owned by the current user and not writable by group or others. It must be
  disjoint from the reference store's directory: neither may contain the other. The file itself must be a regular file owned by the current user, with no second hard link and no write
  permission for group or others.
- **Identity.** The file records the store id, a random witness nonce and the initialization time. The genesis
  digest covers all three, so a deleted and re-initialized witness never reproduces an earlier chain.
- **An append-only chain of stops.** The only stop kind is `consent_revoked`, one consent per stop. Each stop has a
  caller-chosen stop id (`vst_` and 32 hex digits), a sequence, the witness clock time, the previous digest and its
  own SHA-256 digest. Triggers refuse updates and deletes of stops and of the identity row.

## Operations

| Operation | Behaviour |
| --- | --- |
| `initialize_revocation_witness` | Creates the file once and syncs the directory. It refuses an existing file and removes what it created if it fails. Initialize the witness before the store. |
| `open_revocation_witness` | Opens the file read-write without creating or repairing it. It verifies the schema text, the store id, the genesis and the whole chain. |
| `publish_consent_revocation` | Appends one stop directly after `expected_head` and returns after a durable COMMIT. |
| `read_stamp` | Returns the verified head and the clock time. With it, the witness serves as the store's `TrustedCheckpointSource`. |
| `head`, `checkpoint_at`, `list_stops`, `stop_for_consent` | Bounded verified reads. `list_stops` returns at most 1,000 stops per call. |
| `replay_stops` | Applies, in chain order, at most `max_stops` stops that the store lacks, one store transaction per stop. |
| `ReferenceStore.apply_consent_revocation` | Commits the tombstones, the consent revocation, envelope deletion and the applied checkpoint together. It applies a stop only directly after its predecessor. |

Every witness operation runs in one short SQLite transaction with the rollback journal (WAL is refused) and
`synchronous = FULL`. Writers are serialized by `BEGIN IMMEDIATE` and a busy timeout (5 seconds by default, at most
60). A handle is not thread-safe. Each call verifies the stops added since the last verified head.

## Failure handling

| Situation | Result |
| --- | --- |
| Missing directory or file, relative path, symbolic link, group-writable directory, overlap with the store's directory | `WitnessError`. Nothing is created. |
| Not SQLite, foreign or rewritten schema, other store id, broken or tampered chain, truncated file, WAL mode | `WitnessError` on open. The file is left as it was. |
| Same stop id and same consent again (for example, a retry after a lost reply) | The committed stop is returned, and nothing is written. |
| Same stop id for another consent, or a consent already stopped under another stop id | `StopConflict`. The `existing` attribute holds the committed stop. |
| `expected_head` is not the current head | `StaleWitnessHead`. The `head` attribute holds the current head. |
| Clock failure, or a clock earlier than the latest stop | `WitnessClockError`. The store then refuses access with `trusted_stamp_unavailable`. |
| Another writer holds the lock past the timeout | `WitnessError`. Nothing is written. |
| The process stops after publication and before the store applies the stop | The store refuses access with `store_behind_authority` until `replay_stops` runs. |
| The store transaction fails before COMMIT | Nothing in the store changes. Replay converges later. |
| The store is restored from a backup, alone or with a recording archive | The store refuses access and new retains with `store_behind_authority`. Replay revokes the consent again, after which a retain is refused with `reuse_consent_revoked`. |
| The witness is restored to an older copy, or re-initialized | The store refuses access with `checkpoint_mismatch`, and replay raises `ReplayRefused`. The witness never adopts the store's checkpoint. An open handle refuses a head older than one it already verified. |
| The store's checkpoint is not on the chain, or the store has another store id | `ReplayRefused`. Nothing is applied. |

## Backup domain and operator trust

The witness is authoritative only while it is never rolled back. The operator must provide all of the following:

1. **A separate backup domain.** The witness directory is excluded from every backup, snapshot or sync that can
   restore the reference store or a recording archive. It is never restored over a newer witness. If the witness
   is lost, the operator must not re-initialize it for the same store and continue silently: a re-initialized
   witness is refused by the store, so the store must be rebuilt under a new decision.
2. **Trusted writers.** The digest chain detects damaged, reordered or replaced rows. It is not authentication:
   anyone who can write the witness directory can recompute every digest. Every account that can write the
   directory must be trusted.
3. **A trusted clock.** Stamp freshness and stop times come from the injected clock.
4. **Provisioning consults the witness.** A store recreated from nothing has no consent rows.
   `ReferenceStore.register_consent` therefore refuses a consent for which `stop_for_consent` returns a stop, asking
   inside its write transaction ([Voice reference enrollment](voice-reference-enrollment.md)).

If the witness and the store are restored together to an older pair, nothing here detects it. A boundary test
shows this case.

## Not covered

Production key provisioning, scheduling, HTTP, CLI, deployment and human enrollment. Other stop kinds, erasure,
witness authentication, several stores sharing one witness, and remote or replicated witnesses. The tests do not
kill an operating system process or simulate power loss, so they do not verify durability on disk.

## Running the tests

```sh
python -m pip install -e '.[dev,voice-references]'
AGENTCH_REQUIRE_VOICE_REFERENCES=1 python -m pytest -q tests/test_voice_reference_revocation_witness.py
```

The tests use only synthetic ids, a fixed ASCII dummy payload and a fixed test-only key, in separate directories
under `tmp_path`. The module reuses helpers from `tests/test_voice_reference_store.py`, so it is skipped, or fails
when the variable above is set, without the optional `voice-references` extra.
