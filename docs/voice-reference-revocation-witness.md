# Local revocation witness (Issue #66, library only)

[日本語](voice-reference-revocation-witness.ja.md)

`agentch/voice_reference_revocation_witness.py` records consent revocations and individual reference ends
independently of the [encrypted reference store](voice-reference-store.md). The default-off operator pilot
uses it. The worker, API, MCP server and scheduler do not. It adds no setting, route, default, dependency, key, schedule
or deployment step, and it never reads the main Agentch database, a recording archive, audio or voice data.

## What it stores

- **One SQLite file in a caller-named directory.** The file is `voice-reference-revocation-witness.sqlite3`. The
  caller passes the directory as an absolute path; there is no environment default. The directory must be a real
  directory (not a symbolic link), owned by the current user and not writable by group or others. It must be
  disjoint from the reference store's directory: neither may contain the other. The file itself must be a regular file owned by the current user, with no second hard link and no write
  permission for group or others.
- **Identity.** The file records the store id, a random witness nonce and the initialization time. The genesis
  digest covers all three, so a deleted and re-initialized witness never reproduces an earlier chain.
- **An append-only chain of stops.** A consent revocation (`consent_revoked`) has a caller-chosen stop id
  (`vst_` and 32 hex digits) and a consent id. An individual end (`reference_ended`) has a reference id and reason.
  Both use the same sequence, witness clock, previous digest and SHA-256 chain. Triggers refuse updates and deletes.

## Operations

| Operation | Behaviour |
| --- | --- |
| `initialize_revocation_witness` | Creates the file once and syncs the directory. It refuses an existing file and removes what it created if it fails. Initialize the witness before the store. |
| `open_revocation_witness` | Opens the file read-write without creating or repairing it. It verifies the schema text, the store id, the genesis and the whole chain. |
| `publish_consent_revocation` | Appends one stop directly after `expected_head` and returns after a durable COMMIT. |
| `publish_reference_ends` | Appends 1–500 distinct reference ends after `expected_head` in one transaction. A stale head or repeated reference rolls back the batch. |
| `read_stamp` | Returns the verified head and the clock time. With it, the witness serves as the store's `TrustedCheckpointSource`. |
| `head`, `checkpoint_at`, `list_stops`, `stop_for_consent` | Bounded verified reads. `list_stops` returns at most 1,000 stops per call. |
| `replay_stops` | Applies, in chain order, at most `max_stops` stops that the store lacks, one store transaction per stop. |
| `ReferenceStore.apply_consent_revocation` | Commits the tombstones, the consent revocation, envelope deletion and the applied checkpoint together. It applies a stop only directly after its predecessor. |
| `ReferenceStore.apply_reference_end` | Records the end even if a restored store lacks the id, deletes its encrypted envelope and advances the checkpoint together. Siblings keep their consent. |

### Compatibility and recovery

Opening an existing file or revoking consent leaves the original schema intact. The first new enrollment
adds `wtn_reservations` before the store commit. The first explicit individual end adds `wtn_reference_ends`
and its triggers in the same transaction as the stops. Older readers refuse unknown extensions. To roll back,
disable the pilot and keep the latest witness separate. Use a compatible reader to replay stops before resuming.
Never drop an extension or replace the witness with an older copy.

The separate append-only reservations hold a position, digests of the intent id, reference id and complete
binding metadata, and a chain digest. They hold no plaintext id, audio, vector, text or key. Treat the digests
as private. At 100,000 reservations new bindings are refused. Retries of the same binding and consent
revocation remain possible. Reservations do not advance the stop checkpoint or grant consent.

After an uncertain publication, replay first, then select again from live references. When rebuilding a store
from scratch against a witness containing individual ends, replay starts at genesis so a missing id cannot be reused. This
removes active envelopes logically. Old SQLite pages, backups and copies need separate retention controls.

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
| A pre-stop store is restored, alone or with a recording archive | The store refuses access and new retains with `store_behind_authority` until replay. It then refuses a revoked consent with `reuse_consent_revoked` and a stopped reference with `reference_ended`. |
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

Production key provisioning, scheduling, HTTP, deployment and human enrollment. Physical erasure,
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
