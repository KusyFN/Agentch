# One-transaction reference snapshot for speaker candidates (Issue #66, library only, not wired in)

[日本語](voice-reference-snapshot.ja.md)

This slice lets the [speaker-name candidate](voice-speaker-candidate.md) read its references from the
[encrypted store](voice-reference-store.md) instead of a test fixture. The goal is to register a person once,
get a name proposed for that person in later recordings, and leave only the uncertain slots for a person to review.
Nothing in the worker, API, MCP server, CLI or scheduler calls this code. It adds no setting, route, schema change,
default or dependency. Like the store, it needs the existing optional `voice-references` extra. No speaker is linked
or renamed automatically: every candidate still needs an admin's confirmation, and the thresholds remain the
uncalibrated defaults.

## Parts

| Module | Role |
| --- | --- |
| `agentch/voice_reference_payload.py` | Defines version 1 of the plaintext sealed into each envelope: the vector plus the span quality. |
| `agentch/voice_reference_store.py` | Adds `read_match_snapshot` and `confirm_match_snapshot`. |
| `agentch/voice_reference_snapshot_source.py` | `StoreAuthorizedReferenceSource` adapts the two store methods to `AuthorizedReferenceSource`. |

## Payload format

The payload is `"AGVP"`, version `1`, the dimension (u16), `speech_ms` (u32), a flag byte and then the vector as
little-endian float32 values. Flag bit 0 means the span overlapped another speaker, and bit 1 means it was noisy.
Any other bit, another version, another dimension or another length is refused, with no fallback.

The span quality is inside the sealed payload, not in a metadata column. The AES-GCM tag therefore authenticates it
together with the vector, and the envelope's associated data binds both to the person, consent, recording,
extractor and deadline. The store schema does not change.

The encoder refuses a vector that can never be scored and a span that is short, overlapped or noisy. Such a
reference would make every later snapshot that contains it unusable. The decoder checks only the structure. An
authenticated but unusable vector or span therefore reaches the candidate flow, which answers
`references_unusable` instead of silently dropping a possible rival.

## Snapshot read

`read_match_snapshot(request, key=..., key_id=..., max_references=...)` runs in one read transaction:

1. It reads a fresh trusted stamp and checks that it equals the file's applied checkpoint.
2. It decides every live reference with `check_match` at the stamp's time and with the local clock. A reference
   refused by the policy (consent missing, revoked or expired, a tombstone, audio expiry, another extractor, the
   query's own recording) is left out.
3. If more than `max_references` (at most 500) are allowed, it refuses with `snapshot_over_bound` before decrypting
   anything. It never truncates, because a dropped reference may be the rival that blocks a name.
4. It opens every allowed envelope.
5. It reads a new stamp and decides again in the same transaction. If the allowed set changed, for example because
   a consent expired meanwhile, it refuses with `snapshot_changed`.

Any stamp, checkpoint, metadata, key or envelope problem refuses the whole snapshot and returns no bytes. The codes
are the store's existing ones (`trusted_stamp_unavailable`, `store_behind_authority` and so on) plus
`snapshot_over_bound`, `snapshot_changed` and `purpose_not_permitted`. An allowed snapshot holds the request, the
applied checkpoint, the key id, each stored binding with its opened payload, and a SHA-256 digest of each envelope.

Because one transaction holds the read, a writer in rollback-journal mode cannot commit until it ends. In WAL mode,
a writer can commit, but the snapshot does not see the change. The tests show both.

## Recheck

`confirm_match_snapshot(snapshot)` runs in a new read transaction between two new stamps. It allows only if the
applied checkpoint is still the snapshot's, and the eligible references still have exactly the same ids, bindings,
key id and envelope digests. A newly retained rival, a revocation, a tombstone, a re-sealed envelope or any applied
stop gives `snapshot_changed`. A restored older file gives `store_behind_authority`. The recheck decrypts nothing.

## Candidate source

`StoreAuthorizedReferenceSource(store, key=..., key_id=...)` serves one `propose_speaker_candidate` call:

- `read_authorized` calls `read_match_snapshot` once and decodes each payload. The person comes from the stored
  binding, and the span quality comes from the authenticated payload, never from the caller. A refused snapshot or
  an undecodable payload raises `ReferenceSnapshotUnavailable`, and the candidate flow answers
  `references_unavailable`.
- `confirm_still_authorized` answers `True` only if the request and the id list equal the snapshot's and
  `confirm_match_snapshot` allows.
- A second `read_authorized` call raises, so one snapshot cannot be confirmed for another query.
- An optional `binding_gate` is passed to `read_match_snapshot`. It sees the bindings of the whole allowed set
  before any envelope is opened, and the source asks it again after `confirm_match_snapshot` allows. Anything but
  `True` refuses the whole set (`binding_gate_refused`, or `binding_gate_unavailable` if it raised). The
  [archive intent check](voice-reference-enrollment.md#archive-intent-check-before-a-candidate) uses it.

The caller opens the store and passes the trusted checkpoint source, the clock and the key. The module has no
defaults for any of them.

## Remaining gaps

- No production caller. Wiring into the worker, API or CLI, a setting and an opt-in flow are left for later.
- Provisioning is library-only. Consent registration and enrollment from granted intents now exist as an unwired
  library ([Voice reference enrollment](voice-reference-enrollment.md)); key management does not. The tests in this
  module still write consents and stops with raw SQL.
- No calibration. The preview thresholds are uncalibrated. Automatic assignment stays out of scope until precision
  is measured on labeled recordings.
- The recheck narrows races but does not remove them. A stop published after the recheck is not seen by a caller
  that already holds the candidate.
- Existing stored payloads that are not version 1 (for example the opaque dummies of older tests) make the snapshot
  unusable. No migration exists, because no production data exists.
- Python cannot wipe opened vectors from memory, and SQLite may keep old pages.

## Tests

`tests/test_voice_reference_payload.py` covers the round trip and each refusal of the codec.
`tests/test_voice_reference_snapshot.py` uses new SQLite files under `tmp_path`, hand-made 8-dimensional vectors,
ephemeral keys and in-memory fake authorities and clocks. It covers:

- the stored binding and payload of every eligible reference, and each left-out case;
- one transaction between exactly two stamps, a blocked writer in rollback-journal mode, and an unseen writer in
  WAL mode;
- the bound, refused before decryption;
- an unavailable, stale or ahead authority, a restored older copy, and a stop or expiry during the read;
- a wrong key or key id, a malformed stored binding, and a wrong purpose;
- each recheck change;
- end to end through `propose_speaker_candidate`: a candidate, a lookalike rival, too little support, a rival or
  revocation between read and recheck, a restored store, a noisy rival, a legacy payload, the bound, the disabled
  flow and single use.
