# Voice reference enrollment (Issue #66, local pilot)

[日本語](voice-reference-enrollment.ja.md)

This slice connects the existing pieces into one bounded enrollment. It takes one granted
[voice reference intent](voice-reference-intents.md), derives the vector through the
[extraction probe](voice-reference-probe.md) and retains it in the [encrypted store](voice-reference-store.md)
under an explicitly registered consent. The [revocation witness](voice-reference-revocation-witness.md) guards
both steps. After two such enrollments from two recordings, the
[store-backed candidate source](voice-reference-snapshot.md) can propose the person for a third recording. A
human must still review that proposal.

What this slice does **not** do:

- Nothing in the worker, API, MCP server or scheduler calls it or the archive gate below. It adds no route, setting,
  archive schema change, default or dependency. It needs the existing optional `voice-references` extra. The
  default-off [operator pilot](voice-reference-pilot.md) (`agentch voice-reference-pilot`) calls both from a local
  CLI command.
- It never links, names or relabels a speaker. A candidate is a proposal for an admin, as before.
- It does not take the person from a transcript (for example a first-person sentence) or from a provider's slot
  label or chunk number. The intent names a confirmed person, a linked slot and an exact span that an admin chose.
- It does not change the 10-day audio deadline, the two-recording support rule or the uncalibrated thresholds.

## Two separate calls

| Call | Records | Requires |
| --- | --- | --- |
| `ReferenceStore.register_consent(consent, stop_lookup=witness, explicit_consent=True)` | Consent B: one person, its purposes and an explicit expiry. | `explicit_consent` exactly `True`; purposes only `retain_reference` and `suggest_for_human_review`; an expiry in the future; the witness never stopped this consent id. |
| `enroll_reference(conn, settings, intent_id, backend, store=..., reference_id=..., consent_id=..., key=..., key_id=..., clock=...)` | One reference (`vrr_`) from one intent (`vri_`). | A usable intent, a registered and valid consent B for the intent's person, attested audio and a current store. |

The two calls stay separate on purpose. Consent B is the subject's agreement to retention and reuse. An intent is
an admin's authorization to derive from one span. The intent's `confirm_consent` never counts as consent B, and
enrollment never looks up a consent by person: the caller names `consent_id`. Who agreed, when and how is
recorded outside Agentch, as for the intent's `confirm_consent`.

## Consent registration

The store asks the witness whether the consent was ever stopped, inside its write transaction and between two
fresh stamps. The write lock keeps replay from applying a stop in between. The second stamp refuses a stop
published after the lookup. A consent id that the witness stopped is therefore refused for good, even if this store
file never held it, for example a store rebuilt from nothing.

| Situation | Result |
| --- | --- |
| `explicit_consent` is anything but `True` | `explicit_consent_missing`. Nothing is read. |
| A purpose other than the two above, such as `automatic_relabel` | `purpose_not_permitted` |
| The witness has a stop for this consent id, or the stored row is revoked | `reuse_consent_revoked` |
| The same id is stored with another person, purposes or expiry | `consent_conflict`. A row is never updated. |
| The expiry is not after the stamp time and the local clock | `reuse_consent_expired` |
| The same consent again (a retry) | Allowed, with `changed` false |
| The witness lookup raises | `revocation_lookup_unavailable` |
| The store is behind the witness, or the clock fails | `store_behind_authority`, `trusted_stamp_unavailable` and the other stamp codes |

A malformed consent raises `ReuseEligibilityInputError`. A lookup for another store id raises
`ReferenceStoreError`. Nothing is written on any refusal.

## Enrollment steps

| Step | Check | Code on failure |
| --- | --- | --- |
| 1 | `AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED` is on, and the backend exposes a valid extractor. | `feature_disabled`, `invalid_backend` |
| 2 | In one read snapshot, the intent exists and passes its fresh check now. Its person, recording and audio deadline become the binding. | `intent_not_found`, `intent_not_usable` |
| 3 | `lookup_reference` at a fresh stamp. If the same binding is already stored, the call returns `already_enrolled` and reads no audio. | `reference_id_conflict`, `reference_ended`, `intent_already_used`, stamp codes |
| 4 | `preflight_retain` runs the retain policy read-only, so consent, deadline and bound problems refuse before any audio is read. | `reuse_consent_missing`, `reuse_consent_revoked`, `reuse_consent_expired`, `audio_expired`, `source_recording_already_used`, `person_reference_limit`, `total_reference_limit`, stamp codes |
| 5 | `derive_reference_embedding` runs every probe step and returns the vector only after the file and the intent were checked again. The derived person, recording, deadline and extractor must equal the binding. | the probe's codes, `authorization_changed` |
| 6 | The vector and span quality are encoded as payload version 1. | `payload_refused` |
| 7 | Under the archive lock, recheck authority and reserve the binding in the witness. Then `retain` seals and commits with two fresh stamps. | the retain codes above, a conflicting reservation or an unavailable witness |

The result is `EnrollmentResult(enrolled, changed, code)` and nothing else. `enrolled` with `changed` true is
`enrolled`, and `enrolled` with `changed` false is `already_enrolled`. It holds no vector, id, path, name or key.

## Identity, retries and no resurrection

- The caller chooses `reference_id` (`vrr_` plus 32 random hex digits) and reuses it for a retry. A retry after
  commit returns `already_enrolled` without running the backend again. If only the reservation committed,
  retry the same binding to derive the reference again with fresh checks.
- The same id with another binding is `reference_id_conflict`. A tombstoned id is `reference_ended`.
- One intent yields at most one reference. After a stop, a new consent does not let the same intent enroll again
  (`intent_already_used`). A new reference needs a new grant, a new derivation, a valid consent and a new id, as
  [the reuse policy](voice-reference-reuse-policy.md) requires.
- After a restart, a stop published but not yet applied refuses everything with `store_behind_authority` until
  `replay_stops` runs.

## Archive intent check before a candidate

The store never sees the main database, so on its own it keeps offering a reference whose intent has since ended.
`agentch/voice_reference_archive_gate.py` closes that gap for the candidate flow.
`archive_checked_reference_source(store, conn, clock=..., key=..., key_id=...)` returns a single-use
`StoreAuthorizedReferenceSource` that runs `ArchiveIntentGate` twice:

1. Inside the store's snapshot read, after the bound check and before any envelope is opened. A refusal gives
   `references_unavailable`, and nothing is decrypted.
2. After the store recheck allowed, as the last step before the candidate is released. A refusal gives
   `authorization_not_confirmed`.

For every binding of the set, in one read snapshot of the main database, the gate requires all of the following:

| Check | Code on failure |
| --- | --- |
| The intent named by `source_intent_id` still exists. Erasing the segment or the transcript, or deleting the person, deletes it. | `archive_intent_missing` |
| The intent's person, recording and audio deadline equal the binding's. | `archive_binding_changed` |
| The intent's fresh check is usable now. A revoke, an unlink or relink, a person change, a segment revision, a purge, a shortened expiry or a passed deadline makes it unusable. | `archive_intent_not_usable` |

One failing binding refuses the whole set. The gate never drops a single reference, because the scored set must
stay the store's whole set, rivals included. A database error, a closed connection or a connection inside a
transaction also refuses. The store reports these refusals as `binding_gate_refused` or `binding_gate_unavailable`.
The gate writes nothing and changes no threshold.

These checks narrow the race with archive writes. They do not make the store and the main database atomic: an
intent that ends after the second check is not seen by a caller that already holds the candidate. A refused
reference keeps blocking every candidate until the store ends it. Use
[`purge-references --include-ended`](voice-reference-pilot.md#7b-remove-expired-or-ended-references)
to preview the affected references before applying stops.
`StoreAuthorizedReferenceSource` without a gate still skips this check.

## Remaining gaps

- Archive edits and individual stops are separate operations. An operator must publish the stop before restoring
  an older archive. The witness still enforces revocations of retention consent independently.
- New enrollments check the separate [reservation record](voice-reference-revocation-witness.md#compatibility-and-recovery)
  before derivation and before committing. This also works against a rebuilt store. Older enrollments are not
  backfilled. If a restore loses their metadata, require a new intent and a new reference id.
- No production caller, setting or opt-in flow. Wiring this into the service needs its own review and its own
  default-off persistence setting, as the reuse policy requires.
- The maximum period of consent B is still an open question, so only an expiry in the future is required.
- Production key management and calibration are still open.

## Tests

`tests/test_voice_reference_enrollment.py` uses three synthesized recordings written by the real streaming worker
with block commitments on, a stand-in embedding backend, an ephemeral key, and a new store and witness in separate
directories under `tmp_path`. It covers:

- end to end: two intents of one person in two recordings are enrolled. With one reference, the third recording
  gets `no_match`. With two, it gets a candidate that still needs human confirmation, and a stranger vector gets
  `no_match`. The main database is unchanged;
- consent registration: an inexact confirmation, a conflicting retry, an unpermitted purpose, a past expiry, a
  consent stopped before the store ever held it, an unavailable witness, a failing clock and a foreign lookup;
- refusals before any audio is read: no consent, another person's consent, no retain purpose, an unregistered id,
  the intent's `confirm_consent` alone, expired consent or audio, a revoked intent, a disabled setting, an invalid
  backend, a store behind the witness, a second reference from one intent, and another person's intent without
  that person's own consent;
- changes while the backend runs: a consent revoked with and without replay, and an intent revoked;
- restart and replay: `already_enrolled` without a backend call, an id conflict, a published but unapplied stop, a
  tombstoned id, and a new consent that cannot reuse the old intent;
- malformed caller input.

`tests/test_voice_reference_archive_gate.py` reuses that fixture with two enrolled references. It covers:

- the gate on the exact stored bindings, and a binding with another person, recording, deadline or intent;
- a revoke, an unlink, a segment or transcript erasure, a person change and a shortened audio expiry, each before
  the read (refused before any envelope is opened) and between the read and the recheck (candidate withheld);
- a passed audio deadline, malformed input, an open transaction and a closed connection;
- the store hook: only an exact `True` lets the snapshot open envelopes;
- a candidate that an unlink of another person's slot in a source recording does not block, and the same revoke
  that the store alone still misses.

Run them with:

```sh
python -m pip install -e '.[dev,voice-references]'
AGENTCH_REQUIRE_VOICE_REFERENCES=1 python -m pytest -q tests/test_voice_reference_enrollment.py \
  tests/test_voice_reference_archive_gate.py
```

Passing these tests says nothing about recognition quality on real voices.
