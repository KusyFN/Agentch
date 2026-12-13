# Voice reference enrollment (Issue #66, library only, not wired in)

[日本語](voice-reference-enrollment.ja.md)

This slice connects the existing pieces into one bounded enrollment. It takes one granted
[voice reference intent](voice-reference-intents.md), derives the vector through the
[extraction probe](voice-reference-probe.md) and retains it in the [encrypted store](voice-reference-store.md)
under an explicitly registered consent. The [revocation witness](voice-reference-revocation-witness.md) guards
both steps. After two such enrollments from two recordings, the
[store-backed candidate source](voice-reference-snapshot.md) can propose the person for a third recording. A
human must still review that proposal.

What this slice does **not** do:

- Nothing in the worker, API, MCP server, CLI or scheduler calls it. It adds no route, setting, schema change,
  default or dependency. It needs the existing optional `voice-references` extra.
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
| 7 | `retain` seals and commits, deciding twice with fresh stamps. A consent revoked while the backend ran is refused here. | the retain codes above |

The result is `EnrollmentResult(enrolled, changed, code)` and nothing else. `enrolled` with `changed` true is
`enrolled`, and `enrolled` with `changed` false is `already_enrolled`. It holds no vector, id, path, name or key.

## Identity, retries and no resurrection

- The caller chooses `reference_id` (`vrr_` plus 32 random hex digits) and reuses it for a retry. A retry after
  a lost reply or a restart returns `already_enrolled`, and the backend is not called again.
- The same id with another binding is `reference_id_conflict`. A tombstoned id is `reference_ended`.
- One intent yields at most one reference. After a stop, a new consent does not let the same intent enroll again
  (`intent_already_used`). A new reference needs a new grant, a new derivation, a valid consent and a new id, as
  [the reuse policy](voice-reference-reuse-policy.md) requires.
- After a restart, a stop published but not yet applied refuses everything with `store_behind_authority` until
  `replay_stops` runs.

## Remaining gaps

- **Intent revocation after enrollment.** A final check holds the archive write lock through the bounded store
  commit; it never holds the lock while extracting. Later archive-side revocation is not wired to the witness
  yet. Separate retention-consent revocations are enforced by the witness.
- **Intent reuse is detected only from this store's rows.** A store rebuilt from nothing has no rows. The old
  consent stays stopped through the witness, but a new consent could then enroll the old intent again.
- No production caller, setting or opt-in flow. Wiring this into the service needs its own review and its own
  default-off persistence setting, as the reuse policy requires.
- The maximum period of consent B is still an open question, so only an expiry in the future is required.
- Key management, calibration and stops for unlink, reassignment or erasure are not implemented.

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

Run them with:

```sh
python -m pip install -e '.[dev,voice-references]'
AGENTCH_REQUIRE_VOICE_REFERENCES=1 python -m pytest -q tests/test_voice_reference_enrollment.py
```

Passing these tests says nothing about recognition quality on real voices.
