# Voice reference reuse eligibility (Issue #66, library only, not wired in)

[日本語](voice-reference-eligibility.ja.md)

`agentch/voice_reference_eligibility.py` implements part of the [retention and reuse proposal](voice-reference-reuse-policy.md)
as two pure functions. `check_retain` decides whether one newly derived reference may be kept. `check_match`
decides whether one retained reference may be compared with a query from another recording. Each returns an
`EligibilityDecision` with only `allowed` and one fixed `code`.

What this change does **not** do:

- Nothing in the worker, API, MCP server, CLI or scheduler calls it. Only the tests call it.
- It adds no setting, schema, route, persistence, encryption, dependency or download. It stores, compares and
  deletes nothing.
- Its inputs and outputs hold no vector, name, text, label, score or audio. It does not link, name or relabel a
  speaker.
- It does not decide the proposal for production, and it records no consent.

## Inputs

| Record | Holds |
| --- | --- |
| `ReferenceBinding` | The reference id (`vrr_`), person id, consent id (`vrc_`), source intent id (`vri_`), source recording id, extractor, and source audio deadline. |
| `ReuseConsent` | Consent B for one person: id, subject person, purposes, an explicit expiry, and the revocation time if revoked. |
| `ReferenceTombstone` | The permanent end of one reference: id, reason and time. |
| `LedgerFreshnessEvidence` | The authoritative ledger checkpoint (sequence and digest), when it was read, and the checkpoint the other inputs were read from. |
| `MatchRequest` | The requested purpose, the query recording id, and the query extractor. |

## What the caller must already have validated

The helper cannot see these facts. It cannot verify them either.

- For retain, the caller derived the reference in the same operation from a usable intent, the exact granted span
  and writer-attested audio, and the [probe](voice-reference-probe.md) succeeded. The helper does not decide
  derivation.
- The consent, tombstones and live references come from the ledger state named in the freshness evidence, in
  one read snapshot.
- The authoritative checkpoint was read from a revocation authority outside the database and its backups.
- A stop event that covers several references, such as a revoked consent or a withdrawn person, has a tombstone
  for each reference.

The synthetic evidence in the tests only has the shape of such evidence. It is not a ledger and proves nothing
about one.

## What the helper checks

Both functions run the shared checks first, in this order. The first failing check decides the code, so the same
input always gives the same code.

| Order | Check | Code on failure |
| --- | --- | --- |
| 1 | The evidence is a `LedgerFreshnessEvidence`, the authoritative checkpoint was read at the decision time `now_ms`, and the applied checkpoint equals it (sequence and digest). Missing evidence, a bare flag, a lagging ledger and a matching pair with an older observation timestamp are refused. | `ledger_not_current` |
| 2 | The reference id has no tombstone. A new consent or a relink of the same slot does not revive it. | `reference_ended` |
| 3 | The consent is a well-formed `ReuseConsent`, has the id the reference is bound to, and its subject is the reference's person. An intent row or its `confirm_consent` counts as no consent. | `reuse_consent_missing` |
| 4 | The consent is not revoked. | `reuse_consent_revoked` |
| 5 | `now_ms` is before the consent's expiry. A consent that expires exactly now is expired. | `reuse_consent_expired` |
| 6 | The consent lists the stage's purpose: `retain_reference` for retain, `suggest_for_human_review` for match. | `reuse_consent_missing` |
| 7 | `now_ms` is before the source audio deadline. | `audio_expired` |

Then `check_retain` checks the bounds against the live references:

| Check | Code on failure |
| --- | --- |
| The reference id is not already live. | `reference_id_reused` |
| The person has no live reference from the same source recording. | `source_recording_already_used` |
| The person has fewer than 5 live references. | `person_reference_limit` |
| The store has fewer than 500 live references. | `total_reference_limit` |

`check_match` instead checks the query:

| Check | Code on failure |
| --- | --- |
| The requested purpose is `suggest_for_human_review`. Any other purpose is refused, even one the consent lists. | `purpose_not_permitted` |
| The query extractor equals the reference's (namespace, fingerprint and dimension). | `extractor_mismatch` |
| The query is from a different recording than the reference's source. | `same_recording` |

Malformed structure raises `ReuseEligibilityInputError`. Examples are a wrong type, a malformed id, a live
reference that also has a tombstone, or more live references than the total bound. The message names the field,
never the value.

## Use with the match preview

An allowed match only permits passing that reference to the [match preview](voice-match-preview.md). The test
`tests/test_voice_reference_eligibility.py` does this with synthetic ids and synthetic vectors:

- A person has two references from two recordings, and both pass the policy. The preview then proposes the
  person's opaque `person_id` for a query from a third recording. The result still requires human confirmation
  and is marked uncalibrated.
- If one reference ends, support drops to one recording, and the preview returns `unknown`
  (`insufficient_support`).
- If the consent is revoked or expires, both references are refused, and the preview returns `unknown`.

These synthetic vectors are chosen to separate easily. They say nothing about precision on real voices.

## Differences from the proposal

- Derivation (proposal rows 1 to 3) is not checked here. The intent and the probe already decide it.
- `persistence_disabled` (row 12) does not exist. Persistence and its setting do not exist yet, and this change
  adds no setting. The change that adds persistence must add its own default-off gate.
- The exception for references that outlive routine audio expiry (row 19) is not implemented. A passed audio
  deadline is always `audio_expired`.
- Freshness has no time tolerance. The authoritative checkpoint must be read at the decision time itself.
- The proposal leaves the form of consent B open. The `vrc_` id format and the purpose name `retain_reference`
  are choices of this helper.
- `reference_id_reused` is a new code. A consent that does not list the stage's purpose is
  `reuse_consent_missing`.
- Tombstones are per reference. The caller expands a stop event for a whole person or consent into one tombstone
  per reference.
- Encryption, decryption and key checks are not part of this helper.
