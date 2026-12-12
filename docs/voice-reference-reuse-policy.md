# Voice reference retention and reuse (Issue #66, design only, nothing enabled)

[日本語](voice-reference-reuse-policy.ja.md)

This document specifies how one confirmed person could later be recognized across recordings. It covers the
step after the [extraction probe](voice-reference-probe.md): keeping a derived voice feature and comparing it
with other recordings. It is a design proposal for review. It does not decide anything for production.

What this change does **not** do:

- It adds no code, schema, migration, setting, route, CLI command, worker step or dependency.
- Nothing stores, encrypts, compares or exports a vector. The probe still discards its vector.
- It does not record or assume any consent, and it does not change the 10-day audio retention.
- It does not link, name or relabel a speaker.

**Defaults that every later change must keep:** no persistence of a derived feature, and no automatic
relabeling. A later change may turn on persistence only with its own review, an explicit setting that is off by
default, and answers to the [open questions](#questions-to-decide-before-production).

## Two separate authorizations

Deriving a feature and keeping it are different acts with different purposes, so they need different
authorizations. Neither one implies the other.

| | A. Derivation authorization (exists) | B. Retention and reuse consent (proposed, not implemented) |
| --- | --- | --- |
| Covers | Computing a feature from one exact approved span, in memory, during one call. | Keeping one already derived feature at rest and comparing it with spans of other recordings. |
| Record | A [voice reference intent](voice-reference-intents.md) (`vri_`). | A separate consent record per person. Its form is an open question. |
| Requires | A current grant whose fresh check is usable, the exact granted span, and source audio that is retained, unexpired and attested by [writer commitments](wav-block-commitments.md). | A consent whose subject is the person, whose purpose is named, which has an explicit expiry, and which is not revoked or expired. |
| Ends | Revoke, any automatic end of the intent, or the audio deadline. | Revocation, expiry, or any stop event listed below. |
| Does not cover | Keeping the feature after the call. | Deriving a new feature. That always needs a new usable intent. |

An admin's `confirm_consent` on an intent covers derivation only. It must never be read as consent B.

## Stages and what each stage requires

| Stage | Meaning | Required at that moment |
| --- | --- | --- |
| Derive | Compute a feature in memory from the approved span. | Feature setting on, a usable intent, the exact granted span, attested source audio, and a successful probe. |
| Retain | Write the derived feature at rest. | Everything for derive in the same operation, plus a valid consent B whose purposes include retention, no stop event, the reference count and storage bounds, and an available encryption key. |
| Match | Compare a retained feature with a span of another recording. | A valid consent B for the purpose `suggest_for_human_review`, no stop event, the same extractor as the query, a different recording from the source, and a decryptable envelope. |

For the first trial, the only reuse purpose this design permits is `suggest_for_human_review`: a match result is a proposal that a
human checks and then confirms through the normal link operation. A purpose of automatic relabeling, linking,
naming or task assignment is refused, even if a consent record lists it. Automatic linking for strongly
supported matches is a later goal, not part of this trial. Consider it only after supported matches are
validated on held-out speakers and recordings, a separate opt-in is defined, and tentative links can neither
train future matches nor change task owners before review.

A retained reference does not need the source audio for matching. Whether it may outlive the audio is decided in
the next section.

## Routine audio expiry and erasure are different

The source audio expires 10 days after recording ([security.md](security.md)). That rule also says every
derivative expires then, and a derived voice feature is a derivative. Therefore:

- **Default:** a retained reference ends when its source audio's deadline passes, the same as its intent. This
  needs no policy change.
- **Exception, only if decided for production:** a reference may outlive *routine* audio expiry only if the
  operator expressly configures it, consent B covers retention beyond the audio for a stated period, and every
  such reference is recorded in an audit log when the audio expires. This exception changes the retention policy
  in [security.md](security.md), so it needs its own decision and documentation change. This document does not
  make that change.
- **Erasure is never routine expiry.** An explicit erasure of the source segment or transcript, or deletion of the
  audio by an admin, ends the reference even under the exception.

## Stop events

Each event ends the use of the affected references at once and permanently. "Ends" means three things. The
reference is refused at every stage from that moment. Its ciphertext is deleted in the same transaction as the
event; for an expiry, which has no event, it is deleted by the next purge but is refused from the deadline itself.
A tombstone is kept. A tombstone holds only the reference id, the reason and the time. It holds no vector, name or
person attribute.

| Event | Scope | Reason |
| --- | --- | --- |
| Erasure of the source segment or transcript, or erasure of the reference | References derived from that segment or recording, or that one reference | `erased` |
| Unlink, link correction or slot removal for the source slot | References derived from that slot | `unlinked` |
| Speaker reassignment of the source segment, or relinking the slot to another person | References derived from that segment or slot | `reassigned` |
| Person deletion, or the person withdraws from voice reuse | All references of the person | `profile_withdrawn` |
| Revocation of consent B | All references covered by that consent | `consent_revoked` |
| Expiry of consent B | All references covered by that consent | `consent_expired` |
| Audio deadline passes (default) | References of that recording | `audio_expired` |
| The extractor changes (namespace, fingerprint or dimension) | References of the old extractor | `extractor_retired` |

**No resurrection.** An ended reference never becomes usable again:

- Relinking the same slot to the same person, a new consent, or a person with the same name does not revive it.
  A new reference needs a new intent, a new derivation and a valid consent, and it gets a new id.
- A retry or replay that names an ended reference id is refused. Reference ids are random and never reused.
- Every use checks the tombstones first, in the same read snapshot as the consent check.
- **Stale backups.** Restoring an older database can bring back ciphertext that was deleted later. The
  tombstones, the consent revocations and the person withdrawals must therefore also be kept in a ledger outside
  the database backup. The reference service must prove the ledger covers the latest authoritative revocation
  checkpoint, kept independently of everything being restored; comparing the ages of two restored files cannot
  detect an old but matching pair. Reapply the ledger before opening reference access. A stop event must not
  be acknowledged until both the authoritative revocation and the local stop are durable. Until crash recovery
  reconciles them, or whenever the checkpoint cannot be verified, reference access stays disabled.

## Bounds

The values below are proposals for review. A request that would exceed a bound is refused. Nothing is evicted
silently.

| Bound | Proposal | Basis |
| --- | --- | --- |
| References per person | 5, at most one per source recording | The [match preview](voice-match-preview.md) counts support per recording, so several references from one recording add no support. |
| References in total | 500 | This keeps the comparison work under the preview's limit of 2,000 templates. |
| Vector size | At most 1,024 dimensions of 32-bit floats (4 KiB) | `MAX_DIMENSION` of the match preview. |
| Envelope size | Vector size plus a fixed overhead for the header, nonce and tag | This lets total storage be checked as count × maximum envelope size. |

## Identity and scope

- A reference id is opaque: `vrr_` plus 32 random hex digits, never reused. It is bound to exactly one
  `person_id` and one source intent. Neither binding can change.
- The reference store holds no display name, attribute, label, text or audio. A match result carries only the
  opaque `person_id` and is visible to admins only.
- Only a display name that is already authorized through a confirmed link may travel to search, as it does today
  ([confirmed-people.md](confirmed-people.md)). A match candidate never reaches search, MCP or read scope.

## Model binding

Each reference is bound to its extractor: `namespace`, the model file's SHA-256 `fingerprint`, and `dimension`
(`ExtractorSpec`). It is compared only with a query of the identical extractor. There is no conversion between
models. After a model change, old references end (`extractor_retired`). A replacement can only be derived from
source audio that is still retained, so a model change effectively discards references whose audio has expired.

## Encryption at rest (requirements only)

A first unwired envelope now exists behind an optional extra. It does not manage keys, decide eligibility or
prevent rollback. See [Voice reference envelope](voice-reference-envelope.md). An unwired library that stores
envelopes in a separate SQLite file now exists too. It does not provision consents, apply stops, erase or manage
keys. See [Encrypted voice reference store slice](voice-reference-store.md).

No cryptography is implemented here, and no library is added. A later change must meet these requirements:

- Use the authenticated encryption (AEAD) construction of a vetted, maintained library with its documented
  defaults. Do not write custom primitives, modes, padding or key derivation.
- Bind the context as associated data: envelope version, reference id, person id, extractor spec and key id. A
  ciphertext moved to another row, person or extractor then fails to decrypt.
- Generate nonces as the library's documentation requires for the chosen construction.
- **Key separation.** The reference key is used for nothing else. It is stored on the VPS, outside the database
  file, the audio directory, the image, the repository and `.env`. The key file is readable only by the service
  user, and backups of the database do not contain it.
- **Rotation.** A new key gets a new key id. Envelopes are re-encrypted in bounded batches, and the old key is
  destroyed after none remain. Rotation never extends an expiry and never revives a tombstoned reference.
- **Restore and lost key.** A restored database without its matching key, a key id that is unknown, or a failed
  authentication refuses that reference. A lost key makes every reference it protected unusable for good, and no
  recovery path exists. Replacements must be derived again from retained audio.

## Where data may go

References, vectors, envelopes, keys and similarity scores stay on the VPS. They never enter Dot, Claude, GitHub,
issue or pull request text, logs, MCP, search or read scope. Off-host backups of references are an open question.

Logs and admin metadata hold only fixed codes, counts and opaque ids where an admin needs them. They hold no
vector, score, name, attribute, path or key material.

## Abstention and calibration

- A match returns a candidate only when the match preview's absolute similarity, margin and support thresholds are
  all met. Otherwise it returns `unknown`, and `unknown` is the expected outcome for strangers.
- The current thresholds are provisional and uncalibrated. Matching must not run in production until they are
  derived from consented, non-production Japanese recordings with realistic noise, and the false-accept and
  false-reject rates at the chosen thresholds are documented.
- A candidate never changes a label, link, display name or task owner by itself.

## Test matrix for a future eligibility helper

A later change should add a pure helper that decides, for one stage and one purpose, whether a reference may be
used, plus tests that use synthetic values only. Each row below is one test. "Refused" means the helper returns
the stated code and nothing is stored or compared.

A first helper for the retain and match stages now exists as an unwired library. Its differences from this table
are listed in [Voice reference reuse eligibility](voice-reference-eligibility.md).

| # | Condition | Stage | Expected |
| --- | --- | --- | --- |
| 1 | Usable intent, exact span, attested audio, probe succeeded | derive | Allowed |
| 2 | Same as 1 but the intent was revoked | derive | Refused: `intent_not_usable` |
| 3 | Same as 1 but the span differs from the granted span by 1 ms | derive | Refused: `span_mismatch` |
| 4 | Derive allowed, but no consent B exists | retain | Refused: `reuse_consent_missing` |
| 5 | Only the intent's `confirm_consent` is present, not consent B | retain | Refused: `reuse_consent_missing` |
| 6 | Consent B covers another person | retain | Refused: `reuse_consent_missing` |
| 7 | Consent B expires exactly now | retain, match | Refused: `reuse_consent_expired` |
| 8 | Consent B was revoked | retain, match | Refused: `reuse_consent_revoked` |
| 9 | Valid consent; the person already has 5 references | retain | Refused: `person_reference_limit` |
| 10 | Valid consent; the total is already 500 | retain | Refused: `total_reference_limit` |
| 11 | Valid consent; the person already has a reference from the same source recording | retain | Refused: `source_recording_already_used` |
| 12 | Valid consent, within bounds, persistence setting off | retain | Refused: `persistence_disabled` |
| 13 | Valid consent; purpose `automatic_relabel` requested, even if consent lists it | match | Refused: `purpose_not_permitted` |
| 14 | Valid consent; the query extractor fingerprint differs | match | Refused: `extractor_mismatch` |
| 15 | Valid consent; the query is from the source recording | match | Refused: `same_recording` |
| 16 | Each tombstone reason from the stop events table | retain, match | Refused: `reference_ended` |
| 17 | Tombstoned, then the slot is relinked to the same person and a new consent is given | match | Refused: `reference_ended` |
| 18 | Audio routinely expired, retention exception off | match | Refused: `audio_expired` |
| 19 | Audio routinely expired, exception configured and consent covers it | match | Allowed |
| 20 | Audio erased by an admin, exception configured | match | Refused: `reference_ended` |
| 21 | Restore: the ledger is missing or freshness cannot be proven, including a matching stale pair | match | Refused: `ledger_not_current` |
| 22 | Every refusal | any | The result carries no vector, score, name or path. |

Tests of encryption (tampered tag, moved ciphertext, unknown key id, rotation and lost key) belong to the change
that adds the vetted library.

## Questions to decide before production

1. What form consent B takes: who may give it, how it is recorded and verified, and whether an admin's assertion is
   enough. Agentch does not assume consent.
2. The maximum period of consent B, and whether expiry warns anyone beforehand.
3. Whether references may outlive routine audio expiry at all. If so, for how long, who configures it, and how the
   audit log is kept and reviewed. This changes the retention policy in [security.md](security.md).
4. How a person withdraws from voice reuse, and who records the withdrawal.
5. The per-person and total bounds, and whether reaching a bound is only refused or also reported.
6. The vetted cryptography library and its version, where the key file lives, who may read it, how rotation is
   scheduled, and how key loss is detected.
7. Where the tombstone and revocation ledger lives, how its integrity is checked, and how it survives a restore.
8. Whether references may be included in off-host backups, and for how long such backups are kept.
9. The calibration data set, the consent for that data, and the acceptable false-accept and false-reject rates.
10. Whether the source recording's owner must also agree when another person's voice in it is retained.
11. Who reviews a candidate, and how a review result becomes a link through the existing link operation.
