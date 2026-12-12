# Voice reference intents (Issue #66, admin-only authorization slice)

[日本語](voice-reference-intents.ja.md)

Schema 18 lets an admin record an explicit, revocable **intent**: authorization to use one exact span of one
segment as a *future* voice reference for one confirmed person. A human chose the span, and the slot is already
linked to that person ([confirmed-people.md](confirmed-people.md)). The intent is authorization metadata only.

What this slice does **not** do:

- It does not read, decode or copy audio. It does not extract, compute, store or compare a voice vector. The
  bounded extractor ([voice-span-embedding.md](voice-span-embedding.md)) and the match preview
  ([voice-match-preview.md](voice-match-preview.md)) are still not called by anything.
- It does not link, name or rename a speaker, and it does not change labels, segments, tasks or people.
- Read scope, MCP, search and recording views never show intents.
- It adds no worker step, scheduler or CLI command. Nothing uses an intent yet. Issue #66 is **not** complete.

## Default off

| Setting | Default | Effect |
| --- | --- | --- |
| `AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED` | `false` | While it is off, preflight and grant return `404 voice_reference_intents_disabled` (not found: the feature is disabled) and write nothing. Listing, reading with a fresh check, and revoking stay available to admins in every mode, so turning the feature off never prevents a revocation. |

For Docker Compose, set this variable in `.env` and recreate the API service. An admin can still inspect the stored grant or revoke it while the feature is off, but the fresh check reports `usable: false`.

Every route needs an admin bearer token, the same as every other admin route. Read and ingest tokens get
403 (Forbidden: wrong scope), and a missing token gets 401 (Unauthorized). The API uses no cookies, so there is no
cross-site request forgery (CSRF) surface.

## What a preflight checks

A request names every identity explicitly: `person_id` with `expected_person_revision`, `recording_id`,
`label` with `speaker_id`, `segment_id` with `expected_segment_revision_version`, and the span as integer
centiseconds `start_cs`/`end_cs` on the original recording timeline. One centisecond is exactly 10 ms, or 160
samples at 16 kHz, so all checks use integer arithmetic. An unknown person, recording, segment or slot is 404
(`person_not_found`, `recording_not_found`, `segment_not_found`, `speaker_not_found`). Every other problem is a
blocker. Blockers are always reported in this order:

| Blocker | Meaning |
| --- | --- |
| `recording_not_transcribed`, `job_not_finished`, `transcript_erased` | The transcript is not final, a job could still publish, or the transcript was erased. |
| `person_revision_mismatch` | The person changed (rename or attributes) after the admin read it. |
| `speaker_slot_mismatch`, `slot_not_linked_to_person` | The slot's `speaker_id` differs, or the slot is not linked to this person now. |
| `segment_revision_mismatch` | The segment's transcript revision differs from the one the admin read. |
| `segment_speaker_unknown`, `segment_speaker_mismatch` | The segment has no speaker, or it belongs to another slot. |
| `segment_overlap`, `erased_segment_extent_unknown` | Another segment (or an erased one) overlaps the chosen segment, or an erased segment's extent is unknown. A single speaker cannot be confirmed then. |
| `span_not_in_segment`, `span_length_out_of_bounds`, `span_not_in_chunk`, `recording_duration_unknown`, `span_not_in_recording` | The span must lie inside the segment, its chunk and the recording, and must be 3–15 s long (300–1500 cs). These are the bounds of the extractor, and a span is refused, never clamped. |
| `audio_purged`, `audio_expired`, `original_audio_missing`, `original_audio_conflict`, `chunk_audio_missing` | The audio must still be retained and unexpired, according to database metadata only. No file is opened. |
| `segment_has_active_intent` | One active intent per segment at most. |

Without blockers the preflight returns a `preflight_token`. The token is a SHA-256 fingerprint over the request,
every fact listed above and the recording's `transcript_mutations` counter. That counter only grows and changes
with any link, segment or intent change of the recording. The token contains no time, so it stays the same
while nothing changes. The preflight writes nothing.

## Grant, replay, fresh check and revoke

```sh
BASE=http://127.0.0.1:8000/v1/admin/voice-reference-intents
ADMIN="Authorization: Bearer $AGENTCH_ADMIN_TOKEN"
REQ='{"person_id":"per_...","expected_person_revision":1,"recording_id":"rec_...","label":"A",
      "speaker_id":"spk_...","segment_id":42,"expected_segment_revision_version":0,"start_cs":130,"end_cs":530}'

# 1. Read-only preflight: blockers, or a token.
curl -s -X POST "$BASE/preflight" -H "$ADMIN" -H 'Content-Type: application/json' -d "$REQ"

# 2. Grant. The admin listened, confirms that only this person speaks in the span, and confirms consent.
#    The body is the same request plus three fields.
curl -s -X POST "$BASE" -H "$ADMIN" -H 'Content-Type: application/json' \
  -d '{"person_id":"per_...","expected_person_revision":1,"recording_id":"rec_...","label":"A",
       "speaker_id":"spk_...","segment_id":42,"expected_segment_revision_version":0,"start_cs":130,"end_cs":530,
       "preflight_token":"vrp_...","confirm_single_speaker":true,"confirm_consent":true}'
# -> 201 {"intent_id": "vri_...", "state": "active", "span": {"start_cs":130, ..., "start_sample":20800, ...}}

# 3. Fresh check: the stored intent plus check.usable against the live state (read-only).
curl -s "$BASE/vri_..." -H "$ADMIN"

# 4. Revoke (the body repeats the id). Ending is terminal.
curl -s -X POST "$BASE/vri_.../revoke" -H "$ADMIN" -H 'Content-Type: application/json' \
  -d '{"intent_id":"vri_...","confirm":true}'
```

- **Stale grant.** The grant recomputes the preflight in one `BEGIN IMMEDIATE` transaction. A different token
  returns `409 stale_preflight` (Conflict: the state changed). This also covers an unlink followed by a relink to
  the same person within the same millisecond. A grant with blockers returns `409 preflight_blocked` with
  `blockers`. Both write nothing.
- **Idempotent replay.** Tokens are unique per intent. Replaying a successful grant returns the same intent
  with `200` and `changed: false`. The same token with any other field returns `409 preflight_token_mismatch`.
- **No resurrection.** Replaying a grant after a revoke returns `409 intent_revoked`. After an automatic end it
  returns `409 intent_invalidated`, and after the audio deadline `409 intent_expired`. A new grant needs a new
  preflight and creates a new `intent_id`.
- **Fresh check.** `check.usable` is true only for an active intent whose request still passes the preflight
  and whose bound facts are unchanged. Those facts are the person revision, link, recording content hash,
  segment, revision, audio files and audio deadline. Any later use must run this check first.
- **Revoke** works on an active or expired intent. Revoking an ended intent returns `changed: false`.

## Scoped invalidation

Database triggers end an active intent (`state: "ended"`, `ended_reason`) only when a fact it depends on changes.
Other spans, slots and recordings keep their intents.

| Event | `ended_reason` | Intents affected |
| --- | --- | --- |
| Unlink, link correction, or slot removal by segment erasure | `link_removed` | Intents of that recording and label. Relinking does not revive them. |
| Person update (rename or attributes) | `person_changed` | All intents of that person. A rename never carries an intent over to whoever the new name means. |
| Transcript correction or clear of the segment | `segment_revised` | Intents of that segment. |
| Speaker reassignment of the segment | `segment_speaker_changed` | Intents of that segment. |
| A new segment that overlaps the bound segment | `segment_overlap` | Overlapping intents of that recording. |
| Retention purge, or deletion of the original or the span's chunk file | `audio_deleted` | Intents of that recording or that file. |
| A change of the audio deadline (for example a clock correction) | `audio_retention_changed` | Intents of that recording. |
| The audio deadline passes | (computed `state: "expired"`; nothing is written) | Intents of that recording. |

Deleting the person, erasing the segment, or erasing the whole transcript **deletes** the intents. Every id
involved is random (`per_`, `rec_`, `spk_`, `vri_`) or never reused (`segments.id` is AUTOINCREMENT and has an
erasure tombstone), so an equivalent identity cannot be recreated. A recreated person with the same name gets a
new `person_id` and needs a new link, a new preflight and a new grant.

## Data kept

An intent row holds ids, the span in centiseconds, revisions, the recording's content hash, the ids of the
original and chunk audio files, the audio deadline, timestamps and the admin token id. It holds no audio, text,
names, attributes or vectors. The identity and span cannot be updated; the only allowed change is one terminal
`ended_reason`, and a database trigger enforces that. An insert trigger re-checks the live facts as a backstop.
Every insert, update and delete bumps `transcript_mutations`, so an earlier erasure preview becomes stale.

## Compatibility and rollback

- **Migration 17 → 18** creates one empty table, its indexes and its triggers in one transaction. No existing row
  changes. Default responses, search, MCP tools and recording views are unchanged.
- An older build refuses a version-18 database. To roll back, restore a version-17 backup. Intents do not exist
  in that backup.
- Restoring any older backup can bring back an intent that was revoked or deleted later. Keep a separate record
  of revocations and reapply it before using a restored archive.

## Not yet done

- No extraction step uses an intent in the running service, and no vector is stored, encrypted or retained. A
  library-only probe ([voice-reference-probe.md](voice-reference-probe.md)) checks whether the span of one active
  intent can be read from its stored chunk and embedded. It returns only a status, discards the vector, and is not
  called by any route, command or worker.
- Nothing confirms automatically that only one person speaks in a span. The admin's `confirm_single_speaker`
  plus the overlap checks above are the only evidence.
- The consent itself (who agreed, when, and how) is recorded outside Agentch. `confirm_consent` records only that
  an admin asserted it.
