# Confirmed people (Issue #66, first slice)

Schema 17 adds a small admin-curated registry of **people** and an explicit **link** from one recording-local
speaker slot (`recording_speakers`: recording + label + `speaker_id`) to one person. A person has one display
name and optional private attributes, and can be linked from any number of recordings. Agents can then
find what a confirmed person said across recordings.

What this slice does **not** do:

- No automatic matching. Nothing links a slot by itself: not equal chunk-local ordinals (`chunk_speaker`,
  [cloud-speaker-hints.md](cloud-speaker-hints.md)), not equal slot display names, not first-person wording,
  not audio. No voice embedding, voiceprint or raw voice sample is computed or stored. A later acoustic
  matcher (the eventual goal of #66) would have to *propose* links. A human would still confirm each one
  through the same link endpoint. That work needs its own review, retention and consent design.
- No change to labels, slot display names, segment speaker assignment, the self/owner marker, task owners,
  follow-ups, the Auday paths, ingest or the worker.
- No CLI or UI. The admin API below is the only write path.

## Data and visibility

| Item | Who sees it |
| --- | --- |
| `person_id` (`per_` + 32 hex, random, never reused) and `display_name` | Read scope and MCP, admin scope |
| `attributes` (up to 8 keys `^[a-z][a-z0-9_]{0,31}$`, values 1–200 visible characters) | Admin scope only |
| `revision`, timestamps, links with `speaker_id` and `linked_at` | Admin scope only |

Rules enforced by the API and backed by database constraints and triggers:

- **Bounded text.** Display names must have 1–64 visible characters after hidden and control characters are
  removed. Invalid input is 422 (Unprocessable Content: the request is well formed but its values are not
  allowed), and nothing is written.
- **No accidental duplicates.** The normalized name (NFKC + casefold) is unique. A second registration of
  the same name returns `409 person_name_taken` (Conflict: the request clashes with existing data), and the
  message names the existing `person_id`. A retry after a lost response ends the same way. Give two
  different people with the same name distinguishable names.
- **Optimistic updates.** `PATCH` and `DELETE` need the `revision` you read. A stale value returns
  `409 revision_conflict`. Every write runs in one `BEGIN IMMEDIATE` transaction, so concurrent admins are
  serialized and the loser gets a 409 instead of silently overwriting the other change.
- **Exact slot.** A link request repeats the slot's current `speaker_id`. A `speaker_id` from another label
  or another recording returns `409 speaker_slot_mismatch`. An unknown recording, label or person returns
  404 (`recording_not_found`, `speaker_not_found` or `person_not_found`).
- **Explicit expectation.** A link request carries `expected_person_id`: the person the slot is linked to
  now, or `null` when it has none. A mismatch returns `409 person_link_conflict`. Replaying a successful
  request returns `changed: false`.
- **One slot per person per recording.** Linking a second slot of the same recording to the same person
  returns `409 person_already_linked_in_recording`. If diarization split one person into two labels, first
  reassign the segments to one slot (`PUT .../segments/{id}/speaker`).

## Request sequence (copyable)

```sh
BASE=http://127.0.0.1:8000
ADMIN="Authorization: Bearer $AGENTCH_ADMIN_TOKEN"
READ="Authorization: Bearer $AGENTCH_READ_TOKEN"
REC=rec_...   # a transcribed recording

# 1. Register a person (attributes are optional and admin-only).
curl -s -X POST "$BASE/v1/admin/people" -H "$ADMIN" -H 'Content-Type: application/json' \
  -d '{"display_name": "Person Alpha", "attributes": {"team": "example"}}'
# -> 201 {"person_id": "per_...", "revision": 1, ...}
PERSON=per_...

# 2. Read the recording's slots and pick the label you verified by listening or reading.
curl -s "$BASE/v1/recordings/$REC" -H "$READ"      # speakers[].label and speakers[].speaker_id
SPK=spk_...

# 3. Link that exact slot (expected_person_id null = the slot has no link yet).
curl -s -X PUT "$BASE/v1/admin/recordings/$REC/speakers/A/person" -H "$ADMIN" \
  -H 'Content-Type: application/json' \
  -d "{\"person_id\": \"$PERSON\", \"speaker_id\": \"$SPK\", \"expected_person_id\": null}"

# 4. Agents: list people, then search by person or show the confirmed person per hit (opt-in).
curl -s "$BASE/v1/people" -H "$READ"
curl -s -G "$BASE/v1/search" -H "$READ" --data-urlencode 'q=資料' --data-urlencode "person_id=$PERSON"
curl -s -G "$BASE/v1/search" -H "$READ" --data-urlencode 'q=資料' --data-urlencode 'include_person=true'

# 5. Correct a wrong link (expected_person_id = the current, wrong person), or remove it.
curl -s -X PUT "$BASE/v1/admin/recordings/$REC/speakers/A/person" -H "$ADMIN" \
  -H 'Content-Type: application/json' \
  -d "{\"person_id\": \"per_OTHER\", \"speaker_id\": \"$SPK\", \"expected_person_id\": \"$PERSON\"}"
curl -s -X DELETE "$BASE/v1/admin/recordings/$REC/speakers/A/person?speaker_id=$SPK&expected_person_id=per_OTHER" \
  -H "$ADMIN"

# 6. Rename or change attributes (omitted fields stay; "attributes": null clears them).
curl -s -X PATCH "$BASE/v1/admin/people/$PERSON" -H "$ADMIN" -H 'Content-Type: application/json' \
  -d '{"expected_revision": 1, "display_name": "Person Alpha (team)"}'

# 7. Delete the person, its attributes and all of its links in one transaction.
curl -s -X DELETE "$BASE/v1/admin/people/$PERSON?expected_revision=2" -H "$ADMIN"
# -> {"deleted": true, "links_removed": N}
```

Admin reads: `GET /v1/admin/people` (paged by `limit`/`offset`) and `GET /v1/admin/people/{person_id}`.
These include attributes, `link_count` and up to 100 links (`links_truncated` shows whether more exist).

## After removal

- **Unlink or relink**: the next search no longer returns that slot for the old `person_id`, and
  `confirmed_person` shows the new state.
- **Person deletion**: `GET /v1/people/{id}` and `GET /v1/search?person_id={id}` return
  `404 person_not_found`, so an agent can tell "deleted or unknown person" from "no matching speech". The id
  is random and never issued again. Slots, labels, slot display names and other people stay unchanged. The
  person's voice reference intents (schema 18, [voice-reference-intents.md](voice-reference-intents.md)) are
  deleted in the same transaction.
- **Transcript erasure** (whole recording) deletes the recording's links together with its slots. The
  people stay in the registry and keep their links to other recordings. A link added or removed after a
  preview changes the `transcript_mutations` counter, so that preview returns `409 stale_preview`.
- **Segment erasure** deletes a slot that no other segment or task uses, and also deletes that slot's link.
  Other slots keep their links.
- Rollback: every operation is one transaction, so a refused or failed request leaves nothing behind.

## Compatibility and rollout

- **Migration 16 → 17** creates two empty tables and their triggers in one transaction. No existing row
  changes. The schema version check refuses to run an older build against a version-17 database, so to roll
  back, restore a version-16 backup. The registry does not exist in that backup.
- **Existing search adapters are pinned to the old shape.** Without `person_id` or `include_person`,
  `/v1/search` returns byte-for-byte the same body as before (a regression test pins this). Recordings,
  segments, tasks and follow-ups do not include `confirmed_person` at all.
- **Rollout for an adapter or agent**:
  1. Upgrade the server and register people. Existing adapters keep working unchanged.
  2. Update the adapter to send `include_person=true` (or `person_id=...`) and to read `include_person: true`
     and each result's `confirmed_person` (`null` means unconfirmed, not "someone else").
  3. MCP: `search_transcripts` keeps its existing inputs and response. Use
     `list_confirmed_people` (id and name only) and `search_confirmed_person` (requires
     `query` and `person_id`, includes `confirmed_person` on each result). A client
     that pins the tool list must accept the two additions.

## Limitations

- Only search shows `confirmed_person` (HTTP `/v1/search` with the opt-in parameters and the MCP tool
  `search_confirmed_person`). Recording, segment-context and task views do not show it yet.
- Coverage depends on humans: speech by a registered person in an unlinked slot is not found by `person_id`.
- Attributes are free text that an admin chooses. Keep them minimal, because they are personal data. They
  are deleted with the person but are not encrypted at rest (the same as every other column in the
  database).
- Restoring an older backup can reintroduce a removed name, private attributes or link. Keep a separate
  record of removals and reapply them before reopening a restored archive for read access.
