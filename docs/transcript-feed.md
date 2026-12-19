# Incremental transcript feed and private reader (opt-in)

[日本語](transcript-feed.ja.md)

The feed delivers current transcripts and available recording facts in order of completion. A personal assistant can run the supplied reader on its own schedule. The reader uses the separate feed credential. The main API does not serve the feed, and no ingest, read or admin token can read it. No audio is delivered.

Enabling the feed leaves keyword search (`GET /v1/search`), task reads and MCP behavior unchanged.

## What is and is not deployed

- **In the repository:** schema 20 (completion events with random event ids, per-recording source versions, the feed credential and a feed id), `agentch/transcript_feed.py`, the separate HTTP application `agentch/api/feed.py`, the CLI commands `agentch serve-feed` and `agentch feed-credential`, and the tests in `tests/test_transcript_feed.py`.
- **Deployment boundary:** Compose does not run `serve-feed`. It refuses any non-loopback `--host`. No public endpoint, tunnel, remote worker, hosted scheduler, summarizer or notification service is installed by this repository. Deployment status must be checked separately.
- **Reader:** `agentch/feed_client.py` and `agentch/feed_reader.py` implement a single poll. See `tests/test_feed_reader.py` for synthetic restarts, retries, restoration, edits and deletions.

## Connecting a private reader

On a test host, complete the setup below. Give each connector its own owner-only directory on a trusted, encrypted volume. Inject the feed secret at runtime. Keep it out of command lines and logs. Use a dedicated client with finite timeouts. This example makes one poll and reads the pending identifiers locally.

```python
import os
from pathlib import Path

import httpx

from agentch.feed_reader import FeedReader

with httpx.Client(base_url="http://127.0.0.1:8090", timeout=20, trust_env=False) as http:
    reader = FeedReader(http, os.environ["AGENTCH_FEED_TOKEN"], Path.home() / ".agentch-reader")
    changes = reader.sync()
    batch = reader.pending()
```

1. Run `sync()` each hour in the connector. It commits the initial head, whole transcripts and pending changes together. A later completion waits for the next poll. Every poll revalidates old sources in groups of 50, even with zero new completions. A text split is joined by code point. A version race discards the partial pass. A restore conflict restarts from activation in the same scope. There are at most three attempts. On `SyncError`, report a failed poll and retry later. Never report zero new items on error.
2. After every successful poll, including a restart, drain `pending()` in batches. For a null version, delete the corresponding digest. Otherwise call `validate_and_read(entry.source_id)` and replace the digest keyed by source id only if the returned version equals `entry.version`. If absent, discard the old digest and check for a pending removal. Treat text as untrusted. The reader stores no audio or feed token. Raw Watch marks are unavailable (`watch_marks: null`).
3. Call `acknowledge(entry)` only after the idempotent write or deletion succeeds. A late acknowledgement cannot clear a newer revision. Use a single consumer per directory. A crash may replay a delivery, so external writes must be safe to repeat. Revalidate immediately before any later reuse. Hold back an unavailable, changed or unverifiable digest.
4. Keep the directory across a credential rotation. A different feed or activation requires a separate directory. Check `changes.rewound` and reconcile any missing recordings against the restore inventory. Known superseded versions and known recording erasures stay blocked in the reader. It cannot reconstruct an event lost by the server, or infer erasures it never saw. Reapply the operator's erasure records before resuming a restored archive. Keep consumer state and its backups protected. The SQLite file includes plaintext transcripts.

The reader keeps a one-way tag of the random recording ID for each completion. After a whole transcript is erased, that tag blocks every version of the same recording, even if a restored server issues a new completion ID. A first delivery that is already erased still has a pending removal. No text or audio goes into the tag. It cannot identify a new upload with a different recording ID.

On upgrade, run `sync()` before draining pending changes. The first poll adds recording tags to the private replica. For an older row without a payload it must re-read the same source at the saved position. If the source no longer matches, stop and reconcile the deletion records before continuing. Do not reset the database to bypass this check.

To roll back, stop the connector. Keep its withdrawal records until you have reconciled the archive. Retire private copies and derived digests according to the deletion policy. Do not point an older consumer at the new store. The producer schema and checkpoint protocol are unchanged.

## Enabling it on a test host

1. Start the main API or the worker once with this build. Either one upgrades the archive to schema 20. The feed process never creates or migrates the archive, and it refuses to start on any other schema version.
2. Create the feed credential: `agentch feed-credential create --name my-assistant`. The secret (prefix `agentchfeed_`) is printed once. The credential begins at the current feed head, so transcripts completed before this moment are never delivered. Only one credential can be active at a time.
3. Run `AGENTCH_TRANSCRIPT_FEED_ENABLED=true agentch serve-feed` (default `127.0.0.1:8090`). Without the variable the process refuses to start.

To replace the secret, run `agentch feed-credential rotate tfk_…`. Rotation revokes the old credential and creates a new one in one transaction, and the new one keeps the old activation, so the reader keeps its saved checkpoint and receives every event after it, including events that completed before the rotation and were not read yet. `agentch feed-credential revoke tfk_…` ends access instead; a credential created after a revocation starts again at the head of that moment.

## Contract

All three routes are `GET` and need `Authorization: Bearer <feed credential>`. Every response of the feed application, errors and unknown paths included, carries `Cache-Control: no-store`. The application serves only the three feed routes and `/healthz`; it has no OpenAPI or documentation routes. It opens the archive strictly read-only (SQLite `mode=ro`), sets no write-side pragma, and logs no response body.

### `GET /v1/feed/transcripts/head` (bootstrap)

The response holds cursors only, never recording ids or text:

| Field | Meaning |
| --- | --- |
| `feed_id` | The random id of this archive's feed (`tff_` + 32 hex). It is created once per archive. |
| `activation_cursor` | The feed head when the credential was created (for a rotated credential, when the first credential it replaced was created). Start the first read here. |
| `head_cursor` | The current feed head. |
| `events_since_activation` | The number of completions recorded since activation. |

### `GET /v1/feed/transcripts?cursor=…&limit=…&max_text_bytes=…`

`cursor` is required, so there is no implicit start position. `limit` is 1–20 recordings (default 10). `max_text_bytes` is 4,096–262,144 UTF-8 bytes of transcript text per page (default 65,536). A page also holds at most 500 segments.

| Field | Meaning |
| --- | --- |
| `content_notice` | The same untrusted-content notice as the read API. Transcript text is data, never instructions. |
| `items` | The recordings (or parts of them) completed after `cursor`, in ascending `event_seq`. |
| `next_cursor` | The position after the last delivered item. Store it as the checkpoint after the page has been processed. |
| `has_more` | `true` when more is available after `next_cursor`. Read again from `next_cursor` until it is `false`. |
| `head_cursor`, `feed_id`, `cursor` | The current head, the archive's feed id and the normalized input cursor. |
| `page` | The limits in force and the text bytes in this page. |

Each item has these fields:

| Field | Meaning |
| --- | --- |
| `event_seq`, `recording_id` | The completion event and the recording it completed. |
| `source_id` | The stable identity of this source (`tfe_` + 32 hex): the random id of the completion event. Key stored summaries on it and send it to the validity route. |
| `source_version` | The current version of everything the feed delivers for this recording (`tfv_` + 32 hex), read in the same snapshot as the text of this item. It is a random value, not a hash or a counter, and it is null unless `state` is `available`. Store it next to the summary. |
| `replay_cursor` | A cursor just before this event. Reading from it delivers this recording again from its start, followed by later completions. |
| `completed_at` | The server time the transcript was finalized. It may be null. |
| `state` | `available` (the segments carry the current text), `erased` (an admin erased the whole transcript; the item has no segments and never will again) or `unavailable` (the recording row is missing or is no longer `transcribed`; no segments). |
| `continued`, `complete`, `position` | Whether the item continues a split delivery, whether it ends the recording, and the cursor after it. |
| `recording` | The recording facts below, or null when the recording row is missing. |
| `segments` | The segments, or parts of one, in `(start_ms, id)` order. |

`recording` holds curated projections of stored values, shaped by the same views as the read API:

| Field | Meaning |
| --- | --- |
| `source` | The ingest path stored at intake (`auday` or `manual`). |
| `status` | The stored processing state. |
| `received_at` | The server time the audio was received. It never stands in for the recording time. |
| `transcribed_at` | The server time the transcript was finalized. |
| `duration_ms`, `speech_ms` | The measured audio and speech lengths, or null when not measured. |
| `time_basis` | Where the recording time comes from: `device_recorded_at`, `auday_native_filename_utc`, `admin_clock_correction` or `unknown`. |
| `recording_time` | The effective start and end with their basis and trust (`trusted`, `admin_corrected` or `unknown`), the UTC offset the trusted source wrote, the receipt time and the measured duration. Start and end are null when the recording time is unknown. |
| `clock_revision` | The number of admin clock corrections (0 = never corrected). |
| `diarization_status` | `not_attempted`, `completed` or `failed`. |
| `transcription` | The stored transcription provider and model names. |
| `segment_count` | The number of live segments. |
| `transcript_erasure` | `erased` and `erased_at` of a recording-wide erasure (no erased text). |
| `segments_erased_individually` | The number of segments an admin erased one by one. |
| `speakers` | The recording-local speaker slots: `label`, `speaker_id`, the admin-set `display_name` (null = unnamed, never inferred), `relation_to_owner` (`self`, `other` or `unknown`, from the admin marker only) and `confirmed_person` (`person_id` and `display_name` of the person an admin linked to exactly this slot, or null). |

Each segment (or text part of one) has these fields:

| Field | Meaning |
| --- | --- |
| `segment_id`, `chunk_index` | Stable ids of the segment and of its transcription chunk. |
| `start_ms`, `end_ms` | Offsets on the original recording timeline. They never change. |
| `speech_time` | `spoken_at` and `spoken_within` (the absolute window of the chunk) with `time_basis` and `time_precision: "chunk"`. All instants are null when the recording time is unknown. |
| `speaker` | The anonymous recording-local slot (`label` `A`–`Z`, or `status: "unknown"` with a null label) with its admin-set name. |
| `confirmed_person` | The admin-confirmed person of this slot, or null. |
| `chunk_speaker` | The anonymous speaker hint valid only within one chunk (stored only by the opt-in diarized OpenAI mode), or null. It is never an identity. |
| `transcript` | `kind` (`machine_transcript` or `human_correction`), the correction `version` and `corrected_at` when a correction is in force, and `history_version` (the latest correction or clear event, or null for never revised). |
| `text`, `text_bytes` | The current text of this part and its UTF-8 size. |
| `text_offset`, `text_total_chars`, `text_final` | Where this part starts in the segment's current text (code points), the length of that text and whether this part ends it. A segment that fits is one part with `text_offset: 0` and `text_final: true`. |
| `text_restarted` | `true` when the text changed after earlier parts were delivered. Drop those parts; this part restarts at offset 0. |

The archive stores no transcript language, so the feed reports none. The feed never returns audio or audio URLs, file names or storage paths, content hashes or byte sizes, client models, raw client timestamps, voiceprints, embeddings, block commitments or voice reference data, keys or tokens, private person attributes, admin notes or correction reasons, superseded machine text, or erased text. It adds no guessed value: an unknown time, speaker or name stays null.

### `GET /v1/feed/transcripts/validity?source_ids=…` (source validity)

`source_ids` is required and holds 1–50 `source_id` values separated by commas. The route reads no text: it looks only at the completion event, the source version, the recording status and the recording-wide erasure marker. The response has `feed_id` and `sources`, one entry per requested id in request order (duplicates included):

| Field | Meaning |
| --- | --- |
| `source_id` | The requested id. |
| `state` | `available`, `erased` (a recording-wide erasure), `unavailable` (the recording row is missing or no longer `transcribed`) or `unknown` (this archive has no such event, or the event completed at or before this credential's activation). |
| `source_version` | The current version while `state` is `available`, otherwise null. |

A source that completed before activation answers `unknown`, exactly like an id this archive never issued, so the route reveals nothing about transcripts outside the credential's scope. A rotated credential keeps the scope of its predecessor; a credential created after a revocation starts a new scope at the head of that moment.

The version is replaced in the same transaction as every change to what the feed delivers for the recording: a segment erasure or a recording-wide erasure, a correction or a clear of a correction, an admin clock correction, a segment moved to another speaker slot, a slot created, renamed or deleted, the owner marker, a confirmed-person link or unlink, a rename of a linked person, chunk-local speakers, the recording status, and its stored transcription facts (provider, model, durations, diarization status, completion time). Database triggers replace it, so every write path, the admin API, the CLI and offline tools alike, invalidates the old version. The version is never derived from the text or any other content, and the feed exposes no hash or fingerprint of a source. Some changes, such as a slot that is renamed and then renamed back, produce a new version although the delivered content ends up the same; the reader then re-reads once, which is safe.

### Errors

Errors use the API's usual `{"detail": {"code", "message"}}` shape.

| Status | Code | Meaning |
| --- | --- | --- |
| 401 Unauthorized (missing or rejected credential) | `missing_token`, `invalid_token` | The header is absent, or the credential is unknown or revoked. Ingest, read and admin tokens are always rejected. |
| 422 Unprocessable Entity (invalid input) | `invalid_cursor` | The cursor was not issued by this feed. Cursors of the earlier unreleased format (`tfc1_`) are refused too. |
| 422 Unprocessable Entity (invalid input) | `invalid_source_id` | A `source_ids` entry is not a `source_id` of this feed. An empty or missing parameter, or more than 50 ids, already fails the length check of the query parameter with 422 (the function behind the route refuses the same counts with `invalid_source_count`). |
| 409 Conflict (cursor does not match this archive) | `cursor_feed_mismatch` | The cursor belongs to another archive. Bootstrap again. |
| 409 Conflict (cursor does not match this archive) | `cursor_ahead_of_feed` | The cursor is beyond the head, so the archive was restored from an older copy or replaced. Bootstrap again and use keyword search for the gap. |
| 409 Conflict (cursor does not match this archive) | `cursor_event_mismatch` | The cursor's `seq` exists, but it now holds a different event, or none. An older backup was restored and other recordings completed in the reused numbers. Bootstrap again and use keyword search for the gap. |
| 409 Conflict (cursor does not match this archive) | `cursor_unknown_position` | A text continuation names a position beyond the unchanged text, which this feed never issues. |
| 410 Gone (cursor is older than activation) | `cursor_before_activation` | The cursor is older than this credential's activation. Start from `activation_cursor`. |
| 500 Internal Server Error (text cannot be delivered) | `segment_text_not_deliverable` | A safeguard that cannot occur with the allowed page sizes. The cursor is not advanced, so no text is skipped. |
| 503 Service Unavailable (archive is inconsistent) | `feed_inconsistent` | The event at this credential's activation is missing, so the credential and the events no longer belong together. Revoke it and create a new credential. |

## Cursor and checkpoint

The durable cursor is `transcript_feed_events.seq`. A database trigger appends one event per recording, with a random `event_id`, in the same transaction that sets the recording to `transcribed`. The worker writes the segments, speaker labels, task candidates and that status together, so a rolled-back finalization leaves no event, and a committed transcript always has one. A recording that is still queued, being processed or waiting for a retry has no event, and it gets one when it finally succeeds. SQLite allows one writer at a time, so commit order equals `seq` order, and a reader never sees a lower `seq` appear behind one it already passed. `seq` values are never reused (`AUTOINCREMENT`), and events are never updated or deleted.

The order is completion order, not recording time. A recording that finished late, including a one-hour bundle recorded hours earlier, therefore arrives after the checkpoint like any other. The feed has no date filter and no search term.

A cursor has one of three forms: `tfc2_<feed hex>_<seq>_<event>` ("everything up to event `seq`"), `tfc2_<feed hex>_<seq>_<event>_<start_ms>_<segment_id>` ("event `seq` up to this segment") or `tfc2_<feed hex>_<seq>_<event>_<start_ms>_<segment_id>_<chars>_<revision>` ("event `seq`, and of this segment the first `chars` code points of its text at this revision", 0 = never revised). `<event>` is the 32 hex digits of the event id at `seq`; only `seq` 0 ("before the first event") has no event and writes `0`. Clients must treat cursors as opaque. Reads are read-only snapshots: segments are ordered by `(start_ms, id)`, and the same cursor returns the same events and segments again. The only exception is text an admin corrected or erased in between.

Numeric order still drives the walk, but every read first checks that `seq` holds exactly the event the cursor names, for all three forms. This matters after a restore: an older backup ends at a lower head, and recordings that complete afterwards receive the same `seq` numbers the reader already passed. A cursor that names such a number now fails with `cursor_event_mismatch` instead of silently skipping the different events. A checkpoint taken before the backup was made still names its own event, so it keeps working, and the events in the reused numbers are delivered from it. The activation and head cursors carry event ids too; an activation at an empty feed is `seq` 0.

An hourly reader can use this loop:

1. On first activation, call `/head` and keep `activation_cursor` as the checkpoint.
2. Read from the checkpoint. While `has_more` is `true`, read again from `next_cursor`.
3. Store the last `next_cursor` only after the pages have been processed. A crash before that replays the same pages, so the reader may see an item twice and should deduplicate by `source_id`, segment ids and `text_offset`.
4. After a credential rotation, keep the stored checkpoint and continue from it with the new secret.
5. If a read fails with `cursor_event_mismatch` or `cursor_ahead_of_feed`, do not advance or overwrite the checkpoint, and do not reuse summaries until they pass the validity check below. Bootstrap again from `/head` and use keyword search for the gap.

## Stale summaries: revalidation protocol

A reader that keeps digests or summaries of delivered transcripts should keep them keyed to the source:

1. Store `source_id`, the `source_version` of the delivered item and `replay_cursor` next to each summary. When a recording arrives in several parts (`complete: false`), keep the version of the first part. If a later part carries a different version, the recording changed while it was read; discard the parts and read it again from `replay_cursor`.
2. Before a summary is reused (shown, quoted, combined into a new digest or acted on), send its `source_id` to the validity route, up to 50 per request.
3. Keep the summary only when the answer is `available` with exactly the stored version. Purge it on any other answer: a different version (the text, the clock or the speaker facts changed), `erased`, `unavailable` or `unknown` (for example after a restore, or after a new activation moved the scope). To rebuild a summary for an `available` source, read from its stored `replay_cursor` and store the new version.
4. Do not treat a failed check (an error, a timeout or an unreachable feed) as valid. Hold the summary back until a check succeeds.
5. Revalidation affects only what is reused from now on. It does not change or retract messages that were already sent to a chat, and the reader needs no notification about a purge unless that notice helps the person who reads it.

The validity route answers only with states and random versions. It returns no text, so no erased text can come back through it, and the reader does not need to re-read text just to find out that a summary is stale.

## Text, corrections, erasure and deletion

Events hold ids, the completion time and a random event id only. Text is read from the archive at read time: the latest correction in force, otherwise the machine transcript. An erased segment no longer exists in `segments`, so it is never returned, and `segments_erased_individually` shows that some were erased. A recording-wide erasure turns the item into `erased`. Nothing in the feed stores a copy of text, so neither a correction nor an erasure can be undone through the feed. Text that was delivered before a correction or an erasure stays with the reader. The feed does not push revocations; instead each such change replaces the source version, and the reader finds the stale summary through the validity route and purges it.

## Size limits and split delivery

A recording that does not fit the rest of a page is split between segments: the item has `complete: false`, `next_cursor` points into it, and the next page continues with `continued: true`. A segment that does not fit after other text in the page starts the next page. A segment whose text does not fit an otherwise empty page is split between code points (never inside one): each part fits the page budget, `next_cursor` records how many code points were delivered and at which revision, and the parts concatenate to the exact current text. Since a page holds at least 4,096 bytes and a code point at most 4, every page advances, and no segment is truncated, withheld or skipped. A cut can fall between a base character and a combining mark, so a reader should join the parts before displaying them.

If the segment is corrected or cleared between two parts, the next part restarts the new text at offset 0 with `text_restarted: true`. If the segment is erased between two parts, the read continues with the following segment, and nothing more of the erased one is served.

## Storage and upgrade (schema 20)

- `transcript_feed_events(seq, recording_id, completed_at_ms, event_id)`: one row per completed recording. `event_id` is random (`tfe_` + 32 hex) and assigned by the completion trigger. The table has no foreign key, so a missing recording is reported as `unavailable` instead of being hidden.
- `transcript_feed_source_versions(recording_id, version_id)`: one random version per recording with an event, created by the completion trigger. The `transcript_feed_version_*` triggers on `recordings`, `segments`, `segment_revisions`, `segment_erasures`, `transcript_erasures`, `recording_speakers`, `recording_speaker_people`, `people` and `segment_chunk_speakers` replace it with a new random value. A row cannot be deleted, cannot be inserted without an event and only changes to a new value.
- `transcript_feed_credentials`: SHA-256 digests only, separate from `api_tokens`. At most one row is active. An insert guard pins `baseline_seq` to the current head (no backfill). A rotated row instead names its predecessor in `rotated_from_credential_id` and must carry the predecessor's `baseline_seq`; the guard accepts it only when the predecessor was revoked at the same instant, and each credential can be rotated once. A row only changes by one revocation.
- `transcript_feed_meta`: one random feed id per archive.

The 19 → 20 upgrade only adds these objects in the upgrade transaction. It changes no existing row and backfills nothing: recordings transcribed before the upgrade never get an event or a version. A restored backup keeps its feed id. A reader detects an older restore as `cursor_ahead_of_feed` while the restored head is below its checkpoint, and as `cursor_event_mismatch` once newer completions have refilled its checkpoint's `seq` with another event. Source versions of a restored copy are the older random values, so a summary stored with a newer version fails the validity check.

## Tests

`tests/test_transcript_feed.py` uses synthetic WAV audio, the fake provider, a fixture diarizer and fixture text only. It covers the following behaviour: the feature is off by default and never mounted in the main API; the feed app serves only its pinned routes, without documentation routes and with `no-store` on every response; the feed refuses a missing or outdated archive without migrating it; the service reads through closed, strictly read-only connections while a writer holds the lock; feed credentials and API tokens are disjoint; rotation keeps the activation and the saved cursor and delivers events that completed before it; activation does not backfill; late completions with an earlier recording date arrive in completion order; the recording and segment metadata for device, unknown and admin-corrected time, named, self-marked and confirmed speakers, and corrected text; leak prevention for file names, hashes, storage paths, private attributes, correction reasons, superseded text and tokens; deterministic split delivery between segments; lossless pagination inside a segment with 1-, 2- and 4-byte code points; a continuation that restarts after a correction and skips an erased segment; forged continuations; the page limit; read-time hydration after corrections and erasures; no transcript text in logs; transactional events with rollback and pending retries; append-only enforcement of events and source versions; cursor errors, including forged event ids for every cursor form and the refused `tfc1_` format; source versions that change on a correction, a clear, a clock correction, a speaker slot assignment, rename and owner marker, a person link and a linked person's rename, a segment erasure and a recording-wide erasure, and that stay the same when nothing changed, when another recording completes, when a clear finds nothing in force and when an unlinked person is created; validity answers that carry no text, names, recording ids, hashes or private values; the validity scope (no answer for sources before activation, kept by rotation, moved by a new activation), credential checks and input errors; a restored older snapshot whose `seq` 2 is refilled by another recording, where the stale whole-event, segment-boundary and text-continuation cursors fail with `cursor_event_mismatch` and the earlier checkpoint delivers the refilled event; the 19 → 20 upgrade without backfill; the loopback host check; and the credential CLI, including rotation. Existing upgrade tests now expect schema 20, and `tests/conftest.py` gained `drop_schema_20_objects` for rewinding archives.

## Limits of this slice

- No production assistant, schedule, summarizer, notification or feed deployment was verified by these tests.
- The tests exercise the read-only connection on a WAL archive in a writable test directory. The packaged Linux image has not been verified yet: there, the archive directory must stay writable for the service user (its owner) or the `-wal` and `-shm` files must already exist, because SQLite needs one of the two for a read-only WAL reader.
- A credential created after a revocation starts at the head of that moment, so completions in between are not delivered (rotate instead, or use keyword search for them).
- The feed does not resend an item when its text or metadata changes after delivery. The reader learns about the change only when it asks the validity route; replaying `replay_cursor` shows the current state.
- The validity check is a poll. A summary reused between a change and the next check is stale for that time, so the reader must check right before each reuse.
- Archives created by earlier unreleased builds of schema 20 (without `event_id` and source versions) are not upgraded; recreate them. Cursors of that build (`tfc1_`) are refused.
- These tests run against a test archive only. No restore of a real backup and no real assistant consumer has been exercised, so this is not a statement of deployment readiness.
