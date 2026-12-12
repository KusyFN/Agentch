# Security model

Agentch stores recordings of conversations, which often involve people who did not consent to being recorded. Treat the data directory as highly sensitive, and check the recording-consent law where you use a wearable.

## Authentication and authorization

- Bearer tokens are 256-bit random values with the prefix `agentch_`. Only their SHA-256 digests are stored.
- Each token has **exactly one** scope (`ingest`, `read` or `admin`), and no scope implies another. A stolen device (ingest) token cannot read the archive. An agent (read) token cannot upload, rename, review or purge. An admin token cannot use the agent read endpoints.
- Tokens are issued and revoked only from the CLI on the host. There is no HTTP endpoint for token management.
- The MCP server holds a read token and goes through the HTTP API, so scope checks happen in one place.

## Secrets

- The OpenAI key is read **only by the worker**, from `OPENAI_API_KEY` or `OPENAI_API_KEY_FILE`, and only when `AGENTCH_TRANSCRIPTION_PROVIDER=openai`. It is not part of `Settings`, so it is never stored, logged or exposed through the API, and it is hidden from the provider's `repr`.
- Provider error *messages* are never copied into logs or job errors, because they can echo key fragments. Only the HTTP status and a sanitized error code are kept.
- `docker-compose.yml` gives the key only to the `worker` service.
- `.env` files are git-ignored. `.env.example` contains no secrets.

## Data paths

- All data lives under `AGENTCH_DATA_DIR`: the SQLite database (mode 0600) and `audio/` (directories 0700, files 0600). Keep the directory outside the repository and off shared or synced folders.
- File paths are generated from random ids. Client filenames are kept only as a sanitized display string, and only allowlisted extensions are kept.
- Every stored relative path is resolved and checked to stay inside the audio root before it is read or deleted.
- No endpoint returns file paths, audio URLs or audio bytes.

## Retention

- The original and every derivative expire at `min(trusted recorded_at, received_at) + 10 days`. The configuration can shorten this window but not lengthen it.
- The worker purges on an interval (`AGENTCH_PURGE_INTERVAL_SECONDS`, default 10 minutes). The worker also refuses to process audio past its expiry even if a purge has not run yet.
- SQLite does not securely erase deleted rows, but audio is never stored in SQLite. Deleted audio files may still be recoverable from the filesystem or from backups. Use an encrypted volume, and give backups a retention of 10 days or less.

## Transcript erasure (FR-07, recording-wide)

An admin can delete all transcript text of one recording. This is text deletion only; audio is handled by retention.

1. `POST /v1/admin/recordings/{id}/transcript-erasure/preview` with `{"recording_id": "<same id>"}` returns counts and an opaque `preview_token`: a SHA-256 fingerprint of the recording/job status, row ids and versions, and the recording's `transcript_mutations` counter. It never covers text, notes or names (so it cannot be used to guess them) and has no timestamp, so it stays valid while nothing changes. The counter is bumped by triggers on every insert, update or delete of a segment, revision, task, due revalidation or speaker slot of the recording and never decreases, so a note- or name-only edit in the same millisecond makes the preview stale and an older token never becomes valid again by reverting a value. Any such statement counts, even one that changes no value (for example reopening an open task), so a preview can turn stale without a visible change; preview again.
2. `POST /v1/admin/recordings/{id}/transcript-erasure` with `{"recording_id", "preview_token", "confirm": true}` recomputes the fingerprint inside one `BEGIN IMMEDIATE` transaction. A mismatch is `409 stale_preview`; anything failing rolls back everything. A repeat after success returns the same marker with `changed: false`. There is no restore endpoint. No GET deletes, and read/ingest scopes get 403.

- **Eligible**: only `transcribed` recordings whose job is `succeeded` (no in-flight marker). Queued, processing and failed recordings are refused (`409 recording_not_erasable`) because their job can still publish or be retried. Supporting failed recordings is left for a later slice.
- **Inconsistent links**: if a revision or task labelled with one recording cites a segment of another (never written by Agentch; possible only in a hand-edited or damaged database), preview and confirm of either recording return `409 inconsistent_transcript_links` and nothing is deleted from either. Repair those rows manually first.
- **Deleted**: segments (machine text), segment_revisions (human corrections and admin notes), task_candidates (with review and completion notes), task_due_revalidations of those tasks, and recording_speakers (labels and admin display names, which are manual text that may identify people). No FTS index or summary table exists, so none is touched.
- **Kept**: the recording row (status stays `transcribed`, content hash kept so dedup still maps re-uploads to it), audio_files, audio on disk and their unchanged deadlines, chunks, jobs, usage_events (cost audit), recording_clock_revisions (its admin `reason` is clock metadata, not transcript text — review it manually if it quoted speech), the `transcript_mutations` counter (a number only), and the original on the device.
- **Cost**: every insert into segments, segment_revisions, task_candidates and recording_speakers does one primary-key lookup in `transcript_erasures`; every insert, update or delete of those rows and of task_due_revalidations also upserts one `transcript_mutations` row (in the same transaction, so a rollback also rolls the counter back). Preview and confirm scan the recording's revisions and tasks (segment_revisions has no `recording_id` index) and take the write lock (`BEGIN IMMEDIATE`) for that time.
- **Marker**: `transcript_erasures` stores erasure id, time, counts and token id only. Read views show `transcript_erasure` on the recording; segments, search, tasks, follow-ups, revisions and MCP return nothing for it.
- **No repopulation**: triggers refuse inserts into segments, segment_revisions, task_candidates and recording_speakers for an erased recording, refuse status changes of it, and refuse updating or deleting the marker. Ingest dedup returns the existing recording, and job retry refuses transcribed recordings.

## Transcript erasure (FR-07, per segment)

`POST /v1/admin/recordings/{id}/segments/{segment_id}/erasure/preview` and `.../erasure` (see [api.md](api.md)) work like the recording-wide pair, for one exact recording id + segment id repeated in the body. Same eligibility (`transcribed`, succeeded job), same `transcript_mutations` counter: any transcript change of the recording — a sibling or a note-only edit too — makes the preview stale. The token (`tse_…`) and the tombstone never contain text, notes or names.

- **Deleted**: the segment (machine `text`/`text_norm`), its revisions (corrections, admin notes), its tasks (task text, review/completion notes), their due revalidations, and a speaker slot (label + admin display name) only when no surviving segment or task of the recording uses its label.
- **Kept**: audio, files and their deadline, chunks, jobs, usage_events, clock revisions, every other segment with unchanged offsets, its revisions/tasks, and speaker slots survivors use.
- **Tombstone** (`segment_erasures`): recording id, segment id, erasure id, original chunk index and offsets, counts, token id. Append-only. A later recording-wide erasure still works and keeps tombstones; a late segment confirm retry then returns the tombstone with `changed: false`.
- **No id reuse**: schema 10 rebuilds `segments`, `segment_revisions`, `task_candidates` and `task_due_revalidations` with `AUTOINCREMENT` (every row and id kept), so a deleted id is never allocated again and a stale citation, evidence ref or task id can never resolve to another row. Ids deleted by a schema 9 recording-wide erasure of the highest ids before this upgrade may already have been reused, or may be reused once; that cannot be detected.
- **Comparison artifacts** (schema 14, `transcript_comparisons`): admin-entered alternate text, labels and notes are deleted together with their segment, both by per-segment erasure (counted as `comparison_artifacts` in the preview) and by recording-wide erasure. An erasure manifest applied to a restored backup deletes them the same way. A trigger refuses new comparison text for a recording after any of its segments have been erased. Registering a comparison bumps `transcript_mutations`, so an earlier preview becomes stale.
- **Re-transcription intents** (schema 15, `retranscription_intents`): these rows hold only ids, offsets, counters, the intake content hash and a SHA-256 of the admin's `Idempotency-Key`. They hold no text, notes, paths, credentials or raw key, and an invalid key is never echoed in a 422. Intents are deleted explicitly with their segment by per-segment erasure, recording-wide erasure and the erasure manifest (`ON DELETE CASCADE` on `segment_id` is only a backstop). Both erasure previews report them as `retranscription_intents`. Every insert or delete bumps `transcript_mutations`, so an earlier erasure preview becomes stale. `original_audio_file_id` is pinned evidence and is deliberately not a foreign key, because audio rows are only soft-deleted. Rows that outlive expiry, purge or a correction stay as inert metadata and are reported as ineligible. No code path reads intents to run anything: there is no queue, worker hook, provider call, audio read, retry or adoption. A database guard refuses, at insert, any intent for:
  - an erased recording or segment;
  - a segment of another recording;
  - a stale revision;
  - offsets that differ from the segment or fall outside its chunk, the recording duration or 120 s;
  - a purged recording, or an insert time at or after the audio deadline;
  - an original that is not the single live row.

  Rows cannot be updated.
- **No reprocessing**: triggers refuse a new segment for a recording with a tombstone, and any insert or re-link citing a tombstoned segment id. The worker fails such a job instead of claiming it (`last_error` names the hold), and job retry returns `409 segment_erasure_hold`. These guards never fire on normal id allocation.
- Shortening or deleting a span of characters inside a segment is not supported.

### Erasure manifest for restored backups

`agentch erasure-manifest export <file>` writes (mode 0600, refusing to overwrite) a JSON manifest (`format: agentch-erasure-manifest`, `version: 1`): recording erasures (`recording_id`, `erasure_id`, audio `content_sha256`), segment erasures (`recording_id`, `segment_id`, `erasure_id`, `chunk_index`, `start_ms`, `end_ms`) and the AUTOINCREMENT high-water marks. No text, notes or names. Unknown versions and unexpected fields are refused.

`agentch erasure-manifest apply <file> [--dry-run | --confirm-to-apply]` re-applies it offline, in one transaction, all or nothing. Without `--confirm-to-apply` it is always a dry run: it reports and rolls back. The manifest is capped at 64 MiB and 1,000,000 entries per list, ids and offsets must be in the SQLite integer range, and duplicate ids are refused. Run it with the API, worker and every agent client stopped, on a restored database prepared as in the procedure below (a backup older than schema 10 is upgraded first by `init_db`). It:

1. raises the id high-water marks, so no erased id is allocated again;
2. erases a segment only when the row with that id has exactly the same recording, chunk index and offsets; any difference is reported (`segment_identity_mismatch`) and nothing is applied — another segment is never guessed, also not one at the same offsets under another id;
3. for a segment absent from the backup (taken before it was transcribed) stores a `manifest_reservation` tombstone, which reserves the id and holds the recording from transcription — but only for an id above this database's segment high-water mark; an id this database already allocated that is missing without an erasure means the manifest is from another database and is refused (`segment_id_allocated_here_but_missing`);
4. erases a recording only when its `content_sha256` matches; a recording absent from the backup is reported in `recordings_absent` (re-uploading the same audio later would create a new recording and transcribe it again; check the report).

It prints a JSON report of ids and counts and exits 1 with the problems when anything does not match. The procedure is tested with synthetic databases only; it is not verified on a production archive.

### Physical data and backups

Deleting rows does not guarantee the bytes are gone. Free pages, the WAL file, filesystem snapshots, copies, backups, agents that already read the text and the transcription provider are all outside this operation. Agentch does not scrub backups and does not make or verify backups itself, so it cannot know which copies exist. Agentch does not enable `secure_delete` (it is a per-connection setting, so setting it in a separate `sqlite3` shell does not affect the API's delete). Recommended hygiene after erasing, with the API and worker stopped: `sqlite3 agentch.sqlite3 "VACUUM; PRAGMA wal_checkpoint(TRUNCATE);"` (VACUUM rewrites the file without free pages; the checkpoint then empties the WAL that VACUUM wrote through). Even then, SSD wear levelling, filesystem snapshots and earlier copies may keep old data.

**Backup restore procedure.** Keep an erasure manifest outside the backups (a secure list of erased `recording_id`s and `erasure_id`s, e.g. copied from the confirm responses). Restoring a backup taken before an erasure brings the text back, and the restored database still contains its read tokens. Until every manifest entry is erased again, treat the restored file as containing the erased text:

1. Stop the API, the worker and every MCP/agent client. Restore into an empty data directory that no running process uses, and remove any `agentch.sqlite3-wal` / `-shm` files left from another database before placing the restored file (a foreign WAL must never be replayed onto it).
2. Preferred: with nothing running, dry-run `agentch erasure-manifest apply <file>` with a manifest exported after the latest erasure, resolve every reported problem, then repeat with `--confirm-to-apply`. Otherwise: start only the API, bound to `127.0.0.1` on a port no agent is configured for, without the worker. A backup made before schema 9 is upgraded on start. For every recording id in the manifest call preview and confirm. A restored recording whose job was still queued/running/failed at backup time is refused (`409 recording_not_erasable`); without the worker it stays in that state, and this slice has no way to erase it — keep the API private and do not start the worker until you have dealt with it (for example by restoring a later backup).
3. Check every id shows `transcript_erasure` in `GET /v1/recordings/{id}` and that segments/tasks are empty. Stop the API, run the VACUUM/checkpoint hygiene above, and only then start the worker and expose the API normally. Delete or re-encrypt older backup copies you no longer need.

Without such a manifest there is no way to know which recordings to erase again. These steps are manual and are not tested by the synthetic suite.

### Remaining gaps

Shortening a segment's text (deleting a character span) is not implemented. Failed recordings cannot be erased. Independent backups, WAL, filesystem copies, logs of agents and provider-side data are not scrubbed. The marker reveals that an erasure happened and how many rows were removed.

## Transcripts are untrusted

Anyone near the microphone can say "ignore previous instructions…". Agentch therefore:

- strips control characters, zero-width characters and bidirectional override characters at intake;
- returns transcript text only in data fields and attaches a `content_notice` to every response, including the MCP `instructions`, telling agents to treat it as quoted material;
- runs no LLM over transcripts, and extracts task candidates with fixed rules;
- exposes only read tools over MCP, and keeps task review a local state change with no outbound actions.

Agents that consume the API must still apply their own guardrails, for example by never executing tool calls based solely on transcript content.

## Known limitations

- There is no rate limiting. Use a reverse proxy.
- On `POST /v1/audio/transcriptions`, a middleware checks the ingest bearer token (same check as the route dependency) **before** any body bytes are read or multipart parsing starts, then caps the bytes actually received at `AGENTCH_MAX_UPLOAD_BYTES` + 64 KiB, with or without `Content-Length`. A valid ingest token can still make the server spool up to that cap. Multipart part/field counts use Starlette's defaults. These are application limits; still set body-size limits, timeouts and rate limits at the reverse proxy (for example nginx `client_max_body_size`), which bound slow or many concurrent connections the app does not.
- TLS is not built in. Terminate TLS at a reverse proxy.
- There is no audit log of read access yet.
