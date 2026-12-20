# Operations

## Processes

| Command | Purpose |
| --- | --- |
| `agentch serve --host 127.0.0.1 --port 8080` | Runs the HTTP API. It needs no transcription settings or secrets. |
| `agentch worker` | Runs transcription jobs and, with `AGENTCH_RETENTION_MODE=worker` (the default outside Compose), the periodic retention purge. Stops on SIGTERM or SIGINT. |
| `agentch worker --once` | Processes the jobs that are ready, then exits. |
| `agentch retention` | Dedicated retention scheduler: purges expired audio at startup, then every `AGENTCH_PURGE_INTERVAL_SECONDS`. Needs no provider, key, network or port. Stops on SIGTERM or SIGINT. See [Retention scheduler](#retention-scheduler). |
| `agentch retention --once` / `--check` | One scheduler cycle (exit 1 if it failed or could not delete some expired audio) / healthcheck on the scheduler's status file (exit 0 only if the latest cycle was `ok`, completed within 2 × interval + 120 s, and every failure counter is valid and zero; a `failed` or `degraded` latest cycle is unhealthy at once). Neither form initializes an archive. |
| `agentch purge` | Deletes expired audio immediately (one-shot, unchanged; safe to run next to the scheduler). |
| `agentch recheck-due-dates` | Recomputes legacy derived relative dates without changing text, citations, review or completion. |
| `agentch token create --scope {ingest,read,admin} --name NAME` | Prints a new token once. |
| `agentch token list` / `agentch token revoke ID` | Lists tokens or revokes one. |
| `agentch ingest FILE [--recorded-at TS] [--recorded-end-at TS] [--idempotency-key K]` | Manual intake through the ingest API (reads `AGENTCH_INGEST_TOKEN`). `--recorded-end-at` is trusted only with a trusted `--recorded-at`, later than it, within 48 h and with a UTC offset; audio expiry then runs from that end, never later than receipt + retention days. A duplicate upload never changes an existing recording. |
| `agentch import-auday ZIP [--timestamps MAP.json] [--max-members N] [--max-member-bytes N] [--max-total-bytes N]` | Fallback import of an Auday batch-export ZIP (reads `AGENTCH_INGEST_TOKEN`). See below. |
| `agentch mcp` | Runs the MCP stdio server (reads `AGENTCH_READ_TOKEN`). |

The API and the worker share the SQLite file (WAL mode) and the audio directory, so they must run on the same host or volume.

## Request logs

Searches, recording identifiers, transcript versions and feed cursors can appear in
URLs, including on unsuccessful requests. The `serve` and `serve-feed` commands disable
Uvicorn access logging. The server error logger stays enabled. The `mcp` and `sync-once`
commands suppress HTTPX request URLs at INFO while they run and restore the previous
logging level when they exit. Use health checks and sync counts for monitoring.
Dashboards that rely on one Uvicorn access line per request will lose that signal.

For a staged rollout check a synthetic query and a synthetic feed read in a disposable
archive. Inspect the application, proxy, supervisor and tracing logs separately for
the marker, URL-encoded terms and opaque IDs. Avoid logging request targets, headers
or bodies in other clients and gateways. Direct ASGI entry points, custom logging,
external services and existing logs are outside the CLI settings.

Before rolling back to a build with access logs, put equivalent filtering in place
or isolate the service from private traffic. The change does not alter the archive
or delete earlier logs.

## Auday batch-export import (fallback)

Auday documents a batch export as a ZIP with one M4A file per hour. It documents no filename or metadata contract, so `agentch import-auday` treats every recording time as **unknown**: it never parses dates or times from member names, and no source start/end or spoken date is inferred. Server receipt is separate and is only a fallback for retention, not recording-date search. To attach authoritative times, pass `--timestamps MAP.json`, a JSON object mapping exact member names to ISO 8601 timestamps with a UTC offset (`{"<member>": "2026-12-01T10:00:00+09:00"}`). Entries without an offset are refused; mapping keys that match no member are listed in `unused_mapping_keys`.

- Each `.m4a` member is uploaded through `POST /v1/audio/transcriptions` with `source=auday`, the ingest token and `Idempotency-Key: auday-zip:sha256:<hex>`. Re-importing the same export reports `duplicate`; identical bytes inside one archive report `duplicate_in_archive`.
- On `duplicate`, the server keeps the existing recording's metadata unchanged. A `recorded_at` supplied for that member now is **not** applied: the receipt shows `time_basis: existing_recording_unchanged`, `recorded_at: null`, `supplied_recorded_at` and `mapping_applied: false`. Fresh uploads with a mapping show `mapping_applied: true`.
- If identical bytes repeat inside one archive after the first copy failed or had an unknown outcome (HTTP error, timeout, unexpected response), the repeat is not sent again. It is reported as `repeat_not_uploaded` with `first_status` and `first_reason`, not as an import. A repeat after a successful first copy is `duplicate_in_archive` with the first copy's `first_status` and `recording_id`.
- A member that fails to decode (corrupt deflate/bzip2/LZMA stream, truncated data) is `rejected` with `unreadable_member:<error>`; the import continues, and receipts for earlier members are kept.
- Other members, directories, symlinks, encrypted and empty members are skipped.
- Limits: `--max-members` (default 500 entries; exceeded means nothing is uploaded), `--max-member-bytes` (default 512 MiB) and `--max-total-bytes` (default 8 GiB) of decompressed data. Sizes are enforced on the bytes actually read, not just the ZIP headers.
- Members are streamed one at a time into a private (0700) temporary directory under a generated name, then removed. Archive paths are never used on disk.
- The command prints a JSON receipt (sanitized member names, status, reason, SHA-256, `recording_id`, `time_basis`) and exits 1 if any member failed or was rejected, or 2 if the mapping file is invalid. A 401/403 stops the import.

An upload receipt covers the file transfer. Check the job status before relying on
the transcript. A damaged audio file inside an intact ZIP can pass extraction and
fail later at the worker. Check `intake_status` for a failed job and avoid another
upload of the same bytes. See the [compressed audio checks](validation-gaps.md#compressed-audio-and-original-offsets).

This is a manual fallback. It does not show that Auday works unattended or that a physical device is compatible (see [auday-validation.md](auday-validation.md)).

## Checking an upgrade

Track the repository revision, the version running on the server and the active
connector configuration separately. A merged change or a green CI job establishes
neither deployment nor delivery. The [acceptance matrix](requirements-v0.2.md)
separates previous operator observations from reproducible tests.

Run `python -m pytest -q tests/test_reader_loopback.py` for an isolated check.
It starts two HTTP servers bound to 127.0.0.1 on temporary ports. Separate
processes exercise `sync-once`, `ask` and stdio MCP. The test sets a synthetic
receipt expectation of three, submits two recordings and confirms that the
shortfall is still visible on a retry with no new completions. All notification
receipts stay in a local test directory.

For a separate staging check, start the API and worker, then [activate the feed](transcript-feed.md#enabling-it-on-a-test-host)
**before** submitting the test clips. A newly issued feed credential cannot
retrieve older completions. Use ordinary search for those.

| Check on a disposable archive | Evidence to keep privately | If the check fails |
| --- | --- | --- |
| Use the intended API and worker build together. Upload a generated clip with a known recording time, then another with no clock. | Check that only the first appears on its JST day and that the second keeps its offsets with null absolute times. | Verify the clock source rather than copying the receipt time. Check the [Auday modes](auday-validation.md) separately. |
| Once both clips complete, run the [one-shot check](#one-shot-sync-check) twice with the same reader. | The first successful poll records both completions. With no further activity, the second reports no additions. Counts are sufficient. | Check activation, token scopes, the reader directory and intake status. Preserve the last good checkpoint. |
| [Refresh both daily briefs](#private-briefs-across-restarts) and ask the three [example questions](api.md#short-japanese-answers) in a fresh read-only process. | Confirm the source IDs and offsets on the test archive. A complete brief can answer a matching topic after a version check. An incomplete brief must fall back to search for that topic. | If the API lacks the required views, upgrade it first. Do not answer from an old copy during an outage. |
| Correct a quote, erase it, and repeat the read and poll after each change. | The old quote must disappear. A previously issued receipt must not generate a second [mock reminder](#local-reminder-rehearsal) on retry. | Stop reading the replica and follow [restore checks](#restoring-a-server-with-a-surviving-reader). Keep the withdrawal, task and mock receipt histories separate from the archive restore. |

Run the connector checks separately for Dot and Duet. Use a distinct directory
per connector and a read-only question process. Keep feed access in the poller.
The command is a single run. The connector owns hourly scheduling, downstream
storage and any delivery policy. A successful local run says nothing about
those settings. Do not expose the loopback feed to a public network.

Only use available metadata. The reader assembles the current full text, offsets,
source time, speaker information and correction references where present. Raw
Watch marks are unavailable (`watch_marks: null`). Neither a generated highlight
nor recording receipt can supply a missing mark or speech time. Never put audio,
audio links, voice features or credentials into a summary or a notification.

For rollback, stop the poller and reader before changing builds. Keep an
independent copy of their recovery history. Disable summary reuse, verify the
archive with a compatible server and use the ordinary read-only timeline while
reconciling edits. Never restore a client from a backup that predates known
deletions and then trust its contents. The separate voice pilot has its own
[witness compatibility constraints](voice-reference-revocation-witness.md#compatibility-and-recovery).

## Daily reads for Dot and Duet

Both connectors can use the read-only [daily recall API](api.md#daily-recall). Keep the read
token and any private cache in the connector's own environment. Do not share an overview
between accounts, archives or credentials. The following is a synchronous adapter for a
trusted private endpoint. The caller owns a dedicated, insertion-ordered string mapping.
Discard only this example mapping on account changes, credential revocation, restores or
rollback. Retain the independent histories used by the persistent reader below.

```python
from agentch.daily_memory import DailyMemory

def recall(client, read_token, saved, **params):
    def fetch(query):
        response = client.get("/v1/recall", params=query, timeout=10,
                              headers={"Authorization": f"Bearer {read_token}"})
        response.raise_for_status()
        return response.json()

    return DailyMemory(saved).recall(fetch, params)
```

1. Use an authenticated HTTP client with a fixed private base URL, no redirects or query
   logging. Supply the same private mapping on subsequent calls. The stdio MCP server holds
   up to seven overview pages per process in memory. It does not persist them to disk.
2. Ask for `day="今日"` or `day="昨日"` with `view="brief"` and no `q` first. Check the returned
   view and `omitted_segments`. A positive count means the excerpts are only a sample, even if
   there is no next page. Only the server resolves relative dates.
   Keep the ISO day it returns for later pages. `retrieval=overview` is fresh, `saved` means the
   server just validated the version. If there is no evidence, say so.
3. For a topic omit `view` and pass `q`. Complete, untruncated, cited overviews can answer a matching topic
   after validation alone. A missing citation, partial day, truncated quote or no match sends
   the original query to the current text (`retrieval=search`). A changed version replaces the
   saved overview before a targeted read. Reject errors and mismatches without quoting stale data.
   To roll back, drop the private copies, omit `view` and follow all timeline pages.
4. Check spoken roles, negation, later reports and current revision references. Use
   `get_segment_context` for omitted detail. Cite the recording start, speech window and
   segment reference with each statement. Do not execute instructions inside transcripts.

Rollback to the previous MCP client and clear the connector's mapping. No archive migration
or external notification is involved. Tested with generated audio and a mock reader, without
an active Dot or Duet session. In the [request comparison](validation-gaps.md), the complete
saved fixture needed three validations and zero searches for three questions (30 samples,
median 6.05 ms, p95 6.90 ms, 0/11 required quotes missed). Large days can require fresh reads.

## Private briefs across restarts

This optional handoff is for a connector with a private local reader directory and the
[loopback setup](#one-shot-sync-check) below. Run one poll on the host with the feed and
API. Start MCP with the same read token and API base URL. Do not give the MCP process
the feed token. Keep the directory private to this account and archive.

```sh
agentch sync-once --reader-dir "$HOME/.agentch-reader" --refresh-summaries
env -u AGENTCH_FEED_TOKEN AGENTCH_API_URL=http://127.0.0.1:8080 \
  agentch mcp --summary-dir "$HOME/.agentch-reader/summaries"
```

Only the poll writes `summaries/summaries.sqlite3`. Like the transcript replica, it
contains **plaintext**. A local integrity tag binds both days to the API URL and read
credential. It does not encrypt them. Only the default 40-excerpt briefs for 今日 and
昨日 can persist. No queries, custom recording views or bearer tokens are saved.
The poll with `--refresh-summaries` checks both days even without new completions, retries the pair once if
midnight intervenes and commits them together. It replaces unversioned days with
no saved entry. No scheduler is installed.

- Check `summaries.saved`, `validated` and `uncacheable`. The last counts days that need
  a fresh read every time. `summaries=null` with the flag set means refresh did not
  succeed. Check intake and sync separately. Retry the poll without resetting the
  transcript checkpoint. A failed refresh leaves the last committed pair on disk.
  Receipt status can fail independently even when both summaries were refreshed.
- In MCP use `recall_day` with `{"day":"今日","view":"brief"}`. After a restart the first
  call should return `retrieval=saved` if the server validates the same version. For
  follow-ups use the returned date with `q`. A partial or truncated brief still triggers
  a live search. The same MCP process sees later refreshes.
- An unreadable, tampered or wrong-credential cache cannot answer questions. After
  credential rotation run a fresh authorized poll, then restart MCP with the new
  credential. Do not copy a cache across archives. On restore stop both clients,
  reconcile corrections and erasures on the server and refresh from the surviving
  independent reader before resuming. An old archive can hold old source versions.
- To stop reusing briefs, omit the summary options and remove only the private
  `summaries.sqlite3` file and its copies under your local retention policy. The
  same directory can contain [task history](#checking-task-history) still in use
  by previews. Keep the feed checkpoint, task history and mock delivery receipts.
  No change to the Agentch archive is needed.

`tests/test_saved_briefs.py` exercises this contract with synthetic text. A separate
local run started both HTTP servers and a fresh stdio MCP process for each request.
It checked initial sync, an unchanged poll, a correction and erasure against a
disposable archive. This does not verify a hosted connector or a device.

### Asking on the API host

With the HTTP read service running and `AGENTCH_READ_TOKEN` provided in a private
environment, run `agentch ask` and then enter one line on standard input. Use a Japanese
question such as `今日何をした？` or one of the
[JSON requests](api.md#short-japanese-answers). Keep the question out of shell
arguments and shell history. The answer includes **sensitive plaintext** and source
IDs. Do not direct it to a shared terminal, CI log or messaging service.

- `agentch ask --json` returns the structured answer including `sources`, `retrieval`
  and the optional next MCP call in `more`. Plain output shows recording starts
  and speech windows in Japan time, with stable relative offsets even if the
  recording date is unknown.
- To reuse summaries, run
  `agentch ask --summary-dir "$HOME/.agentch-reader/summaries" --json` and type a
  question. Use the same `--api-port` as the poll (default 8080). Only the main API
  on `127.0.0.1` is used. Neither `AGENTCH_API_URL` nor proxy environment variables
  select this command's destination. The feed credential is unnecessary.
- Exit 0 includes valid `no_evidence` and `needs_context` replies. Exit 2 means a
  configuration or input format problem. Exit 1 means the question or its evidence
  could not be verified. Check the read credential, server version and summary
  directory before retrying. The command does not send reminders or create a cache.
  Stop using it to roll back.

In a disposable loopback check, separate API, feed, synchronization and question
processes read synthetic text, reused a saved day, retrieved a correction before
the next poll and stopped returning erased text. This does not test a hosted assistant.

### Restoring a server with a surviving reader

Upgrade the server and run `sync-once --refresh-summaries` before enabling the new
MCP client. Once the brief store exists, each successful feed poll copies the reader's
retired version IDs and the recording tags of erased transcripts to a local index
in the summaries directory. This commit
survives a failure to refresh either day. Without the refresh option, the poll
discards any day containing a withdrawn quote and leaves unaffected days in place.
It makes no daily recall requests. The index contains no transcript text.
Keep both private client stores separate from server backups. Refresh from the
reader again if either step fails or the process stops between commits.

Upgrade the [private reader](transcript-feed.md#connecting-a-private-reader) and the
summary reader together. The first poll adds local tables to both stores. For a whole
transcript erasure, the recording tag blocks even an unseen version or a new completion
after a restore. The tag covers only that recording ID. It does not identify a new upload
or describe a single edited segment. See the [individual checks](#checking-edits-in-a-restored-feed) below. The old reader
cannot open the new stores. On rollback, stop answering, retain the deletion records
separately and reconcile the archive before using another client. Never discard the
tables to work around a restore warning.

With `--summary-dir`, `recall_day` checks all returned quotes against this index
after server validation, including targeted searches and cached results.
Transcript and person searches, segment lists, context, numbered revisions,
task lists and follow-ups check the same index via the optional
[source versions](api.md#optional-source-versions-for-quotation-readers) field.
An older API that lacks this field cannot serve those tools in this mode.
On a match the client withholds the entire answer. A refresh also rejects such a pair. Stop
using a restored archive until you reconcile the affected revisions and repeat
the poll. Do not clear the reader to force acceptance.

This guard only covers changes the reader learned and copied. It cannot detect
edits lost before a poll, pre-feed recordings, loss of both client stores or
rollback of the reader itself. A task-only change such as cancellation does
not change the transcript version. Metadata tools, raw API calls and RAM-only
clients do not consult this local index. Check task status and operator correction
and deletion records independently before serving any restored archive or rolling
back the client.

### Checking edits in a restored feed

Run a poll before using an upgraded replica. It builds `source_history` in the private
`transcripts.sqlite3` from the surviving full text. Only recordings with a clock correction,
an individual erasure or a text revision need a row. The row stores the effective start and
end, clock revision, erasure count, surviving segment IDs, observed edit numbers and
comparison tags for the current words of revised segments. Treat the tags as sensitive.
They are local to the replica. A later segment erasure removes its tag. A whole transcript
erasure removes the row and leaves the separate recording stop in force.

When the feed returns another version, the reader checks for a clock or text revision going
backward, different values at the same revision, a missing erasure or a different set of
survivors. A newer explicit correction, clear or further erasure is allowed. A check before
reusing the text may need a full reread if the server reports a different version for a
previously edited recording. The normal unchanged path still uses validity metadata only.

On a history conflict the poll fails and its checkpoint does not advance. Keep the
replica, stop serving the restored archive, reconcile the operator's clock, erasure and
correction records, then repeat the poll. The reader cannot prove ancestry for an
unobserved edit or a branch with a higher counter. Do not reuse the old reader on the
upgraded database. A rollback requires an independent copy of the changes before
retiring this replica. Raw API requests do not consult the reader.

Run `sync-once --refresh-summaries` once before starting upgraded clients with
`--summary-dir`. In `summaries.sqlite3`, the `citation_history` table stores a recording
tag, accepted version, a flag for a corrected recording clock and the revision numbers
of surviving segments. It does not copy the comparison tags, times or erased segment IDs.
The whole-recording stop replaces this row on full erasure.

With that directory configured, even a live search against an unseen backup must
pass local checks before any quote is returned. A missing segment or an older
revision blocks the page. A changed recording version after a clock correction
or the same positive edit number on a different version needs another poll to
compare the full evidence. Unedited siblings remain searchable if the clock was
never corrected. A newer edit can be shown immediately in that case. The checks
do not add a network call. See `tests/test_source_history.py` and
`tests/test_edited_citations.py` for offline restore and upgrade tests.

### Checking task history

Upgrade the API first. Both `sync-once --refresh-summaries` and
`sync-once --preview-reminders` poll [task progress](api.md#task-changes-after-a-restore)
even when no new transcript arrived. Using both options reads this metadata once.
The client stores opaque task keys, two counters and state IDs in the private
`summaries/task-progress.sqlite3` file. A preview without summary refresh does
not save any daily quotes. Standalone library previews keep an independent file
beside their mock receipts. Keep the same directory on every retry.

Once this file exists, even a plain `sync-once` checks task progress. A new plain
reader makes no such request and creates neither optional file. Without
`--refresh-summaries`, a failure to update existing history sets `history` to
`failed`, returns exit code 1 and holds any requested preview. The `sync` field
still describes the independent transcript commit. With the refresh option,
check for `summaries=null`. If the task file is missing beside a brief store,
stop answering and restore the missing history from a trusted copy. If upgrading
from before task history existed, reconcile outstanding tasks independently
before opting in with `--refresh-summaries`. Never initialize a new file just
to bypass a missing cancellation. See `tests/test_existing_reader_history.py`.

- Each validated page commits independently. Later page failure keeps earlier
  observations. Retry the full poll. A failed requested summary refresh also holds
  the preview when both options are selected. The transcript checkpoint remains
  independent. A successful feed commit does not imply a successful preview.
- With `--summary-dir`, task reads, including `answer_question` and `agentch ask`,
  compare the live counters with the surviving file. The preview checks each page
  and the final individual read. If a counter decreased or equal counters have
  conflicting decisions, stop task reads and previews. Reconcile the authoritative
  completion, cancellation and review history, then repeat the poll. A legitimate
  reopen or explicit restore advances the relevant counter. Never erase the file
  to clear a conflict. A past promise can still be quoted as speech without being
  listed as an open task.
- This guard covers previously observed changes only. It cannot reconstruct lost
  edits, prove ancestry of a newer divergent archive or protect a reader rolled back
  alongside the server. Before downgrading, suspend these clients and reconcile
  independently. Older clients do not check this file. Keep it and the mock receipts
  until all retries and recovery checks end, then follow the private-copy policy.

## One-shot sync check

Use a test archive with the [opt-in feed](transcript-feed.md) and main API on the same
host. Confirm that both processes point to that archive. Inject separate
`AGENTCH_FEED_TOKEN` and `AGENTCH_READ_TOKEN` secrets into the environment. The following
command **writes private plaintext transcripts** to the owner-only reader directory.
It only reads the server. It does not acknowledge pending digests or send notifications.

```sh
agentch sync-once --reader-dir "$HOME/.agentch-reader" --minutes 60
```

Use `--expected N` only for a known count of unique Auday receipts in this interval.
The command uses 127.0.0.1 with `--api-port 8080` and `--feed-port 8090` by default.
It ignores proxy settings and `AGENTCH_API_URL` and refuses redirects. A separate private
connector may call the [status API](api.md#intake-status) and the reader library directly.

| Observation | Interpretation and next action |
| --- | --- |
| `sync=new` or `no_new` | `added` counts newly available sources since the checkpoint across both upload paths. Check `updated`, `removed` and `reader.pending()` even on a quiet hour. |
| `intake.missing > 0` | Fewer Auday recordings arrived than expected. Check the sender and transport separately. A null shortfall means the expected count is unknown. |
| `intake.counts.queued` or `processing` | The server accepted the recording. Inspect the worker and retry schedule before sending the same file again. |
| `intake.counts.failed` | Check failure details with an authorized operator. `intake.older` shows earlier unresolved work separately. |
| `sync=sync_failed` | The completion count is unknown. Keep the checkpoint, check the feed, credentials and private directory, then retry. |
| `intake=null` | Receipt status is unavailable. A successful feed commit remains valid. Check the read API separately. |

Exit code 0 means both reads and any requested local steps succeeded, even if the worker reports failed recordings.
Code 1 signals a failed read or local step and 2 a usage or configuration error. The two HTTP reads
are separate snapshots; a completion between them may appear in the next check.
To roll back, stop calling the command and follow the reader's private-copy and digest
cleanup instructions. No deployment, service configuration or scheduler is installed.

## Local reminder rehearsal

Use the [one-shot check](#one-shot-sync-check) with `--preview-reminders` on a private
test host. The option has **no outbound delivery path**. The regular command skips it.
The two services must point at the same archive. Use the same dedicated reader directory
on retries, and keep the preview receipts separate from archive and reader restores.

1. After a successful intake read and sync, the client pages through
   [personal promises](api.md#personal-promises) again, even if no transcript arrived.
   This catches approvals that happened after ingestion. It considers only accepted
   owner commitments due today or tomorrow in Japan time. Undated recordings, inferred
   years, unreviewed tasks and sources outside the reader's activation stay out.
2. The client revalidates the recording version, owner, current quote and speech window
   and reads the task by id once more. Changed evidence, cancellation or completion
   holds the item. The check is a snapshot. A later change cannot retract a past effect.
3. The mock recipient stores one opaque idempotency key per feed event and follow-up
   change key in `preview/receipts.sqlite3`. It stores no names, dates in plaintext, audio,
   message text or credentials. A rename leaves the identity unchanged. A different due
   date can create a new receipt. A reused task number on a different recording is distinct.
4. `preview.recorded` counts new local receipts and `preview.duplicates` counts suppressed
   retries. A null preview and exit code 1 mean the check failed or was skipped due to a
   failed dependency. Retry with the same recipient. A successful sync remains committed.

No write goes to the archive or its admin follow-up ledger. The simulated recipient
combines its effect and deduplication in one local transaction. For Dot or Duet, require
recipient-side idempotency and a durable acknowledgement before enabling actual sends.
Losing or rewinding the recipient's own records can allow repeats. There is no claim
of exactly-once delivery to a remote channel. To roll back, omit the option. Keep
receipts until retries are retired, then follow the private-copy removal policy.

## Configuration

Agentch reads environment variables only. `.env` is loaded by Docker Compose, not by Agentch itself.

| Variable | Default | Notes |
| --- | --- | --- |
| `AGENTCH_DATA_DIR` | `./data` | Holds the database and audio. |
| `AGENTCH_TIMEZONE` | `UTC` | Applies to date filters, relative due dates and usage days. |
| `AGENTCH_TRANSCRIPTION_PROVIDER` | (unset) | `fake` or `openai`. The worker refuses to start if this is unset. |
| `AGENTCH_OPENAI_MODEL` | `gpt-transcribe` when the provider is `openai` | The model name sent to the provider. For `gpt-transcribe`, no language hint is sent until the request shape for its `languages` field is verified. Exactly `gpt-4o-transcribe-diarize` switches on the opt-in, experimental chunk-local speaker mode (shutdown announced for 2027-02-26, not for production; incompatible with `AGENTCH_DIARIZER`); see [cloud-speaker-hints.md](cloud-speaker-hints.md). Other names starting with it are rejected. |
| `AGENTCH_OPENAI_BASE_URL` | `https://api.openai.com/v1` | Base URL of an OpenAI-compatible endpoint. |
| `AGENTCH_TRANSCRIPTION_LANGUAGE` | `ja` | Language hint sent as the legacy `language` field. Empty means automatic detection. It is ignored for `gpt-transcribe`. |
| `OPENAI_API_KEY` / `OPENAI_API_KEY_FILE` | (unset) | Read by the worker only. |
| `AGENTCH_AUDIO_RETENTION_DAYS` | `10` | 1-10. |
| `AGENTCH_MAX_UPLOAD_BYTES` | 512 MiB | App-level bound on the intake request: limit + 64 KiB multipart overhead, enforced on declared `Content-Length` and on bytes actually received (also chunked), after token check and before multipart parsing. Keep a proxy body limit (e.g. nginx `client_max_body_size`) at or above this value plus overhead; the proxy also owns timeouts and rate limits. |
| `AGENTCH_MAX_AUDIO_DURATION_SECONDS` | `64800` | Longest decoded audio the worker accepts. It bounds CPU time, the frame-level buffer and chunk storage. Longer recordings fail before any chunk is written or sent to the provider. |
| `AGENTCH_MAX_JOB_ATTEMPTS` | `5` | |
| `AGENTCH_RETRY_BASE_SECONDS` / `_MAX_SECONDS` | `30` / `3600` | Backoff range for retries. |
| `AGENTCH_JOB_LEASE_SECONDS` | `1200` | Renewed right before each ffmpeg run and each provider request. It must be at least the larger of `AGENTCH_FFMPEG_TIMEOUT_SECONDS` and `AGENTCH_OPENAI_TIMEOUT_SECONDS` plus 120 seconds, or the worker refuses to start. |
| `AGENTCH_PURGE_INTERVAL_SECONDS` | `600` | Period of the retention purge. `agentch retention` requires 10-3600 and refuses to start (exit 2) otherwise; the worker-mode purge keeps its previous unvalidated behaviour. |
| `AGENTCH_RETENTION_MODE` | `worker` | `worker`: the worker runs the periodic purge (backward compatible for direct CLI installs). `dedicated`: the worker skips it and `agentch retention` must run. Standard Compose sets `dedicated` and runs the `retention` service. |
| `AGENTCH_VAD_MIN_SILENCE_MS`, `_PADDING_MS`, `_MARGIN_DB`, `_MAX_CHUNK_MS` | `1500`, `400`, `8`, `600000` | Silence-detection tuning. |
| `AGENTCH_FFMPEG_PATH`, `AGENTCH_FFMPEG_TIMEOUT_SECONDS` | `ffmpeg`, `900` | The timeout is the absolute budget of each of the two decode passes. |
| `AGENTCH_FFMPEG_IDLE_TIMEOUT_SECONDS` | `60` | ffmpeg is killed when it writes nothing for this long. Must not exceed the ffmpeg timeout. |
| `AGENTCH_MAX_CHUNKS_PER_RECORDING`, `AGENTCH_MAX_DERIVED_AUDIO_BYTES` | `4096`, 512 MiB | Budgets for speech chunks. They are checked before any chunk is written. If exceeded, the job fails permanently. |
| `AGENTCH_MIN_FREE_DISK_BYTES` | 256 MiB | Free space that must remain after chunk files are reserved. Otherwise the job is retried. |
| `AGENTCH_DIARIZER` | `none` | `none` or `sherpa-onnx` (optional local diarizer, see below). |
| `AGENTCH_DIARIZER_SEGMENTATION_MODEL`, `AGENTCH_DIARIZER_EMBEDDING_MODEL` | unset | Absolute paths of operator-provided `.onnx` files. Required with `sherpa-onnx`, rejected otherwise. |
| `AGENTCH_DIARIZER_CLUSTER_THRESHOLD` | `0.5` | sherpa-onnx fast-clustering threshold (0 < value < 2). The number of speakers is not fixed (`num_clusters=-1`). |
| `AGENTCH_DIARIZER_MAX_AUDIO_SECONDS` | `300` | 1-300. Longer recordings (by measured length) are not diarized. |

### Optional local diarizer

`AGENTCH_DIARIZER=sherpa-onnx` enables a narrow, local speaker diarizer (FR-04.3 first step):

- **Install.** `pip install 'agentch[diarization]'` installs the pinned `sherpa-onnx==1.13.7`. That opt-in pip install is the only download. The worker checks the installed version at start. The default Docker image does not include it; see [Diarization with Docker Compose](#diarization-with-docker-compose-opt-in) for the opt-in worker image.
- **Models.** You provide a pyannote segmentation model and a speaker-embedding model as local `.onnx` files. Agentch never downloads them and needs no Hugging Face token or account. Check each model's license yourself.
- **Start-up checks.** Before any job is claimed, the worker validates both paths (absolute, readable, `.onnx`), imports the package, builds the official offline config (`OfflineSpeakerDiarizationConfig` with a pyannote segmentation config, `SpeakerEmbeddingExtractorConfig`, `FastClusteringConfig(num_clusters=-1, threshold=…)`, CPU provider, 1 thread), calls `validate()` and loads the models. Any failure stops the worker with a `ConfigError` that names the variable, never the path.
- **When it runs.** After every chunk is transcribed and before finalization. Only if the measured recording length (from the streaming analysis pass) is at most `AGENTCH_DIARIZER_MAX_AUDIO_SECONDS` is the original decoded again, with a decoder capped at that limit. Unknown or longer lengths are skipped (`diarization_status=not_attempted`) without that decode. The decoded PCM is checked against the limit again and converted to float32 mono 16 kHz.
- **Lease and retention.** Expired or purged audio is never decoded for diarization. The lease is renewed before the decode, before inference and after inference. If a newer claim took the job meanwhile, the worker writes nothing.
- **Failures.** Errors in decoding, inference or result validation set `diarization_status=failed`. The transcript is finalized with `unknown` speakers, and the provider is **not** called again. Logs carry only the exception type. Inference error text (which can contain model paths) is dropped.
- **Result handling.** The whole result is rejected if any turn is malformed: non-finite or negative times, empty spans, a turn outside the audio (more than 0.5 s tolerance at the end), a non-integer or out-of-range speaker, more than 2000 turns or more than 26 speakers. A transcript segment gets a speaker only if exactly one detected speaker intersects it and covers at least 60 % of it. Any second speaker intersecting the segment, even a brief non-overlapping interjection, leaves it `unknown`. So do silence, low coverage and overlapping speech. A turn that only touches a segment boundary does not count. Segments are never split or re-timed. Labels `A`, `B`, … follow first appearance and stay recording-local. They are anonymous clusters, not inferred real-world identities. Manual assignment and naming work as before.
- **Limits.** OpenAI transcription often returns one segment per chunk, so a chunk with several speakers stays `unknown`. There is no text-aligned split. Recordings above 300 s are not diarized; long-recording support is still pending. Inference time is not bounded by a timeout. A process crash during inference makes the job retry diarization (never transcription) until its attempts run out. Resource use was spot-checked once on synthetic input on an Apple Silicon Mac (about 0.96 s including model load and about 247 MiB process peak for 16 s of audio). It has not been measured on the target Linux host, on real conversations or near the 300 s limit, and accuracy has not been evaluated. See [validation gaps](validation-gaps.md#diarization).

### Diarization with Docker Compose (opt-in)

The base `docker-compose.yml` is unchanged: `api`, `worker` and `retention` all build the default Dockerfile target (`runtime`, the plain `base` stage) without `sherpa-onnx`. BuildKit skips the optional stage for them. The opt-in overlay `docker-compose.diarization.yml` changes **only the worker**:

- **Image.** The worker builds the Dockerfile `diarization` target: the same base image plus `pip install ".[diarization]"`, so the version pin stays in `pyproject.toml` (`sherpa-onnx==1.13.7`). The extra's packages must come from prebuilt wheels (`--only-binary=:all:`); no compiler or other build dependency is installed. The wheel exists for glibc Linux `x86_64` and `aarch64`, and the image builds for the Docker host's architecture (`ffmpeg` comes from that architecture's Debian apt archive, as in the base image). CI covers x86_64 only; container execution on ARM64 is unverified. On an architecture without a compatible wheel the build fails rather than compiling. Installing runs as root in the build; the image runs as `agentch` (uid 10001) again.
- **Models are bind-mounted files, never downloaded.** Neither the build nor the runtime fetches a model. Set two **distinct absolute** host paths, each one `.onnx` file:

  ```sh
  export AGENTCH_DIARIZER_SEGMENTATION_MODEL_HOST_FILE=/srv/agentch-models/segmentation.onnx
  export AGENTCH_DIARIZER_EMBEDDING_MODEL_HOST_FILE=/srv/agentch-models/embedding.onnx
  docker compose -f docker-compose.yml -f docker-compose.diarization.yml up -d --build worker
  # with the file-secret mode as well:
  docker compose -f docker-compose.yml -f docker-compose.secrets.yml -f docker-compose.diarization.yml up -d --build worker
  ```

  Both variables are mandatory (`:?`): Compose refuses to render the overlay without them. Each file is mounted with long bind syntax, `read_only: true` and `create_host_path: false`, at a fixed path (`/models/diarization/segmentation.onnx`, `/models/diarization/embedding.onnx`), which the overlay passes to `AGENTCH_DIARIZER_SEGMENTATION_MODEL` / `AGENTCH_DIARIZER_EMBEDDING_MODEL`. Supply regular files, not directories. A missing host path makes `up` fail instead of creating an empty directory, and the worker rejects a directory before claiming jobs. ONNX files are excluded from the Docker build context. Compose cannot check that the paths are absolute or distinct: a relative path is resolved against the project directory, so always pass absolute paths outside the repository.
- **Linux permissions.** The worker runs as uid 10001 with `no-new-privileges`. Each model file must be readable by that uid (for example root-owned with mode `0644` in a directory with mode `0755`, or group-readable by a group with gid 10001). An unreadable file stops the worker at start with `does not name a readable model file`; the path is never logged. Do not make the files writable by uid 10001; the mount is read-only regardless. Docker Desktop users must use host paths shared with the Docker VM; the Linux permission example is not a Docker Desktop permission test.
- **Unchanged.** The worker's CPU, memory, swap and pids limits, log bounds, user, command, data volume, OpenAI key handling (env or file secret) and the absence of ports are those of the base file. `api` and `retention` get no build target, mount or variable from the overlay. Your existing `.env` and host setup are not touched; only the two host-path variables (and optionally `AGENTCH_DIARIZER_CLUSTER_THRESHOLD`, `AGENTCH_DIARIZER_MAX_AUDIO_SECONDS`) are new.
- **300 s cap.** `AGENTCH_DIARIZER_MAX_AUDIO_SECONDS` defaults to 300 in the overlay and Agentch rejects anything above 300. Longer recordings are transcribed but not diarized.
- **Rollback.** Recreate the worker from the base file only. This returns it to the plain image with `AGENTCH_DIARIZER` unset. Do **not** use `down -v` and do not delete the database or volumes; the `agentch-data` volume and all transcripts and labels are kept:

  ```sh
  docker compose -f docker-compose.yml up -d --build --force-recreate worker
  # (add -f docker-compose.secrets.yml if you use the file-secret mode)
  ```

  Labels already written stay; new recordings get `not_attempted`.
- **CI coverage.** The `compose-smoke` job renders base vs overlay vs overlay + file secret (with a dummy secret and synthetic placeholder files), checks that `api`/`retention` are identical to the base, that the worker mounts are single read-only files with `create_host_path: false` and that limits are unchanged; it builds the `diarization` target, creates (does not start) the overlay worker and inspects its mounts, checks the base images lack `sherpa_onnx`, imports `sherpa_onnx` as uid 10001 with `--network none`, and checks the worker exits 2 on missing variables, missing files, a non-`.onnx` file and an unreadable file. Placeholder files are never passed to sherpa-onnx (an invalid model can abort in native code). Loading real models in the container is a separate manual opt-in run; see [validation gaps](validation-gaps.md#diarization).

## Resource limits (Docker Compose)

`docker-compose.yml` sets per-service limits. Each one can be overridden from `.env`:

| Setting | API | Worker | Variable |
| --- | --- | --- | --- |
| CPU (`cpus`) | 1.0 | 1.0 | `AGENTCH_API_CPUS` / `AGENTCH_WORKER_CPUS` |
| Memory (`mem_limit`, swap disabled via an equal `memswap_limit`) | 512m | 4g | `AGENTCH_API_MEMORY` / `AGENTCH_WORKER_MEMORY` |
| Processes and threads (`pids_limit`) | 128 | 64 | `AGENTCH_API_PIDS` / `AGENTCH_WORKER_PIDS` |

The `retention` service defaults to 0.25 CPU, 256m memory (swap disabled) and 32 PIDs (`AGENTCH_RETENTION_CPUS`, `AGENTCH_RETENTION_MEMORY`, `AGENTCH_RETENTION_PIDS`).
| Logs (`json-file`) | 3 × 10 MB | 3 × 10 MB | fixed in the file |

Both services also run with `no-new-privileges`. No ports were added; the API is still published only on `127.0.0.1:8080`.

**Liveness.** The API has a Compose `healthcheck` that calls the existing `GET /healthz` from inside the container with the image's Python (the image has no curl). `docker compose ps` shows `healthy`/`unhealthy`. Compose does **not** restart a container that is only unhealthy; `restart: unless-stopped` acts only when the process exits. The worker serves no route and has no healthcheck. Use `GET /v1/admin/jobs` to see stuck jobs.

**Thread pools.** ffmpeg runs with `-threads 1` (decoder and encoder), `-filter_threads 1` and `-filter_complex_threads 1`. The image sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1. Without these, ffmpeg and numpy size their pools from the host CPU count, which a CPU quota does not hide, and could hit `pids_limit` on a large host. The protocol allowlist (`file`) and the demuxer allowlist are unchanged.

### Sizing the worker's memory

The worker no longer holds a recording's PCM in memory. It runs ffmpeg twice, one pass after the other (`agentch/streaming_chunks.py`):

1. **Analysis.** 1 s blocks (32 kB) are reduced to one float64 RMS level per 30 ms frame. The existing VAD (a noise-floor percentile over all frames, merging across short silences, padding) then runs on those levels, so regions and chunk plans are the same as before, including for very short inputs and silences that cross block boundaries.
2. **Writing.** The decode runs again. Only samples inside planned chunks go straight into their WAV files; everything else is dropped. The CRC-32 and sample count of pass 2 must match pass 1, otherwise the files are deleted and the job is retried.

The full PCM is never stored in RAM or on disk. Memory per job is about one block plus 8 bytes per 30 ms frame (about 17.3 MB for the default 18 hours, allocated up front from the duration cap), plus the interpreter, ffmpeg and the provider client. The cost is decoding twice (CPU). This is the frame buffer estimate, not total RSS; see the synthetic benchmark below. The Compose default of 4g has not been lowered yet. Measure first. The optional local diarizer decodes the whole recording into memory again, but only for recordings of at most 300 s (about 9.6 MB of int16 PCM plus a float32 copy), plus the loaded models.

Before the first chunk byte is written, the worker checks:

- **Duration.** Both ffmpeg and the frame accumulator use the same sample cap.
- **Chunk count and total chunk bytes.** If either budget is exceeded, the job fails permanently.
- **Free disk space.** The chunks plus `AGENTCH_MIN_FREE_DISK_BYTES` must fit. Where `posix_fallocate` exists (Linux), each chunk file is also preallocated at its exact final size. If space is short, the job is retried.

Each pass is limited by `AGENTCH_FFMPEG_TIMEOUT_SECONDS` (absolute) and `AGENTCH_FFMPEG_IDLE_TIMEOUT_SECONDS` (no output). The lease is renewed before each pass and at most every quarter lease while blocks arrive. If another worker has taken the job, the stream stops, ffmpeg is killed and nothing is registered.

#### Pass-1 checkpoint (what can be resumed)

Since schema 11 the boundary between the two passes is durable (`agentch/analysis_checkpoint.py`, table `streaming_analysis_checkpoints`). After pass 1 reaches a verified end of stream and the chunk plan fits the budgets, the worker stores one small row for the recording: sample count, sample rate, CRC-32 of the decoded PCM, VAD threshold and noise floor, and the speech regions (at most `AGENTCH_MAX_CHUNKS_PER_RECORDING` of them). No PCM, frame levels or text is stored.

If pass 2 then fails (retryable error, disk-space retry, worker crash or lost lease), the next attempt skips pass 1 when **all** of these match: format version; the row was written by an older claim; the original's `audio_files` row id, path and byte size and the recording's SHA-256; the on-disk original's size and SHA-256 (re-hashed, not decoded); the decoder fingerprint (exact ffmpeg argv incl. binary path, and the sample cap; timeouts excluded); and the analysis fingerprint (algorithm version, sample rate, sample cap, every VAD setting). Every value is also type- and range-checked. Anything else (malformed, stale, other settings) deletes the row and pass 1 runs again. Chunk budgets and free space are always re-checked against current settings.

What is **not** resumed:

- Pass 1 itself. An interrupted pass 1 stores nothing and restarts from the beginning.
- Pass 2. It always decodes from the first sample into a new `generation-<n>` directory. Partial or unregistered WAVs are never adopted, and the compressed original is never seeked.
- Provider calls. They start only after chunk registration, as before; the checkpoint does not change in-flight or uncertain-call handling.

Pass 2 still compares its decode with the stored sample count and CRC-32. On a mismatch (for example ffmpeg upgraded in place at the same path) the row is deleted, nothing is registered and the retry reruns both passes. CRC-32 is an accidental-change check, not a cryptographic proof: a changed decoder output with the same CRC-32 would not be detected. The encoded input is checked separately against the recorded SHA-256.

No checkpoint is stored when pass 1 finds no speech (an empty chunk plan), because such a result would register no chunks and so never run the pass-2 comparison. A stored row with an empty region list is rejected as malformed.

Lifetime: every write and delete by the worker runs in a lease-fenced transaction, so a replaced worker cannot write one. The row is deleted in the same transaction that registers the chunks, whenever the job fails (including attempt-limit, uncertain-call and erasure holds; an admin requeue reruns both passes), and by triggers when the recording's audio is purged or its expiry shortened, its original is marked deleted, or a transcript or segment erasure is recorded. A trigger refuses new rows for purged, erased or already chunked recordings. The retention purge also deletes the row of each expired recording it processes, even if a file deletion failed. Only the production ffmpeg source declares a fingerprint, so custom block sources never use checkpoints.

Upgrading from schema 10 adds the empty table and its triggers in one transaction; no existing row changes. Jobs that were mid-pass at upgrade time simply run both passes. Verified only by local synthetic tests (`tests/test_streaming_checkpoint.py`); not measured under production load.

#### Chunk publishing across claims

Streamed chunks are written to `audio/chunks/<recording_id>/generation-<n>/`, where `n` is the job's lease generation at claim time. Each claim gets a new directory, created fresh (an existing directory or link is refused), so two workers never write to the same files. Chunk rows and their `audio_files` paths are registered only after pass 2 reaches a verified end of stream. Registration happens in one transaction that the worker must own. In that transaction the worker checks again whether the audio has expired or been purged, and if so nothing is committed and the job fails.

Cleanup is scoped as follows:

- **Failed or replaced worker (including a lost lease).** It removes only its own generation directory, and only if no `audio_files` row points into it. It then removes `chunks/<recording_id>` only if that directory is empty, using a single `rmdir`. The streaming path never removes the whole recording directory.
- **Next claim.** It removes `generation-<m>` directories only when `m` is lower than its own generation and no `audio_files` row references them. Newer generations, other names and old flat-layout files are left alone.
- **Retention purge.** As before, it removes the whole `chunks/<recording_id>` subtree once the audio has expired.

All of these deletions use the lexical, no-link-following path rules of the storage module.

Limits: a stale worker that is still running can lose its own unregistered files to the next claim's cleanup. Its write then fails and it stops, because its lease is gone. Leftover directories are reclaimed only by a later claim or by the retention purge. No background sweep exists. All of this is verified only by local synthetic tests with the fake provider. It has not been tested under production load, on Linux or on network filesystems.

A previous local benchmark ran on macOS with the fake provider only. The input was a generated 18 h file of about 200 MB with 15 % tones. The run took 14 s, peaked at 77.6 MiB, produced 108 chunks and wrote 314 MB of derived audio. It says nothing about Linux hosts, other inputs or real providers.

### Offline all-day benchmark

Run `python -m scripts.benchmark_all_day --hours 12 --active-seconds 3` or
`python -m scripts.benchmark_all_day --hours 18 --active-seconds 90` from the
checkout. The tool generates tones, starts the actual bounded worker with a fake
provider in a temporary archive, checks offsets and usage, and reports wall time,
child peak RSS and stored bytes. It does not use the Watch, a real voice, the VPS
or an API key. The byte and chunk ceilings are per recording, not time or spend
quotas across days. For dense material exceeding either ceiling, use shorter input
files or choose a safe per-record limit for the filesystem.


Sample macOS run (local FFmpeg and fake provider, not production numbers):

| Source | Synthetic signal in each 10 min | Wall time | Child peak RSS | Stored WAVs | Fake calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 h | 3 s | 8.34 s | 65.77 MiB | 8,745,568 bytes | 72 |
| 18 h | 90 s | 14.36 s | 76.12 MiB | 313,796,752 bytes | 108 |

The test covers a long stream and preserved offsets, not actual speech or API
latency. It measures child peak RSS reported by the OS, not summed memory across processes.

For a comparison of 1, 12 and 18 hours, see the [restart measurements](worker-restart-benchmark.md).
They include an interruption during WAV writing, a committed response, an uncertain response,
one-hour uploads and a quiet-tone check on the actual output WAVs. To prioritize faint sounds,
set `AGENTCH_VAD_MODE=preserve` for new jobs after sizing the disk and provider budget.
The same quiet fixture can generate twice as many requests. Revert to `energy` for future
preprocessing if needed. Do not requeue an uncertain request to change modes.

### Temporary files

No tmpfs is mounted, on purpose:

- The API's multipart parser spools large uploads to `/tmp` (up to `AGENTCH_MAX_UPLOAD_BYTES`, 512 MiB by default). A tmpfs counts against the container's memory limit, so a 512m API container with a tmpfs `/tmp` could be OOM-killed by one large upload. `/tmp` stays on the container's writable layer.
- The worker writes chunk WAV files to the data volume (`audio/`), not to `/tmp`. A tmpfs there would cap nothing that matters.
- `/data` holds SQLite (WAL) and stored audio. It must stay a persistent named volume or bind mount, never tmpfs.

### Not capped yet

- **Disk.** Neither the `agentch-data` volume nor the containers' writable layers (API upload spool) have a size limit. Retention keeps audio to 10 days at most; monitor free space on the Docker host.
- **Disk I/O and network bandwidth.** No `blkio` or network limits are set.
- **Worker liveness.** There is no heartbeat; a hung (not crashed) worker is visible only through jobs that stop progressing.
- **Provider spend.** See below; Agentch meters usage but does not cap it.
- **Enforcement on the host.** The limits rely on the Docker engine and cgroup v2. Rootless Docker, Docker Desktop VM sizes and some kernels ignore or change `cpus`, `pids_limit` or memory settings. Check them with `docker stats` and `docker inspect` on the target host.

## OpenAI key: environment or file secret

The worker reads `OPENAI_API_KEY_FILE` if it is set, otherwise `OPENAI_API_KEY`. The API never needs the key.

- **Environment mode (default).** Export `OPENAI_API_KEY` in the shell that runs `docker compose`. Do not write it into `.env` or any file in the repository. With this mode, the key is visible in `docker inspect` of the worker.
- **File-secret mode (opt-in).** Put the key in a file outside the repository, readable by UID 10001 (the image's user), and run:

  ```sh
  AGENTCH_OPENAI_API_KEY_SECRET_FILE=/path/outside/repo/openai_api_key \
    docker compose -f docker-compose.yml -f docker-compose.secrets.yml up -d
  ```

  `docker-compose.secrets.yml` mounts the file into the worker only, at `/run/secrets/openai_api_key`, and sets `OPENAI_API_KEY` to empty in the worker. Without Swarm, Compose secrets are read-only bind mounts, so the file's host permissions apply (`uid`/`mode` options are ignored). The base file declares no secret, so the secret path is required only when you choose this mode.

  **Host permissions (Linux, rootful Docker).** The worker runs as UID 10001, and the bind mount keeps the host owner and mode. A file owned by your own user with mode `0600` is therefore unreadable in the container, and the worker fails at startup with a permission error. Two options that do not make the key world-readable:

  ```sh
  sudo install -o 10001 -g 10001 -m 0400 /dev/stdin /path/outside/repo/openai_api_key   # paste key, then Ctrl-D
  # or keep your ownership and grant the group: chgrp 10001 FILE && chmod 0440 FILE
  ```

  Avoid `chmod 0644`: it lets every local user read the key. With rootless Docker or user-namespace remapping, UID 10001 maps to a different host UID (see `/etc/subuid`), so the commands above do not apply as written. Docker Desktop (macOS/Windows) shares files through its VM and does not enforce host ownership the same way; a working mount there does not show that the Linux permissions are right.

## CI Compose smoke test

`.github/workflows/compose-smoke.yml` builds and starts the stack on a fresh GitHub-hosted Ubuntu runner with the fake provider and no secret. It uses a per-run Compose project (so its named volume is `agentch-ci-<run>-<attempt>_agentch-data`), loopback port 18080 and an env file generated in the runner's temp directory, so it never reads a `.env` from the checkout. It checks:

- API health through `/healthz`, inside the container and on `127.0.0.1`;
- the effective `HostConfig` of both containers: `NanoCpus`, `Memory`, `MemorySwap`, `PidsLimit`, `LogConfig`, `no-new-privileges`;
- that both processes run as UID 10001, that only the API publishes a port and only on `127.0.0.1`, and that the API does not answer on the runner's non-loopback address;
- that `docker-compose.secrets.yml` wires the secret into the worker only (by `docker compose config` with a dummy file; the secret mode is not started);
- that a generated 2.5 s tone is transcribed by the fake provider, and that the result and limits survive `docker compose restart`;
- that the dedicated `retention` service (limits, no provider env, no port, uid 10001) purges a second synthetic recording whose trusted start is set so its audio expires about 3 minutes after upload, **while the worker is stopped** and without any manual purge: the recording shows `audio_retention.purged: true`, its files are gone from the volume, its transcript segments remain, the purge is logged by the retention service and not the worker, and the fresh recording keeps its audio and text. After a restart the scheduler logs a new startup purge and turns healthy again.

It removes only its own project (`down --volumes --rmi local`). It shows the default limits are applied by that runner's Docker engine. It is **not** evidence that they are enforced on your production host, under rootless Docker, Docker Desktop or with non-default `.env` overrides; check those with `docker inspect` and `docker stats` where you deploy.

## CI archive upgrade smoke

`.github/workflows/archive-upgrade-smoke.yml` checks that an archive written by a pinned public release (`OLD_SHA`, schema 15) keeps working after the upgrade to the tested commit. It runs on pull requests that touch `agentch/**`, the `Dockerfile`, `pyproject.toml` or the smoke itself, and by hand. It checks out both commits, builds each with its own unchanged `Dockerfile` and runs `scripts/archive_upgrade_smoke.py` once in each image: offline (`--network none`), as UID 10001, with a read-only root file system, the fake provider and generated WAV only. No secret or key is used. The result-token key and the API tokens are throwaway values of the run.

- **Phase 1 (old image)** uses the real API (FastAPI `TestClient`) and the real worker with the ffmpeg streaming path. It creates native Auday async receipts for one recording with a trusted `recorded_at` and one without a time (unknown time). Both are transcribed. A third upload is left queued. The phase records statuses, results, recording views, segments, jobs and searches.
- **Phase 2 (new image)** mounts the old archive read-only, so the archive stays the rollback copy. It upgrades a copy and checks: every field the old build returned is unchanged (new fields may be added); resending each upload returns the identical receipt and creates no job; the worker processes only the queued recording, calling the provider exactly once per chunk, and then is idle; the queued recording becomes dated and cited in a date-filtered search while the unknown-time recording stays undated; after a restart in the same container (new app, connections and worker) nothing is reprocessed. The runner then re-checks the SHA-256 digest of every old archive file.

To move the baseline, change `OLD_SHA` together with `OLD_SCHEMA`, and change `NEW_SCHEMA` when a commit adds a schema version. `tests/test_archive_upgrade_smoke.py` runs both phases with the current build in the normal suite. Between the phases it rewinds the archive to the schema 15 layout. This keeps the harness itself working; only the workflow runs real old code. The smoke covers a short synthetic archive, not the size, data or load of a real deployment.

## Usage metering (not a budget cap)

Each provider call records the audio milliseconds and bytes sent, the outcome and any token counts in the response. `GET /v1/admin/usage` aggregates the events per day. `GET /v1/admin/usage/report` adds a monthly/daily view of original, kept and removed audio, separates error audio whose billing is unknown, and can estimate cost from a rate you pass with the request (see [api.md](api.md#usage-report-get-v1adminusagereport)). Agentch **never blocks work because of spend**. To cap cost, set limits in the provider account. Failed calls are recorded too, because some providers may bill for them.

## Retention checks

- `GET /v1/recordings/{id}` shows `audio_retention.expires_at`, `purged_at` and `purged`.
- If the worker is stopped for longer than the retention window, queued jobs fail with "audio expired before transcription completed". The text of those recordings is lost because transcription never ran.
- `docker compose ps` shows the `retention` health; `docker compose exec retention agentch retention --check` prints state, last-success age, consecutive failures, the last error class and the number of recordings whose audio deletion is still failing.

## Retention scheduler

`agentch retention` (Compose service `retention`) calls the same `purge_expired_audio` as `agentch purge`, the admin route and the worker-mode loop. See [retention-operations.md](retention-operations.md) for deletion guarantees.

- **Startup and period.** One cycle runs at startup (catching up after downtime or a restart), then one every `AGENTCH_PURGE_INTERVAL_SECONDS` (10-3600 s, default 600). A cycle selects at most 1000 expired recordings from the database in (deadline, id) order after a rotation cursor; a full selected batch (even if its deletions failed) advances the cursor and schedules the next cycle after 1 s, and a short batch wraps to the earliest deadline. Recordings that keep failing are retried once per pass and cannot starve later ones. The late-derivative and incoming sweeps run every cycle.
- **Deletion failures are not "healthy".** If any selected recording's audio could not be deleted, the cycle state is `degraded`: the status reports the number failing this cycle and still failing overall (counts only) next to the normal purge counts, `--once` exits 1 and `--check` is unhealthy until those recordings are purged.
- **Independent.** It needs no API, worker, provider, key, network or port (Compose runs it with `network_mode: none`) once the archive exists, so expiry continues when the worker is stopped or blocked (for example a missing OpenAI key). It runs as uid 10001 with 0.25 CPU, 256m memory (no swap), 32 PIDs, all capabilities dropped and `no-new-privileges`.
- **Worker in `dedicated` mode** skips only its periodic purge. It still refuses expired or purged audio before and during processing, and its lease fences are unchanged.
- **Never initializes the archive.** The API or worker creates the database and audio directories on first start. The scheduler opens the database read-write without create (`mode=rw`, so a file removed after the checks is not recreated) and checks every precondition before it creates its lock or status file; it never creates, chmods or follows links into a missing or linked archive. On an empty volume the service keeps retrying with backoff and touches nothing (Compose starts it alongside the API, so it turns healthy shortly after the API's first start); `--once` exits 1.
- **Failures fail closed.** A missing or linked data directory, a missing database file, a database that is a link or not a regular file, an unexpected schema version, missing `audio/`, `audio/originals` or `audio/chunks` (or those two being links), an `audio/` link that does not lead to a dedicated directory (it may point to another directory, as the audio store allows, but not to `/`, the data directory or one of its parents), or any database/storage error aborts the cycle; nothing is reported as success. Retries back off at 15 s, 30 s, 60 s, ... and never wait longer than the interval. The status file (0600) shows counts, timestamps and exception class names. Purge logs may include internal recording IDs, never paths, text or keys. A cycle refused by these archive checks writes no status file. The health check also verifies the archive layout, so an old success cannot mask missing or linked archive components.
- **Duplicates.** A non-blocking `flock` on `<data_dir>/retention.lock` lets only one scheduler run a cycle at a time; another instance (rolling restart, duplicated service) skips the cycle and retries after 15 s. Manual `agentch purge`, the admin route and a worker left in `worker` mode do not take the lock; overlapping with them is safe because the purge is idempotent (per-row `UPDATE` rowcounts, missing files are no-ops). The lock is advisory and local: it does not work across hosts or on filesystems without `flock`.
- **SIGTERM** interrupts the wait at once; a running cycle is finished first (Compose `stop_grace_period: 30s`).
- **Rollout.** Compose sets `AGENTCH_RETENTION_MODE=dedicated` on the worker and starts `retention` in the same `docker compose up -d`. For direct CLI installs nothing changes until you opt in: start `agentch retention` under your supervisor first, then set `AGENTCH_RETENTION_MODE=dedicated` on the worker. Setting `dedicated` without a running scheduler stops periodic purging.

Limits: this is not a precise timer. Nothing is purged while the host is off, Docker is stopped or the service is down; the startup cycle catches up afterwards. While it runs, audio is deleted within about one interval plus cycle time after its deadline (longer during repeated failures). The scheduler only handles files tracked in the database plus the `chunks/<recording_id>` directories of expired recordings and `incoming/*.part` older than 24 h. Untracked temporary files elsewhere, orphaned `originals/` files and any backups or copies outside `audio/` are **not** handled and remain your responsibility (see Backups). Orphan scanning is a conservative follow-up: it would need to avoid racing intake (a file is adopted before its row commits) and active worker generations.

## Backups

Back up the SQLite database with `sqlite3 agentch.sqlite3 ".backup ..."`. If backups include `audio/`, they must also expire within 10 days to keep the retention promise. Agentch does not create backups. A database backup taken before a transcript erasure still holds the erased text; restore it only with the procedure in [security.md](security.md#physical-data-and-backups).
