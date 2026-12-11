# Operations

## Processes

| Command | Purpose |
| --- | --- |
| `agentch serve --host 127.0.0.1 --port 8080` | Runs the HTTP API. It needs no transcription settings or secrets. |
| `agentch worker` | Runs transcription jobs and the periodic retention purge. Stops on SIGTERM or SIGINT. |
| `agentch worker --once` | Processes the jobs that are ready, then exits. |
| `agentch purge` | Deletes expired audio immediately. |
| `agentch recheck-due-dates` | Recomputes legacy derived relative dates without changing text, citations, review or completion. |
| `agentch token create --scope {ingest,read,admin} --name NAME` | Prints a new token once. |
| `agentch token list` / `agentch token revoke ID` | Lists tokens or revokes one. |
| `agentch ingest FILE [--recorded-at TS] [--idempotency-key K]` | Manual intake through the ingest API (reads `AGENTCH_INGEST_TOKEN`). |
| `agentch import-auday ZIP [--timestamps MAP.json] [--max-members N] [--max-member-bytes N] [--max-total-bytes N]` | Fallback import of an Auday batch-export ZIP (reads `AGENTCH_INGEST_TOKEN`). See below. |
| `agentch mcp` | Runs the MCP stdio server (reads `AGENTCH_READ_TOKEN`). |

The API and the worker share the SQLite file (WAL mode) and the audio directory, so they must run on the same host or volume.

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

This is a manual fallback. It does not show that Auday works unattended or that a physical device is compatible (see [auday-validation.md](auday-validation.md)).

## Configuration

Agentch reads environment variables only. `.env` is loaded by Docker Compose, not by Agentch itself.

| Variable | Default | Notes |
| --- | --- | --- |
| `AGENTCH_DATA_DIR` | `./data` | Holds the database and audio. |
| `AGENTCH_TIMEZONE` | `UTC` | Applies to date filters, relative due dates and usage days. |
| `AGENTCH_TRANSCRIPTION_PROVIDER` | (unset) | `fake` or `openai`. The worker refuses to start if this is unset. |
| `AGENTCH_OPENAI_MODEL` | `gpt-transcribe` when the provider is `openai` | The model name sent to the provider. For `gpt-transcribe`, no language hint is sent until the request shape for its `languages` field is verified. |
| `AGENTCH_OPENAI_BASE_URL` | `https://api.openai.com/v1` | Base URL of an OpenAI-compatible endpoint. |
| `AGENTCH_TRANSCRIPTION_LANGUAGE` | `ja` | Language hint sent as the legacy `language` field. Empty means automatic detection. It is ignored for `gpt-transcribe`. |
| `OPENAI_API_KEY` / `OPENAI_API_KEY_FILE` | (unset) | Read by the worker only. |
| `AGENTCH_AUDIO_RETENTION_DAYS` | `10` | 1-10. |
| `AGENTCH_MAX_UPLOAD_BYTES` | 512 MiB | A larger declared `Content-Length` is rejected before parsing. |
| `AGENTCH_MAX_AUDIO_DURATION_SECONDS` | `7200` | Longest decoded audio the worker accepts. It bounds decoder memory, and longer recordings fail before any provider call. |
| `AGENTCH_MAX_JOB_ATTEMPTS` | `5` | |
| `AGENTCH_RETRY_BASE_SECONDS` / `_MAX_SECONDS` | `30` / `3600` | Backoff range for retries. |
| `AGENTCH_JOB_LEASE_SECONDS` | `1200` | Renewed right before each ffmpeg run and each provider request. It must be at least the larger of `AGENTCH_FFMPEG_TIMEOUT_SECONDS` and `AGENTCH_OPENAI_TIMEOUT_SECONDS` plus 120 seconds, or the worker refuses to start. |
| `AGENTCH_PURGE_INTERVAL_SECONDS` | `600` | |
| `AGENTCH_VAD_MIN_SILENCE_MS`, `_PADDING_MS`, `_MARGIN_DB`, `_MAX_CHUNK_MS` | `1500`, `400`, `8`, `600000` | Silence-detection tuning. |
| `AGENTCH_FFMPEG_PATH`, `AGENTCH_FFMPEG_TIMEOUT_SECONDS` | `ffmpeg`, `900` | |
| `AGENTCH_DIARIZER` | `none` | Only `none` is implemented. |

## Usage metering (not a budget cap)

Each provider call records the audio milliseconds and bytes sent, the outcome and any token counts in the response. `GET /v1/admin/usage` aggregates the events per day. Agentch **never blocks work because of spend**. To cap cost, set limits in the provider account. Failed calls are recorded too, because some providers may bill for them.

## Retention checks

- `GET /v1/recordings/{id}` shows `audio_retention.expires_at`, `purged_at` and `purged`.
- If the worker is stopped for longer than the retention window, queued jobs fail with "audio expired before transcription completed". The text of those recordings is lost because transcription never ran.

## Backups

Back up the SQLite database with `sqlite3 agentch.sqlite3 ".backup ..."`. If backups include `audio/`, they must also expire within 10 days to keep the retention promise.
