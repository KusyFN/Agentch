# HTTP API

Every endpoint except `GET /healthz` requires `Authorization: Bearer <token>`. Each token has exactly one scope, and scopes do not overlap:

| Scope | Allowed |
| --- | --- |
| `ingest` | `POST /v1/audio/transcriptions` only. It cannot read anything back. |
| `read` | `GET /v1/search`, `/v1/recordings…`, `/v1/tasks` and `/v1/follow-ups`. It cannot write. |
| `admin` | `/v1/admin/*`. It cannot read transcripts through the agent endpoints. |

Errors use `{"detail": {"code": "...", "message": "..."}}`. 401 Unauthorized means the token is missing, unknown or revoked. 403 Forbidden (`insufficient_scope`) means the token is valid but has the wrong scope. 422 Unprocessable Entity means the input is invalid.

Interactive docs (`/docs`) are disabled. The machine-readable schema is at `/openapi.json`.

## Intake: `POST /v1/audio/transcriptions` (ingest)

This endpoint is the **Auday candidate adapter**, and manual intake uses it too. The request is `multipart/form-data` in the shape OpenAI-compatible transcription clients send.

| Field | Required | Meaning |
| --- | --- | --- |
| `file` | yes | The audio bytes. The format is detected by ffmpeg in the worker. Only the extension is kept from the filename. |
| `model` | no | Recorded as provenance (`client_model`) only. The server's configured model is always used. |
| `response_format` | no | `json` (default) or `text`. |
| `recorded_at` | no | ISO 8601 with a UTC offset (Agentch extension). Used for time and retention only if trustworthy. |
| `source` | no | `auday` (default) or `manual` (Agentch extension). |
| other fields | no | Ignored (for example `language`, `prompt`, `temperature`). |

Headers: `Idempotency-Key` is optional and may contain 1-200 characters of `[A-Za-z0-9._:-]`.

Response `202 Accepted` (for both `response_format` values):

```json
{"object": "agentch.transcription_job",
 "agentch": {"recording_id": "rec_…", "job_id": "job_…", "status": "queued", "duplicate": false,
             "status_url": "/v1/recordings/rec_…", "note": "Accepted for asynchronous transcription. …"}}
```

Transcription is asynchronous. The response is intentionally **not** a transcription result: it has no `text` field, so a client cannot mistake an accepted upload for a finished, empty transcript. A duplicate upload also returns 202, and its `status` shows the recording's current state. To get the result, poll `status_url` (`GET /v1/recordings/{recording_id}`) with a `read` token until `status` is `transcribed` or `failed`, then read `/segments`. The `Location`, `X-Agentch-Recording-Id` and `X-Agentch-Job-Id` response headers carry the same values. Compatibility with Auday or any other client that expects a synchronous `200` with `text` is **not** verified (see [validation-gaps.md](validation-gaps.md)).

| Status | Code | When |
| --- | --- | --- |
| 409 Conflict | `idempotency_key_reused` | The key was already used for different bytes. |
| 413 Content Too Large | `upload_too_large` | The upload exceeds `AGENTCH_MAX_UPLOAD_BYTES`. A declared `Content-Length` above the limit (plus 64 KiB for multipart overhead) is rejected before the body is read and before authentication. Chunked uploads are checked while they are streamed to disk. |
| 422 Unprocessable Entity | `recording_already_expired` | The trusted `recorded_at` is older than the retention window. |
| 422 Unprocessable Entity | `empty_upload`, `invalid_source`, `invalid_idempotency_key`, `unsupported_response_format` | The input is invalid. |

## Agent API (read)

Every response that contains transcript or task text includes `content_notice`. That text is **untrusted quoted data**.

### `GET /v1/search`

| Param | Meaning |
| --- | --- |
| `q` | Whitespace-separated terms (full-width spaces work). All terms must appear. Matching is substring after NFKC normalization and casefolding, so it works for 1-character Japanese terms and for half-width/full-width variants. `%` and `_` are literal. |
| `from_date`, `to_date` | Inclusive `YYYY-MM-DD` in `AGENTCH_TIMEZONE`, applied to the time each segment was spoken. |
| `speaker_label` | `A`-`Z`, or `unknown` for segments without a label. |
| `speaker_name` | Exact admin-assigned name (after NFKC normalization). |
| `limit` (≤100), `offset` | Paging. `next_offset` is null on the last page. |

Each result contains:

```json
{"citation": {"recording_id": "rec_…", "segment_id": 12, "start_ms": 1600, "end_ms": 3400,
              "ref": "agentch:rec_…/segments/12@1600-3400ms"},
 "spoken_at": "2026-11-30T01:00:01.600Z", "time_basis": "device_recorded_at",
 "speaker": {"label": "A", "display_name": null, "status": "labeled"},
 "snippet": "明日までに見積書を送ります。", "snippet_truncated": false}
```

`time_basis` is `device_recorded_at` when the client timestamp was trusted and `server_received_at` otherwise. Offsets are milliseconds on the original recording timeline, before silence was removed.

### Other read endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/recordings?from_date&to_date&limit&offset` | Lists recording metadata, including retention state and provenance. |
| `GET /v1/recordings/{recording_id}` | Returns metadata plus `speakers` (labels and admin names). |
| `GET /v1/recordings/{recording_id}/segments?limit&offset` | Returns the full transcript in time order. |
| `GET /v1/tasks?review_state&commitment&recording_id&completion&limit&offset` | Lists task candidates. `completion` is `open` or `completed`; when it is omitted, both are listed. |

A task candidate contains:

```json
{"task_id": 3, "text": "明日までに見積書を送ります。", "kind": "commitment", "commitment": "explicit",
 "owner": {"label": "A", "display_name": null, "status": "labeled"},
 "due": {"text": "明日", "date": "2026-12-01", "basis": "relative_to_recording_time"},
 "source": {"recording_id": "rec_…", "segment_id": 12, "start_ms": 1600, "end_ms": 3400, "ref": "…",
            "spoken_at": "…", "time_basis": "device_recorded_at"},
 "review": {"state": "pending", "note": null, "reviewed_at": null},
 "completion": {"status": "open", "completed_at": null, "note": null}}
```

- `kind`: `commitment`, `request` or `deadline`.
- `commitment`: `explicit` only for an unhedged, non-question commitment whose subject is not a third party. Every other candidate is `uncertain`.
- `owner`: the speaker label of a first-person commitment. It is null for requests, third-party subjects, questions, group commitments ("we'll") and unknown speakers.
- `due.basis`: `explicit_date` (ISO date), `month_day_year_inferred` or `relative_to_recording_time`. Dates that depend on the recording time are resolved only when that time is trusted; otherwise `date` is null and only `text` is kept.
- `completion.status`: `open` or `completed`. Only an admin can set it, and only for accepted tasks (see the admin API). A completed task keeps its review state, due date and `source` citation.

### Follow-up queue

`GET /v1/follow-ups?due_within_days&overdue_days&cursor&limit` (MCP tool `list_follow_ups`) returns the urgent subset of task candidates. It is read-only: it does not record what a client has already seen, does not send notifications and does not need a scheduler.

- A task is included only when all of these hold: `commitment` is `explicit`, `review.state` is `pending` or `accepted` (never `dismissed`), `completion.status` is `open`, and `due.date` is set with `due.basis` of `explicit_date` or `relative_to_recording_time`. `month_day_year_inferred` is excluded because its year is a guess.
- "Today" is the current time from the server clock, converted to `AGENTCH_TIMEZONE`. The window is `today - overdue_days` to `today + due_within_days`, both inclusive. Both default to 7 and are capped at 30, so an old overdue task leaves the queue instead of repeating forever.
- Items are ordered by `due.date`, then `task_id`. `next_cursor` is an opaque value for the next page and is null on the last page. `limit` defaults to 20 (max 100).
- The cursor carries the local date of the first page. Later pages reuse that date for `today`, `window`, `urgency` and `days_until_due`, so a walk that crosses midnight in `AGENTCH_TIMEZONE` neither skips nor repeats items because the window moved. Pass the same `due_within_days` and `overdue_days` on every page. A cursor is accepted on the day it was issued and on the next local day. An older cursor returns 410 Gone (`cursor_expired`: the cursor is too old; request the first page again). A malformed cursor, including the two-part format used before this change, returns 422 (`invalid_cursor`).
- Each item is a task candidate (with `owner` and the exact `source` segment citation) plus `urgency` (`overdue`, `due_today` or `upcoming`), `days_until_due` and `change_key`.

A polling adapter should dedupe on `change_key` (`task-<task_id>:<due_date>:<review_state>`). It stays the same across polls and changes only when the due date or review state changes. The adapter must store the keys it has delivered itself, because Agentch keeps no delivery state. Agentch does not choose a notification channel; the user must select one (for example chat, mail or a desktop notification) and configure it in the adapter.

## Admin API (admin)

| Endpoint | Purpose |
| --- | --- |
| `PUT /v1/admin/recordings/{id}/speakers/{label}` `{"display_name": "…"}` | Names a speaker. The label never changes. Returns 404 if the label does not exist. |
| `DELETE /v1/admin/recordings/{id}/speakers/{label}/name` | Resets the name to null. |
| `PUT /v1/admin/recordings/{id}/segments/{segment_id}/speaker` `{"label": "A"}` or `{"label": null}` | Manually assigns a speaker slot (A–Z, scoped to this recording) to one segment, or clears it to unknown. Works whether or not a diarizer ran. Timing and text are unchanged. A new slot is added to the recording unnamed; name it with the rename endpoint. Task candidates from this segment follow the new label only when their owner is derived from the speaker (first-person commitments). Returns 404 if the segment does not belong to the recording. Never guesses identity. |
| `PATCH /v1/admin/tasks/{task_id}` `{"review_state": "accepted", "note": "…"}` | Records local review state only, with no external side effects. Returns 409 Conflict (`task_completed`: the task is completed) when a completed task would leave `accepted`; reopen it first. |
| `PUT /v1/admin/tasks/{task_id}/completion` `{"note": "…"}` (note optional) | Marks an accepted task as completed, which removes it from the follow-up queue. Returns 409 Conflict (`task_not_accepted`: the task is not accepted) for pending or dismissed tasks. Repeating the call keeps the first `completed_at` and replaces only the note. The row and its citation are never deleted. |
| `DELETE /v1/admin/tasks/{task_id}/completion` | Reopens a task (`completion.status` becomes `open`), so it can appear in the follow-up queue again. Reopening an open task changes nothing. |
| `GET /v1/admin/jobs?status` | Lists jobs with attempts, next attempt and last error. |
| `POST /v1/admin/jobs/{job_id}/retry` | Requeues a failed job. Returns 409 Conflict if the job is not failed, its recording is already transcribed, or its audio expired. |
| `GET /v1/admin/usage?from_date&to_date` | Returns per-day provider usage. `budget_cap_enforced` is always `false`. |
| `POST /v1/admin/retention/purge` | Runs the audio purge now. The worker also runs it periodically. |

Tokens are created and revoked only with the `agentch token` CLI, never over HTTP.

## MCP (`agentch mcp`)

`agentch mcp` runs a stdio JSON-RPC server that implements `initialize`, `ping`, `tools/list` and `tools/call`. It advertises protocol versions 2025-06-18, 2025-03-26 and 2024-11-05. Its tools are `search_transcripts`, `list_recordings`, `get_transcript` and `list_task_candidates`. All of them are read-only and call the HTTP read API with `AGENTCH_READ_TOKEN`.
