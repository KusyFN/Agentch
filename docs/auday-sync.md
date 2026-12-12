# Auday synchronous compatibility (opt-in, phase 1)

Auday's in-app documentation says its OpenAI-compatible transport sends `POST {base}/audio/transcriptions`
(base URL ending in `/v1`) as multipart with `file`, `model` and `response_format`, offering only
`verbose_json` and `diarized_json`. Its **Connect & Save** probe uploads a short synthesized silent
clip without `X-Auday-Async`, expects a synchronous HTTP 200 with timestamped JSON, and rejects a
generic 202. Agentch's default intake answers 202, so this mode exists to pass that contract.

## Enabling

Disabled by default. When disabled, `verbose_json` is rejected with 422 as before, and `json`/`text`
keep the asynchronous 202 contract in every mode. With Compose, set the variables below in
the isolated instance’s environment file.

| Variable | Default | Bound |
| --- | --- | --- |
| `AGENTCH_AUDAY_SYNC_ENABLED` | `false` | boolean |
| `AGENTCH_AUDAY_SYNC_MAX_UPLOAD_BYTES` | 1048576 | 1 – 8 MiB (also never above `AGENTCH_MAX_UPLOAD_BYTES`) |
| `AGENTCH_AUDAY_SYNC_MAX_AUDIO_SECONDS` | 30 | 1 – 120 |
| `AGENTCH_AUDAY_SYNC_WAIT_SECONDS` | 25 | > 0 – 60 |
| `AGENTCH_AUDAY_SYNC_MAX_CONCURRENT` | 2 | 1 – 8 per API process |

The worker must be running: the API process never transcribes, it only waits for the worker.
A reverse proxy in front of Agentch needs a read timeout above the wait limit.

## Request

Same route, same `ingest` bearer token, same pre-parse auth and body-size guard:
`POST /v1/audio/transcriptions` with `response_format=verbose_json`. The source is always `auday`.
`X-Auday-Async` is ignored; the request always finishes synchronously. `diarized_json` is not
supported (422). Read and admin tokens are refused (403) exactly as for the async intake.

This first phase accepts only a complete PCM WAV of at least 1 ms within the byte and duration bounds (checked
before anything is stored).

## Response (200)

```json
{"text": "…", "segments": [{"start": 0.42, "end": 1.87, "text": "…"}]}
```

* `start`/`end` are **seconds** relative to the uploaded file (not milliseconds, not wall-clock),
  with `0 <= start < end <= measured duration` (the worker-measured duration of this source).
* `text` is every non-empty segment text joined with a single space. Nothing is invented.
* `speaker` is always omitted in this phase.
* Silence (no speech detected): `{"text": "", "segments": []}`. Whether Auday accepts an empty
  result for its silent probe must still be confirmed on a real device; tests do not fake speech.

## Errors (never a generic 202 in this mode)

| Status | `detail.code` | When |
| --- | --- | --- |
| 413 | `upload_too_large`, `audio_too_long_for_sync` | byte or duration bound |
| 422 | `invalid_sync_audio`, `empty_upload`, `invalid_source`, `unsupported_response_format`, `recording_already_expired` | bad input |
| 409 | `idempotency_key_reused` | key reused with different bytes (no processing) |
| 409 | `sync_result_unavailable` | the bytes/key match a recording of another token or source |
| 410 | `transcript_erased` | an admin erased (part of) this transcript |
| 502 | `transcription_failed`, `invalid_transcript_timing`, `duration_unavailable` | worker failed or stored data does not validate |
| 503 | `sync_capacity_exhausted` (`Retry-After`) | too many concurrent waits; nothing stored |
| 504 | `sync_timeout` | not finished in time; the accepted job continues in the background |

## Guarantees

* One persistent recording and one job through the normal intake. Re-sending the same bytes (or the
  same Idempotency-Key) by the same token returns the same result without new inference or charges.
* Dedupe is global across tokens, so the result is returned only when the matched recording was
  ingested by **this** token with source `auday`. Otherwise 409 with no transcript, recording id or
  timing disclosed. This does not grant access to read APIs or arbitrary recordings.
* Waiting uses short autocommit reads every 0.25 s; no database transaction is held. Concurrent waits
  are bounded per process and rejected (503) before intake when the bound is reached.
* A 413/504 after intake does not cancel the job: the recording stays in the archive as usual.

## Not implemented: native Auday async contract (documented for a later phase)

* A client may send `X-Auday-Async: 1`; a server may ignore it and finish synchronously (this phase
  does). Connect & Save is always synchronous. A bare HTTP 202 with only `Location` is unsupported.
* If async is enabled later, persist first, then return HTTP 202 with a JSON body of at most 4096
  bytes: `{"auday_async": 1, "task_id": "…", "result_token": "…", "duration_seconds": 12.34}`.
  `task_id` and `result_token` are two separately randomized 64-character lowercase hex strings;
  `duration_seconds` must be within 0.01 s of the true duration.
* `POST <transcriptions>/jobs/{task_id}/status` — no auth; optional `wait_seconds` (Auday uses 20;
  bounded server-side). HTTP 200 with `state` in `queued|processing|completed|failed`,
  `processed_seconds` and `duration_seconds`. Never text or secrets.
* `GET <transcriptions>/jobs/{task_id}/result` — requires `X-Auday-Result-Token`, plus the bearer
  token when one is configured. Reads are idempotent and never trigger new inference.


Operational notes: Deploy the short-clip test with a matching small global
`AGENTCH_MAX_UPLOAD_BYTES`. The normal pre-parse body guard uses that global limit,
while the additional sync-specific limit applies when staging an authorized request.
A replay of the same failed or erased recording does not create another job or undo
erasure. Cross-token deduplication may detect equal content; it never returns another
token’s recording ID or transcript. Use a dedicated private test instance.
