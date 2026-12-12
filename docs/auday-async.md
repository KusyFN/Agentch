# Native Auday asynchronous mode (opt-in)

Auday can upload a long recording with `X-Auday-Async: 1`, receive a small HTTP 202 receipt, and then
poll for status and fetch the result. This mode implements that contract for **complete PCM WAV**
uploads. It is disabled by default; the synchronous short-clip mode ([auday-sync.md](auday-sync.md))
and the normal `json`/`text` 202 intake are unchanged.

## When it applies

All three must hold, on the normal intake route `POST /v1/audio/transcriptions` with the `ingest` token:

1. `AGENTCH_AUDAY_ASYNC_ENABLED=true` (and a result key is configured, see below);
2. header `X-Auday-Async: 1` (exactly `1`);
3. `response_format=verbose_json`, source `auday`.

Without the header, `verbose_json` behaves exactly as before: synchronous when
`AGENTCH_AUDAY_SYNC_ENABLED=true` (Connect & Save probe), otherwise 422. `json`/`text` are never affected.

## Limits

| Variable | Default | Bound |
| --- | --- | --- |
| `AGENTCH_AUDAY_ASYNC_ENABLED` | `false` | boolean |
| `AGENTCH_AUDAY_ASYNC_MAX_UPLOAD_BYTES` | 134217728 (128 MiB) | 1 B – 1 GiB, never above `AGENTCH_MAX_UPLOAD_BYTES` |
| `AGENTCH_AUDAY_ASYNC_MAX_AUDIO_SECONDS` | 3600 (1 h) | 1 s – 4 h, never above `AGENTCH_MAX_AUDIO_DURATION_SECONDS` |
| `AGENTCH_AUDAY_ASYNC_TASK_TTL_SECONDS` | 604800 (7 days) | 1 h – audio retention ceiling |
| `AGENTCH_AUDAY_ASYNC_STATUS_MAX_WAIT_SECONDS` | 20 | 0 – 30 |
| `AGENTCH_AUDAY_ASYNC_MAX_CONCURRENT_WAITS` | 4 | 1 – 16 per API process |
| `AGENTCH_AUDAY_ASYNC_REQUESTS_PER_SECOND` | 10 | > 0 – 100 (status/result) |

An upload is refused when it exceeds **128 MiB or 1 hour, whichever comes first** (413
`upload_too_large` / `audio_too_long_for_async`, checked before anything is stored).

* Practical case, 16 kHz mono 16-bit PCM: 32 000 B/s, so 1 h ≈ 115.2 MB (< 128 MiB). The 1 h limit is reached first.
* 48 kHz stereo 16-bit: 192 000 B/s, so 128 MiB ≈ 11.6 min. The byte limit is reached first.

Accepted: uncompressed PCM WAV (format tag 1), 1–2 channels, 8–32 bit, 8–96 kHz, ≥ 1 ms, read to the end
(truncated files are refused with 422 `invalid_async_audio`). **FLAC, M4A, MP3 and other compressed
formats are not supported in this mode** (use the normal `json`/`text` intake or batch import for them).

## Result-token key (separate secret, API only)

`result_token = HMAC-SHA256(key, context || task_id)`. The key is a server-generated 32-byte secret given
as 64 hex characters, never stored in the database, and needed only by the API (the worker never sees
it). It is **not** the OpenAI key or an ingest token. Set exactly one of:

* `AGENTCH_AUDAY_ASYNC_RESULT_KEY_FILE` (preferred) — path to a file with the hex key;
* `AGENTCH_AUDAY_ASYNC_RESULT_KEY` — the hex key inline.

Startup fails with a configuration error if async is enabled and no valid key is set. Generate one with:

```sh
umask 077 && python3 -c "import secrets; print(secrets.token_hex(32))" > /path/outside/repo/auday-result.key
```

**Rotation (optional).** `AGENTCH_AUDAY_ASYNC_RESULT_PREVIOUS_KEY_FILE` (or `..._PREVIOUS_KEY`) is a
verify-only key: new receipts are issued with the current key, tokens issued under the previous key keep
working. It is never required; leave it unset normally. It must differ from the current key. Remove it
after the task TTL has passed since the rotation.

## Compose

The normal `docker-compose.yml` does not enable async. Use the dedicated overlay:

```sh
# .env: AGENTCH_AUDAY_ASYNC_RESULT_KEY_HOST_FILE=/path/outside/repo/auday-result.key
# .env: AGENTCH_AUDAY_SYNC_ENABLED=true  # Auday’s headerless Connect & Save check
docker compose -f docker-compose.yml -f docker-compose.auday-async.yml up -d
```

It sets `AGENTCH_AUDAY_ASYNC_ENABLED=true`, mounts the key as a Compose secret at
`/run/secrets/agentch_auday_result_key` **into the api service only**, and leaves auth, provider and
all other defaults alone. No key ships with the repository; Compose refuses to start until the host
path is set. File-backed Compose secrets on Linux may retain the host file's ownership and mode.
With the stock image the API runs as UID 10001. On a standard, non-remapped Linux Docker host,
make the file readable by UID 10001 (for example `sudo chown 10001 /path/outside/repo/auday-result.key`
and mode `0400`); do not make it world-readable. On rootless or UID-remapped hosts, use the mapped
UID and verify readability inside the API container without printing the key. Keep the headerless
sync mode enabled for Auday’s Connect & Save probe, and keep its limits small.

During a rotation, mount the old key with a small local overlay of your own, e.g.

```yaml
services:
  api:
    environment:
      AGENTCH_AUDAY_ASYNC_RESULT_PREVIOUS_KEY_FILE: /run/secrets/agentch_auday_result_previous_key
    secrets: [agentch_auday_result_previous_key]
secrets:
  agentch_auday_result_previous_key:
    file: /path/outside/repo/auday-result.previous.key
```

A reverse proxy needs a read timeout above `AGENTCH_AUDAY_ASYNC_STATUS_MAX_WAIT_SECONDS` and a body limit
at or above the upload limit.

## Contract

**Upload → 202** (`Cache-Control: no-store`, body ≤ 4096 bytes), after the recording and its job are
persisted through the normal intake:

```json
{"auday_async": 1, "task_id": "<64 hex>", "result_token": "<64 hex>", "duration_seconds": 12.34}
```

`duration_seconds` is computed from the WAV header (frames / rate).

**Status** — `POST /v1/audio/transcriptions/jobs/{task_id}/status`, no bearer (the random `task_id` is
the capability). Optional `wait_seconds` (query, JSON, urlencoded or multipart; Auday sends 20), clamped to
the server ceiling. 200 with `state` in `queued|processing|completed|failed`, `processed_seconds`,
`duration_seconds`, plus `error` (`transcription_failed` or `transcript_erased`) when failed. Never text, ids of other objects, or secrets.

**Result** — `GET /v1/audio/transcriptions/jobs/{task_id}/result` with `X-Auday-Result-Token` **and** the
bearer of the same active ingest token that uploaded. 200 body as in sync mode
(`{"text": …, "segments": [{"start", "end", "text"}]}`, seconds relative to the file, no `speaker`).

| Status | `detail.code` | When |
| --- | --- | --- |
| 404 | `task_not_found` | disabled, malformed, unknown, expired, revoked or foreign task, or wrong result token (all identical) |
| 409 | `result_not_ready` | not completed yet; keep polling status |
| 409 | `idempotency_key_reused`, `async_result_unavailable`, `async_task_conflict` | upload conflicts (nothing disclosed) |
| 410 | `transcript_erased` | an admin erased the transcript |
| 413 | `upload_too_large`, `audio_too_long_for_async`, `status_body_too_large` | bounds |
| 422 | `invalid_async_audio`, `empty_upload`, `invalid_source`, `invalid_wait_seconds`, `recording_already_expired` | bad input |
| 429 | `rate_limited` (`Retry-After`) | status/result rate limit |
| 502 | `transcription_failed` | worker failed |
| 503 | `async_unavailable` | enabled without a usable runtime (no token is ever issued) |

## Idempotency and interrupted receipts

* Status and result only read the database; they never start inference or call a provider. Repeated
  result reads return the same body.
* Re-uploading the same bytes (or the same `Idempotency-Key`) with the same token returns the **same**
  `task_id` and `result_token` (the token is derived, so it survives API restarts) without a new job or
  charge. A re-upload after the task expired is refused (410), not re-processed.
* If the 202 receipt is lost (connection dropped after persistence), the client recovers by retrying
  the upload, which yields the same receipt, then polling status. Agentch does not push results.
* **Pending verification:** whether the Auday app actually retries this way, and resumes polling after an
  app/device restart, has not been verified on a real device.

## CI Compose smoke (synthetic)

The `auday-async-compose-smoke` job in `.github/workflows/compose-smoke.yml` runs
`scripts/auday_async_compose_smoke.py` against the real base + async overlay under a new throwaway
Compose project and volume, on loopback, with the fake provider, a generated tone and a throwaway key
(owned by UID 10001, mode 0400, deleted afterwards). It checks that only the api mounts the key, that
an upload with the worker not yet started gets 202/`queued`/409, that the task, status and receipt
survive an api restart, that a duplicate upload returns the same receipt without a new recording, job
or task, that wrong result tokens and another ingest token get 404, and that after the worker
completes the task the result is byte-identical across api and worker restarts.

**What it does not prove:** that a real Auday device uploads automatically, works while the iPhone is
locked, copes with real networks or a TLS proxy, or retries and resumes polling after an app or device
restart. The smoke's "duplicate upload" and "restart" are server-side simulations; the client behavior
listed under *Pending verification* above is still unverified.

## Offline staging acceptance

Use a dedicated private instance, `AGENTCH_TRANSCRIPTION_PROVIDER=fake`, a throwaway data volume, a
throwaway key and a throwaway ingest token. **No public ingress, no real credentials, no real recordings.**
Access only via `127.0.0.1`.

1. Start with the overlay; confirm the plain `docker-compose.yml` alone still reports async disabled
   (a request with `X-Auday-Async: 1` and no sync mode gets 422).
2. Synthesize audio locally, e.g. `ffmpeg -f lavfi -i "sine=frequency=440:duration=5" -ar 16000 -ac 1 -c:a pcm_s16le tone.wav`
   (and a 1 h + 1 s file, a truncated file, and a FLAC to confirm 413/422 refusals).
3. Upload `tone.wav` with `X-Auday-Async: 1`, `response_format=verbose_json`, `source=auday`: expect 202
   with the four fields and `duration_seconds` ≈ 5.00.
4. Poll status with `wait_seconds=20` until `completed`; fetch the result with the token and bearer.
5. Re-upload the same file: identical `task_id`/`result_token`, no new job. Restart the api container and
   fetch the result again with the same token: identical body.
6. Negative checks: wrong result token, another ingest token, read/admin token → 404/403; result before
   completion → 409.
7. Headerless `verbose_json` with `AGENTCH_AUDAY_SYNC_ENABLED=true` still answers synchronously.
8. Tear down and delete the volume and key file.

For the staged path from this offline run to a bounded trial with the real app (isolated stack,
operator gate, tailnet-only route, rollback), see [auday-rollout.md](auday-rollout.md).


### Optional native Auday filename clock

`AGENTCH_AUDAY_NATIVE_FILENAME_CLOCK_ENABLED=false` by default. An operator who has matched their Auday device’s displayed recording start to the timestamp of the **same** uploaded clip may opt in. Coverage is only authenticated native asynchronous Auday PCM WAV uploads using the exact observed UTC-plus-UUID basename; an explicit start field always takes precedence, including an invalid explicit start. Plausibility checks compare the exact uploaded duration and receipt, not an inferred end from speech detection. The read API preserves the `auday_native_filename_utc` basis, and absolute time is still only chunk precision. Receive time is never treated as a recording timestamp.

The option changes no existing recordings, including retried file matches. Use separately verified source evidence before correcting historical timings. No Watch mark, speaker label, or voice profile is inferred from the filename or transcript.
