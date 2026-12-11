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
| `AGENTCH_MAX_UPLOAD_BYTES` | 512 MiB | App-level bound on the intake request: limit + 64 KiB multipart overhead, enforced on declared `Content-Length` and on bytes actually received (also chunked), after token check and before multipart parsing. Keep a proxy body limit (e.g. nginx `client_max_body_size`) at or above this value plus overhead; the proxy also owns timeouts and rate limits. |
| `AGENTCH_MAX_AUDIO_DURATION_SECONDS` | `7200` | Longest decoded audio the worker accepts. It bounds decoder memory, and longer recordings fail before any provider call. |
| `AGENTCH_MAX_JOB_ATTEMPTS` | `5` | |
| `AGENTCH_RETRY_BASE_SECONDS` / `_MAX_SECONDS` | `30` / `3600` | Backoff range for retries. |
| `AGENTCH_JOB_LEASE_SECONDS` | `1200` | Renewed right before each ffmpeg run and each provider request. It must be at least the larger of `AGENTCH_FFMPEG_TIMEOUT_SECONDS` and `AGENTCH_OPENAI_TIMEOUT_SECONDS` plus 120 seconds, or the worker refuses to start. |
| `AGENTCH_PURGE_INTERVAL_SECONDS` | `600` | |
| `AGENTCH_VAD_MIN_SILENCE_MS`, `_PADDING_MS`, `_MARGIN_DB`, `_MAX_CHUNK_MS` | `1500`, `400`, `8`, `600000` | Silence-detection tuning. |
| `AGENTCH_FFMPEG_PATH`, `AGENTCH_FFMPEG_TIMEOUT_SECONDS` | `ffmpeg`, `900` | |
| `AGENTCH_DIARIZER` | `none` | Only `none` is implemented. |

## Resource limits (Docker Compose)

`docker-compose.yml` sets per-service limits. Each one can be overridden from `.env`:

| Setting | API | Worker | Variable |
| --- | --- | --- | --- |
| CPU (`cpus`) | 1.0 | 1.0 | `AGENTCH_API_CPUS` / `AGENTCH_WORKER_CPUS` |
| Memory (`mem_limit`, swap disabled via an equal `memswap_limit`) | 512m | 4g | `AGENTCH_API_MEMORY` / `AGENTCH_WORKER_MEMORY` |
| Processes and threads (`pids_limit`) | 128 | 64 | `AGENTCH_API_PIDS` / `AGENTCH_WORKER_PIDS` |
| Logs (`json-file`) | 3 × 10 MB | 3 × 10 MB | fixed in the file |

Both services also run with `no-new-privileges`. No ports were added; the API is still published only on `127.0.0.1:8080`.

**Liveness.** The API has a Compose `healthcheck` that calls the existing `GET /healthz` from inside the container with the image's Python (the image has no curl). `docker compose ps` shows `healthy`/`unhealthy`. Compose does **not** restart a container that is only unhealthy; `restart: unless-stopped` acts only when the process exits. The worker serves no route and has no healthcheck. Use `GET /v1/admin/jobs` to see stuck jobs.

**Thread pools.** ffmpeg runs with `-threads 1` (decoder and encoder), `-filter_threads 1` and `-filter_complex_threads 1`. The image sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1. Without these, ffmpeg and numpy size their pools from the host CPU count, which a CPU quota does not hide, and could hit `pids_limit` on a large host. The protocol allowlist (`file`) and the demuxer allowlist are unchanged.

### Sizing the worker's memory

The worker still decodes each recording completely into memory as 16 kHz mono int16 PCM (32 kB per second of audio). Silence detection then makes float64 copies. These are estimates from the code, not measurements:

| Stage | Approximate peak per second of audio |
| --- | --- |
| ffmpeg output buffer + int16 copy (the decode runs `-t max+1`) | about 64-96 kB |
| Frame levels (float64 temporaries, padded buffer, int16 samples) | about 420 kB |

So the worker needs about **0.45 MB × `AGENTCH_MAX_AUDIO_DURATION_SECONDS` + about 0.3 GB** for the interpreter, ffmpeg and the provider client. For the default 7200 s, that is about 3.5 GB, so the default limit is 4g. Ways to lower it:

- Lower `AGENTCH_MAX_AUDIO_DURATION_SECONDS` (Compose passes it to the worker). For example, 3600 s needs about 2 GB, so `AGENTCH_WORKER_MEMORY=2500m` leaves headroom. Longer recordings then fail as "too long" before any provider call.
- Do not lower `AGENTCH_WORKER_MEMORY` alone. If the worker exceeds the limit, the kernel kills it mid-job. After restart the job is picked up again once its lease expires and is likely to be killed again. The recording is not transcribed, and the logs show only a restart. How the attempt counter treats these kills was not checked in this change.

A streaming PCM pipeline, which would make memory independent of duration, is a separate workstream and is not part of this change.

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
- that a generated 2.5 s tone is transcribed by the fake provider, and that the result and limits survive `docker compose restart`.

It removes only its own project (`down --volumes --rmi local`). It shows the default limits are applied by that runner's Docker engine. It is **not** evidence that they are enforced on your production host, under rootless Docker, Docker Desktop or with non-default `.env` overrides; check those with `docker inspect` and `docker stats` where you deploy.

## Usage metering (not a budget cap)

Each provider call records the audio milliseconds and bytes sent, the outcome and any token counts in the response. `GET /v1/admin/usage` aggregates the events per day. Agentch **never blocks work because of spend**. To cap cost, set limits in the provider account. Failed calls are recorded too, because some providers may bill for them.

## Retention checks

- `GET /v1/recordings/{id}` shows `audio_retention.expires_at`, `purged_at` and `purged`.
- If the worker is stopped for longer than the retention window, queued jobs fail with "audio expired before transcription completed". The text of those recordings is lost because transcription never ran.

## Backups

Back up the SQLite database with `sqlite3 agentch.sqlite3 ".backup ..."`. If backups include `audio/`, they must also expire within 10 days to keep the retention promise.
