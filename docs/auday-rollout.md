# Auday async: staged rollout to a locked-iPhone trial

This guide takes the server-side async smoke ([auday-async.md](auday-async.md#ci-compose-smoke-synthetic))
to a bounded trial with the real Auday app. It only orders and gates steps; the contract, limits and
offline checks live in [auday-async.md](auday-async.md), Compose and secrets in
[operations.md](operations.md), retention in [retention-operations.md](retention-operations.md), and
device cases in [auday-validation.md](auday-validation.md). The locked-iPhone sequence below is a test plan, not a device result.

Placeholders: `STAGE_DIR` is a private directory outside the repository (mode 0700), `PROJECT` a new
Compose project name, `PORT` an unused loopback port, `HOST.TAILNET` the tailnet name of the host.
Never paste keys, tokens, task ids, result tokens, audio, transcripts or device details into notes,
issues or chat.

## Stage 1: synthetic only, new isolated stack, fake provider

Goal: prove readiness, restart and rollback of the real base + async overlay on the target host,
without touching any other service or existing data.

### 1.1 Snapshot what already exists

```sh
docker ps -a --format '{{.ID}} {{.Names}} {{.State}} {{.Ports}}' | sort > "$STAGE_DIR/before-containers.txt"
docker volume ls --format '{{.Name}}' | sort > "$STAGE_DIR/before-volumes.txt"
```

`PROJECT` must not appear in either list. If `PORT` is in use, pick another; never stop what holds it.

### 1.2 Files (all in `STAGE_DIR`, none in the repository)

* `stage.env` — `AGENTCH_TRANSCRIPTION_PROVIDER=fake`, `AGENTCH_AUDAY_SYNC_ENABLED=true`,
  `AGENTCH_AUDAY_ASYNC_RESULT_KEY_HOST_FILE=STAGE_DIR/auday-result.key`. No `OPENAI_API_KEY*`; run
  with `unset OPENAI_API_KEY OPENAI_API_KEY_FILE` in the shell.
* `auday-result.key` — the HMAC result-token key, generated as in
  [auday-async.md](auday-async.md#result-token-key-separate-secret-api-only), owned by UID 10001, mode
  0400. It is **not** the provider key. Generate it once and treat it as stable: changing it turns every
  outstanding receipt into 404 `task_not_found`.
* `port.yml` — the base file publishes `127.0.0.1:8080`, which an existing stack may already use.
  Replace (not append) the binding, as the CI smoke does:

  ```yaml
  services:
    api:
      ports: !override
        - "127.0.0.1:PORT:8080"
  ```

Use one command prefix for every step so nothing reaches another project:

```sh
DC="docker compose -p PROJECT --env-file STAGE_DIR/stage.env \
  -f docker-compose.yml -f docker-compose.auday-async.yml -f STAGE_DIR/port.yml"
$DC config >/dev/null   # renders only; refuses if the key path is unset
$DC up -d --build
```

### 1.3 Readiness evidence (record pass/fail, not values)

| Check | How |
| --- | --- |
| All three services up; api and retention `healthy` | `$DC ps` |
| Retention scheduler OK | `$DC exec retention agentch retention --check` |
| Only loopback published | `docker port PROJECT-api-1` shows `127.0.0.1:PORT` only; no ingress, proxy or tailnet route exists for this stack |
| Key only in api | `$DC exec api test -r /run/secrets/agentch_auday_result_key` succeeds; the same `test -e` in `worker` and `retention` fails |
| No provider key anywhere | `$DC exec worker sh -c 'test -z "$OPENAI_API_KEY" && test -z "$OPENAI_API_KEY_FILE"'` |
| Contract | Steps 2–7 of [offline staging acceptance](auday-async.md#offline-staging-acceptance) against `http://127.0.0.1:PORT`, with tokens from `$DC exec -T api agentch token create --scope … --name …` captured into shell variables |
| Restart | `$DC restart api worker`; the same result token returns a byte-identical body (compare hashes, not text) |
| Logs | Use a synthetic request to [check the application and proxy logs](operations.md#request-logs) for leaks. Expect no request targets, tokens, headers or bodies. The CLI disables Uvicorn access logs. |

### 1.4 Rollback and no-impact proof

```sh
$DC down                      # this project only; no -v
docker ps -a --format '{{.ID}} {{.Names}} {{.State}} {{.Ports}}' | sort | diff "$STAGE_DIR/before-containers.txt" -
docker volume ls --format '{{.Name}}' | sort | diff "$STAGE_DIR/before-volumes.txt" -
```

Expected: no container differences, and the only new volume is `PROJECT_agentch-data`. If a restart
needs to be ruled out, compare the unchanged containers' `State.StartedAt` before and after; elapsed
uptime strings cannot be compared literally. Then remove only that throwaway volume
(`docker volume rm PROJECT_agentch-data`) and the throwaway key, as in step 8 of the offline acceptance.
Stage 1 never connects the Auday app.

## Gate: operator decision

Stage 2 sends real recordings to the provider. Proceed only when the operator has explicitly decided
**which** recordings are eligible to be sent, has consent/legal coverage
([security.md](security.md)), and understands that API requests are billable
([usage metering](operations.md#usage-metering-not-a-budget-cap)). Check the actual provider
account controls; a budget alert is not a hard stop. Without that decision, stop here.

## Stage 2: real trial

### 2.1 Before touching the app

* **Backlog.** Do not assume enabling automatic transcription sends only new recordings. Before
  enabling, the operator inspects in the app which existing recordings could be sent. If the backlog
  includes anything not eligible, do not enable. Never delete or clear app history to shrink it.
* **Existing endpoint.** Write down the app's current transcription setting (privately) and keep the
  existing server running unchanged. Switch only once the rollback in 2.5 is written and tested.
* **Never fake transcripts into the app.** The stack the app points at must run
  `AGENTCH_TRANSCRIPTION_PROVIDER=openai`. A fake-provider stack is never reachable from the device.

### 2.2 Stack

A new `PROJECT` and `STAGE_DIR` (not the Stage 1 ones, not an existing archive), same `port.yml`
pattern, plus the file-secret overlay so the provider key reaches the worker only:

```sh
DC="docker compose -p PROJECT --env-file STAGE_DIR/stage.env -f docker-compose.yml \
  -f docker-compose.secrets.yml -f docker-compose.auday-async.yml -f STAGE_DIR/port.yml"
```

`stage.env` sets `AGENTCH_TRANSCRIPTION_PROVIDER=openai` and
`AGENTCH_OPENAI_API_KEY_SECRET_FILE=STAGE_DIR/openai_api_key` (permissions as in
[operations.md](operations.md#openai-key-environment-or-file-secret)). Before connecting the app, repeat the configuration and secret-scope checks from 1.3, not the
upload/replay test, with these differences: `/run/secrets/openai_api_key` readable in `worker` only, the result key in `api`
only, neither in `retention`. Keep the worker stopped and ingress disabled until the operator is
ready. Do not reuse the fake-provider smoke with real credentials; use synthetic tests for Stage 1.

**Retention, explicitly:** the `retention` service runs with `AGENTCH_RETENTION_MODE=dedicated` and
must be healthy before the app is switched. The audio window is 10 days (the code default and policy
ceiling); Compose does not forward `AGENTCH_AUDIO_RETENTION_DAYS`, so verify it on the first real
recording: `audio_retention.expires_at` uses the trusted end when present, otherwise the trusted start or
receipt, with the anchor no later than receipt, plus 10 days
(`GET /v1/recordings/{id}`). `AGENTCH_AUDAY_ASYNC_TASK_TTL_SECONDS` (default 7 days) stays below it.

### 2.3 Route: tailnet only

* TLS terminates on the host via Tailscale Serve to `127.0.0.1:PORT`; the app uses
  `https://HOST.TAILNET:<serve-port>/v1` (omit the port only for 443). Choose a dedicated Serve
  listener that does not replace a listener for another service. The iPhone reaches it only through its Tailscale app.
* **No Funnel**, no router/firewall port forward, no public DNS, no non-loopback bind. Confirm
  the new listener is tailnet-only. Do not change any existing listener.
* Proxy read timeout above `AGENTCH_AUDAY_ASYNC_STATUS_MAX_WAIT_SECONDS` (20 s) and body limit at or
  above the async upload limit (128 MiB) — confirm both on the host; if the proxy cannot meet them,
  stop. Make sure it does not log request paths, headers or bodies.
* App settings: only those Auday documents (Cloud & self-hosted, base URL, ingest bearer); see
  [auday-sync.md](auday-sync.md) for Connect & Save. Do not set anything else by guesswork.

### 2.4 Upgrades during the trial

Same `PROJECT`, same `stage.env`, same key files: `$DC up -d --build`. Back up the database first
([operations.md](operations.md#backups)). Never `down -v`, never delete or recreate the volume, never
regenerate `auday-result.key` (rotate only with the previous-key procedure in
[auday-async.md](auday-async.md#result-token-key-separate-secret-api-only)).

### 2.5 Rollback / reversion

1. In the app, restore the recorded previous transcription setting.
2. Remove only the dedicated Tailscale Serve listener for this stack.
3. `$DC stop api worker` (keep the volume, key and retention process; unexpired receipts can resolve after restart).
4. Verify retention stays healthy until the trial’s audio expires. Transcript retention is separate;
   old backups must be handled according to the retention policy.

### 2.6 What to measure (counts and rates only)

Keep a private sheet per window (fixed length chosen beforehand), using the run-sheet template in
[auday-validation.md](auday-validation.md#bounded-device-test-issues-4-6). Never record audio, text,
task ids, result tokens, bearer values or device identifiers.

| Stage of delivery | Source |
| --- | --- |
| **Received** | Use [`GET /v1/intake/status`](api.md#intake-status) with the intended lookback window. Keep its receipt bounds. It counts each recording once. If the test client exposes POST 202 counts, record them separately because retries can also return 202. |
| **Completed / failed** | Compare job status per window; use `GET /v1/admin/usage/report` for provider duration and calls, not invoices |
| **Successful result reads (not distinct jobs)** | Use the test client's count of HTTP 200 responses from the result endpoint if available. Otherwise mark this measure **unmeasured**. Missing access logs do not mean zero reads. |
| **Displayed** | operator count of transcripts visible in the app |

Report counts and total audio duration. Two successful reads can be the same job fetched twice.
Do not use the read count as a percentage of jobs fetched, as proof of delivery, or to match a
particular result. Keep request logging off. Never save the result URL to count reads.
If the initial test window has exactly one eligible result and no unfinished earlier jobs, reconcile
it with the one transcript in the app. If several recordings are queued together, the run can still
show the upload behavior, but do not claim complete end-to-end delivery unless the operator can
reconcile each result in the app or a dedicated aggregate counts each job's first successful fetch.
Server completion is not the same event as app display.

### 2.7 Locked and reconnect behaviour

Use the locked-device scenario in [auday-validation.md](auday-validation.md#case-b--iphone-locked-watch-still-recording)
as a starting point, using the native async stack in this guide rather than that document’s generic
202 stack. Add an iPhone-only network interruption and reconnect; do not interrupt the server or
other devices for this check. Record receipts, available read counts and displayed counts per
window before and after unlock and after reconnect. One device and one app version prove only that
combination: report "observed on one device", never general device coverage. The pending items in
[auday-async.md](auday-async.md#idempotency-and-interrupted-receipts) stay pending unless observed.
