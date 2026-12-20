# Auday compatibility and device validation

**Device evidence.** The operator reports automatic transfer from Apple Watch to iPhone and successful transcription and date search for recordings received from the phone. Those observations do not identify the running build, exact adapter or clock provenance. The public tests below exercise the server with synthetic data. They do not reproduce the device or network. Agentch is not affiliated with Auday or Apple.

Auday's [FAQ](https://auday.ai/faq) advertises Cloud & self-hosted transcription and scheduled transcription via Shortcuts. It also describes an optional read-only, same-network Auday Skill that needs the connection page open. These are different interfaces. A successful generic multipart request to Agentch does not validate either Auday interface. [Release notes](https://auday.ai/releases) describe server-dependent recovery, timestamp handling and FLAC/WAV uploads; a single synchronous OpenAI-style endpoint may not be sufficient.

## Before claiming compatibility

1. Use a dedicated non-public test instance and a synthetic or purpose-made non-sensitive recording. Configure the actual Auday client using its supported settings. Do not intercept or bypass trust controls, and do not capture secrets or request bodies in logs.
2. Confirm supported media, response shape, job polling/retry behavior, authentication and what source time the client actually provides. Treat arrival time separately from recording time. Do not infer reliable recording time from an undocumented filename.
3. Validate a sample while the iPhone is unlocked, while locked, and after stopping recording. Measure the time from the original speech to server receipt and agent query availability. Record software versions and the expected versus observed state, not phone identifiers or credentials.
4. Repeat across disconnect/reconnect and duplicate delivery. Check transcript citations against the original timeline, including silence cuts and recording gaps. Make sure an ambiguous or failed upload does not create duplicate billable transcription calls.
5. Confirm early-clip processing separately from end-of-recording export. If background delivery does not work, keep manual export as the supported route. Do not advertise live alerts without verifying delivery during recording.
6. Verify speaker labeling on multiple people without assuming that anonymous labels refer to the same person across recordings. Check Japanese names, dates, numbers, negatives, and candidate task provenance.
7. Confirm the ten-day expiration deletes the audio files this Agentch instance registered (`audio_retention.purged`) without removing searchable text; this is file deletion, not proof of physical erasure, and it does not touch copies held elsewhere, and agent credentials cannot retrieve audio. No public fixtures from production recordings.

Suggested results format: software versions; input category; lock/sync state; actual receipt time; transcription completion time; citation check; duplicate request count; pass/fail and limitations. Synthetic CI and physical-device validation are separate release gates.

## Acceptance run sheet

Keep completed run sheets private. The public repository may contain only this template and redacted aggregate findings.

| Run | Verify | Record |
| --- | --- | --- |
| A: initial, unlocked | On iPhone open Auday Settings → AI & memory → Transcription → Cloud & self-hosted; use only supported settings for the authorized private test endpoint. Create a purpose-made short clip on Watch. | Auday/watchOS/iOS versions; media and allowed field names; whether auth is honored; source time/offset; response status and required keys; receipt, processing and search latency. Never retain header values or bodies. |
| B: locked, recording in progress | Leave iPhone locked, Watch recording. Use spoken time markers or a private operator clock. Compare with an unlocked control. | Whether audio arrives before stop, which device is needed, delay/duplicates, gaps, power state. An after-stop-only run must not pass daytime polling. |
| C: Shortcuts | Test Auday's supported Start transcription action on iPhone in a bounded scheduled run, with separate locked and unlocked observations. Do not automate recording start/stop. | Action completion and whether upload/job retrieval succeeds without opening iPhone. |
| D: disconnect and resume | While doing a consented test, interrupt only the test client's network, then reconnect; compare response/result recovery with a separate manual ZIP import. | Retry IDs/outcomes, equal-content duplicate behavior, whether a 202 is accepted, any loss; no inference about proprietary protocol from placeholders. |
| E: full-day continuous capture | On SE 3 start manually in morning, stop at night, and keep ordinary use. Note expected capture intervals and a short deliberate pause. | Operating duration, start/end battery, spontaneous stops, device sync gaps, required manual interventions. Server capacity and battery life are independent. |
| F: quality, 30–60 min | Prepare authorized private reference text/labels for quiet, walking, noise and multiple-speaker examples. Mark key names, dates, amounts, negations and task evidence. | CER with normalization documented; critical-field accuracy; speaker attribution errors and unknowns; task precision and recall; lost speech/delay; send duration vs source; estimated cost and host CPU/RAM/disk. Report sample sizes. |
| G: retention and bounded resource operations | In an isolated test stack, confirm generated media TTL using clock-controlled synthetic data; confirm old source evidence remains text-searchable after audio expires. | Build/runtime configuration, effective resource limits, restart outcome, no downloadable audio. Do not change or stop other services. |

## Bounded device test (issues #4, #6)

**Status: BLOCKED until an operator runs it.** Nothing below is an observed Auday result. The repository contains no Auday client facts beyond the public FAQ/release-note links above; do not fill gaps by assumption.

### Isolated, disposable stack (fake provider only)

- Fresh throwaway data directory created with `mktemp -d`, `AGENTCH_TRANSCRIPTION_PROVIDER=fake`, no OpenAI key in the environment. Never point at a production data directory, a real archive or a backup, and do not reuse, stop or reconfigure an existing Agentch or other service.
- Run `agentch serve` and `agentch worker` from this repo's public code on loopback and an unused high port. The worker needs `ffmpeg` on `PATH` even with the fake provider. `agentch token create` prints the secret once on stdout and the token id on stderr; capture the secret into a shell variable so it never appears in shell history, issue comments, screenshots or this sheet.

Copyable setup (run in a new terminal; if the port is taken, pick another rather than stopping whatever holds it):

```sh
set +x  # never trace commands that use test tokens
unset OPENAI_API_KEY OPENAI_API_KEY_FILE
AGENTCH_DATA_DIR="$(mktemp -d "${TMPDIR:-/tmp}/agentch-auday-test.XXXXXX")" || exit 1
test -d "$AGENTCH_DATA_DIR" || exit 1
export AGENTCH_DATA_DIR
export AGENTCH_TRANSCRIPTION_PROVIDER=fake AGENTCH_TIMEZONE=Asia/Tokyo
export AGENTCH_API_URL=http://127.0.0.1:18473
INGEST_TOKEN="$(agentch token create --scope ingest --name auday-test-ingest)"
READ_TOKEN="$(agentch token create --scope read --name auday-test-read)"
ADMIN_TOKEN="$(agentch token create --scope admin --name auday-test-admin)"
agentch serve --host 127.0.0.1 --port 18473 & SERVE_PID=$!
agentch worker & WORKER_PID=$!
# Wait until this serve process reports successful startup before checking health.
curl -fSs "$AGENTCH_API_URL/healthz"
```

- **Networking boundary:** the commands above listen on loopback only; nothing off this machine can reach them. Plain HTTP with a Bearer token across a LAN is **not** acceptable for this test, even on a home network: the token and audio would travel unencrypted. Never proceed if the test process failed to bind, even if an existing service answers the health check. A phone may be used only if the operator already has a trusted, private, encrypted and authenticated route to this loopback listener (for example an existing private VPN or an existing TLS endpoint whose certificate the phone already trusts) that needs no new configuration. Do not create or change firewall, router, proxy, tunnel, VPN or certificate policy for this test; do not bind to a non-loopback address; do not install a profile/CA or accept a certificate warning; do not disable client trust checks. If no such route already exists, or the client needs anything else, the case is **BLOCKED** — use the ZIP fallback (`AGENTCH_INGEST_TOKEN="$INGEST_TOKEN" agentch import-auday export.zip`).
- The fake provider returns placeholder text, not a transcription of the audio. It proves transport, receipt, job and citation plumbing only. Never present it, or a script imitating the app, as device verification; a request must come from the real Auday client to count.

### Where the operator observes facts

There is no Agentch UI. Observe only through existing authenticated read/admin APIs from the operator's own machine:

| Fact | Endpoint (scope) |
| --- | --- |
| Discover IDs: `jobs[].job_id`, `jobs[].recording_id`, `jobs[].status`, `jobs[].attempts`, `jobs[].last_error`, `jobs[].created_at` | `GET /v1/admin/jobs?limit=20` (admin) |
| Discover IDs: `recordings[].recording_id`, `recordings[].status` | `GET /v1/recordings?limit=20` (read) |
| `status`, `recording_time.source_start`, `.source_end`, `.trust`, `.basis`, `.received_at`, `.measured_duration_ms`, `audio_retention.expires_at`, `audio_retention.purged` | `GET /v1/recordings/{recording_id}` (read) |
| `segments[].citation.start_ms` / `.end_ms` (ms on the received source file's timeline) | `GET /v1/recordings/{recording_id}/segments` (read) |
| Clock and correction `history` | `GET /v1/admin/recordings/{recording_id}/clock` (admin) |
| Provider call counts | `GET /v1/admin/usage` (admin) |

A token of the wrong scope gets `403 insufficient_scope`; use the read token for `/v1/...` read routes and the admin token for `/v1/admin/...`. Example, from the same terminal:

```sh
curl -sS -H "Authorization: Bearer $ADMIN_TOKEN" "$AGENTCH_API_URL/v1/admin/jobs?limit=20"
curl -sS -H "Authorization: Bearer $READ_TOKEN" "$AGENTCH_API_URL/v1/recordings/REC_ID"
curl -sS -H "Authorization: Bearer $READ_TOKEN" "$AGENTCH_API_URL/v1/recordings/REC_ID/segments"
```

Record only field values needed for the sheet (status, timestamps, counts, offsets). Do not log request bodies, headers or audio. Agentch does not infer a recording time from file names or receipt; if `recording_time.source_start` is null (`trust` = `unknown`), record "unknown", not an estimate.

### Case A — unlocked, standard setting, generic async 202

This older case covers the generic intake contract only. Identify the request
mode before interpreting the status. For `verbose_json`, follow the
[short synchronous](auday-sync.md) or [native asynchronous](auday-async.md)
contract that was actually enabled. A generic receipt cannot stand in for a
successful synchronous probe or a completed transcript. Locked-iPhone
behavior is a separate app test, outside the server-side acceptance checks.

1. iPhone unlocked, Auday's standard self-hosted transcription setting pointed at the private endpoint. Record one purpose-made short clip on Watch.
2. Agentch answers `202` with job metadata and **no `text` field** — it does not return an empty or placeholder final transcript. Observe whether the client accepts the 202, then polls/retries, shows an error, or treats it as an empty result.
3. Record: response status seen by the server, whether a recording and one job exist, duplicate count, and what the client shows. If the client requires a synchronous final text or an auth/response shape Agentch does not support, record **UNSUPPORTED**, stop, and use `agentch import-auday` with a ZIP export. Do not change Agentch to fabricate text.

### Case B — iPhone locked, Watch still recording

1. Start recording on Watch, lock iPhone, keep recording for a fixed window chosen beforehand (e.g. 25 minutes), then stop. Auday's [FAQ](https://auday.ai/faq) describes normal Watch→iPhone sync preparation roughly every 15 minutes with exact timing depending on iOS; that is a client-side statement, not a backend arrival time, and a window shorter than one such interval cannot distinguish "no in-progress delivery" from "not yet synced".
2. Keep two separate observations: **before stop** — did any new recording/job appear in `GET /v1/admin/jobs` within the window? **after stop** — within a separate fixed bounded wait (e.g. 25 minutes, chosen beforehand) with the iPhone still locked, then again after unlocking.
3. Record each as observed / not observed within its window, with `jobs[].created_at`. A result here is a single bounded observation, not an end-to-end latency SLA. An after-stop-only arrival does not demonstrate in-progress delivery.

### Case C — marker samples around quiet and around a pause

Auday's FAQ distinguishes skipped silence (the app timeline position is kept) from an interruption (nothing is recorded for that time). That is the FAQ's description only; this case does not confirm it physically unless observed.

1. Use two distinct runs so the effects are not mixed. **C1 quiet:** marker, a known approximate stretch of silence while recording continues, marker. **C2 pause/interruption:** marker, a deliberate recording pause or interruption of known approximate length, marker. Speak short, distinct, non-sensitive markers (e.g. "マーカー1"); note the operator's own clock at each marker privately.
2. With the fake provider, text will not match the speech; use these runs only for offsets and receipt. `citation.start_ms`/`end_ms` are offsets in the file Agentch received, not in silence-trimmed audio and not wall-clock time. They only cover spans that Agentch's own voice detection found in that file, so a marker that is not detected has no offset to compare. Compare detected spans with the operator's notes and with what the app shows.
3. A successful upload is not timeline equivalence. Report, separately for C1 and C2, the observed offset differences and whether quiet or a pause shifted, split, merged or dropped spans. Do not convert offsets to wall-clock times unless the client supplied a trusted start; never infer timestamps.

### Metadata projection preflight (read-only; matching/applying not implemented)

`agentch auday-metadata-preflight PROJECTION.json [--counts-only]` checks one local JSON file the operator produced and reviewed. This is an Agentch-specific envelope (`projection: "agentch-auday-metadata"`, `schemaVersion: 1`, `data` list). Record fields are informed by the [auday-skill protocol](https://github.com/666ghj/auday-skill/blob/7d9386b/docs/protocol.md) and its synthetic fixture. Records carry stable `id`, `kind` (`transcript`/`highlight`/`summary`/`reflection`/`memory`), optional timezone-aware `start`/`end`, `timeZone`, `sourceIDs`, `status`, `revision`. The official Skill fixture uses a different envelope; native exports are not accepted directly.

- Only `transcript` and `highlight` are verified; other known kinds are counted only. Exact `start`/`end` strings and `sourceIDs` are kept after checks (offset required, `end >= start`, offset must agree with `timeZone`, strict ids, no duplicates). Same `id` with identical metadata is an exact duplicate; differing metadata is a conflict and no winner is chosen.
- Bodies, titles and names are never printed. No network, archive, database or audio access.
- `highlight` is AI-generated and is never treated as a raw Watch mark (Watch Marks are raw taps). Fields that look like raw marks, speaker/voice labels, location or health data are refused, not interpreted: Auday's FAQ says voice profiles stay on the iPhone and labels are applied locally after speaker segmentation.
- Retrieval (this command), matching to an Agentch clip and applying metadata are separate stages. The last two do not exist yet; A timestamp alone does not establish source identity. The exact Auday WAV basename helper recognizes a UTC-stamped candidate without changing any timestamp; establish its time semantics against the iPhone and validate clip identity separately before any backfill.

**Operator check (BLOCKED until run; not automated):** agree on one non-sensitive Auday hour with one known Watch tap and one utterance by the operator under their own label. Compare what the normal upload surface delivers against the official local All Text view or a separately saved Markdown export, and record whether the tap and the label appear at all and where. Do not modify the app, register or export voice profiles, collect location/health data, or claim any background connection. Keep the projection file private and run the preflight on it only after review.

### Exit

Revoke the three tokens (ids from `agentch token list`), then stop only the processes this run started:

```sh
agentch token list
agentch token revoke TOKEN_ID   # once per token created above
kill "$WORKER_PID" "$SERVE_PID"
echo "$AGENTCH_DATA_DIR"        # confirm it is the mktemp folder from setup before removing it by hand
```

Agentch does not delete any directory itself; the operator removes the `mktemp` folder manually after checking the path. Removing files is ordinary file deletion, not a guarantee of physical erasure on the storage device. Report each case as PASS / FAIL / UNSUPPORTED / BLOCKED with the template below. Real-device support stays BLOCKED in `docs/requirements-v0.2.md` until a completed private run sheet exists. The offline server side of Case A is covered by `tests/test_device_readiness_contract.py` (synthetic, fake provider).

Suggested redacted results template:

```text
Case ID / build commit / device OS and app versions:
Input class / reference span count / test duration:
Phone state / network state / recording still active:
Expected result / observed result:
Source-start/end known? Basis? Received / searchable at:
Request/response shape summary (no credentials or bodies):
Missing or duplicate clip count / provider calls / evidence offsets:
Metrics (normalization, denominators, CPU/RAM/disk, units):
PASS | FAIL | BLOCKED / limitation / next action:
```

Use a mock provider for the transport checks first. A live provider run needs
the operator's existing key supplied directly to the worker and explicit
permission for the particular test audio. Do not paste keys or real audio into
GitHub, CI, logs, or this worksheet.
