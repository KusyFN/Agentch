# Auday compatibility and device validation

**Status:** not verified on an Apple Watch or iPhone. Agentch is not affiliated with Auday or Apple.

Auday's [FAQ](https://auday.ai/faq) advertises Cloud & self-hosted transcription and scheduled transcription via Shortcuts. It also describes an optional read-only, same-network Auday Skill that needs the connection page open. These are different interfaces. A successful generic multipart request to Agentch does not validate either Auday interface. [Release notes](https://auday.ai/releases) describe server-dependent recovery, timestamp handling and FLAC/WAV uploads; a single synchronous OpenAI-style endpoint may not be sufficient.

## Before claiming compatibility

1. Use a dedicated non-public test instance and a synthetic or purpose-made non-sensitive recording. Configure the actual Auday client using its supported settings. Do not intercept or bypass trust controls, and do not capture secrets or request bodies in logs.
2. Confirm supported media, response shape, job polling/retry behavior, authentication and what source time the client actually provides. Treat arrival time separately from recording time. Do not infer reliable recording time from an undocumented filename.
3. Validate a sample while the iPhone is unlocked, while locked, and after stopping recording. Measure the time from the original speech to server receipt and agent query availability. Record software versions and the expected versus observed state, not phone identifiers or credentials.
4. Repeat across disconnect/reconnect and duplicate delivery. Check transcript citations against the original timeline, including silence cuts and recording gaps. Make sure an ambiguous or failed upload does not create duplicate billable transcription calls.
5. Confirm early-clip processing separately from end-of-recording export. If background delivery does not work, keep manual export as the supported route. Do not advertise live alerts without verifying delivery during recording.
6. Verify speaker labeling on multiple people without assuming that anonymous labels refer to the same person across recordings. Check Japanese names, dates, numbers, negatives, and candidate task provenance.
7. Confirm the ten-day expiration removes server-side audio copies without removing searchable text, and agent credentials cannot retrieve audio. No public fixtures from production recordings.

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
