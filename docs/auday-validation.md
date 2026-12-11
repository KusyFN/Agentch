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
