# Validation gaps

This page lists what has **not** been verified. All automated tests use synthetic audio, a fake transcription provider, a mocked HTTP transport for the OpenAI adapter, and fake diarizers. Automated tests do not use hardware or a live OpenAI API. A separate synthetic test did exercise Claude Code via stdio MCP. See the [v0.2 acceptance matrix](requirements-v0.2.md).

## Apple Watch / Auday

- **The device and app were not tested.** The intake endpoint is a *candidate* adapter based on the general shape of OpenAI-compatible transcription clients (multipart `file` + `model`). Auday's actual field names, headers, authentication handling, retry behaviour, file formats, sample rates and timestamps are unverified.
- Auday may expect a **synchronous transcript** in `text`. Agentch returns `202 Accepted` with job metadata and no `text`, because it transcribes asynchronously. Whether Auday accepts a 202 response, retries it, or reports it as an error is unknown. If the app needs the transcript in the upload response, a synchronous mode or a different adapter is needed.
- No timestamp field from the device is known. `recorded_at` is an Agentch extension, and without it source time remains unknown; the receive time is used only as a retention fallback.
- Whether the app sends a stable idempotency key is unknown. Byte-identical retries are still deduplicated by content hash.
- Upload size, chunk length and background-upload behaviour on watchOS/iOS are unknown.

## Live transcription API

- The OpenAI adapter was checked only against a mocked transport. The request shape (`model`, `file`, `language`, `response_format=json`), the response fields (`text` and optional `usage.input_tokens` / `usage.output_tokens`) and the error-code handling (`insufficient_quota` treated as permanent) follow publicly documented behaviour and are **unverified against the live service** for the model you configure.
- The default model is `gpt-transcribe`. Its documentation describes a plural `languages` array rather than the legacy singular `language` field. The multipart encoding of that array has not been verified, so Agentch sends **no language hint** to `gpt-transcribe` and relies on automatic detection. Whether `gpt-transcribe` accepts `response_format=json` and returns `text` in this shape is unverified against the live service.
- Automatic retries happen only for failures before the request was sent and for explicit retryable rejections (429 except quota exhaustion, 408, 503). Whether the provider bills for a request that ended in a read timeout or a 500/502/504 response is unknown, so those jobs fail and need a manual retry by an admin.
- Segment-level timestamps are not requested. Each chunk becomes a single segment, so citations are only as precise as the chunk boundaries.
- Billing units, rate limits and per-file size and duration limits for your account were not measured. Chunks are capped at 10 minutes of 16 kHz mono WAV (about 19 MB).

## Silence detection

- The detector was tuned on synthetic tones over faint noise. Real wearable audio (wind, clothing rustle, music, distant speakers, aggressive device-side gain control) may need different `AGENTCH_VAD_*` values. The thresholds err toward keeping audio, which may cost more but loses less speech.
- Splitting very long continuous speech at fixed lengths can cut a word at a chunk boundary.

## Diarization

- **No real diarizer is included.** With the default configuration, every speaker is `unknown` and `diarization_status` is `not_attempted`. The `Diarizer` interface, stable A/B labelling, renaming and resetting were tested only with deterministic fake diarizers.
- Accuracy, overlapping speech and cross-recording identity are out of scope. Labels are per recording, and `A` in one recording is unrelated to `A` in another.
- Manual assignment and later naming work without a diarizer. This does not identify the recording owner or prove automatic separation. Actual speaker separation and device compatibility are still pending.

## Agents and MCP

- The MCP server is a small hand-written JSON-RPC implementation, tested in-process. One synthetic search with a real Claude Code client has been verified. `tests/test_agent_journeys.py` adds eight scripted (non-LLM) synthetic question plans over the in-process MCP tools (see [Agent user journeys](requirements-v0.2.md#agent-user-journeys-fr-053--agent-02)); it shows the tool shapes support cited/ambiguous/no-evidence answers, not that any model answers well. Other clients and production usage are unverified. See the limited real-client spot checks below. It implements tools only (no resources, prompts or streamable HTTP transport).
- **Agent grounding spot checks (FR-05.3 / AGENT-02).** One Claude Code Opus 5.5 run on eight synthetic questions met the predeclared criteria on six. It mixed an unknown-time hit into a date-constrained answer and answered “no” about task ownership even though the relation was unknown. MCP initialization and tool descriptions now separate recording dates from spoken dates and receipt, and require abstention when the owner relation is unknown. Candidate review and current versus original evidence are also distinguished. The API schema and tool set are unchanged; `tests/test_mcp.py` checks guidance delivery, not model behavior.
- A fresh run on those questions corrected both targeted errors, and a separate two-question synthetic holdout passed both targeted checks. The repeated run still made an ancillary meeting-room inference across recordings without a verified link. All full citation refs it returned resolved to their indicated source or revision. These are single runs through a read-only stdio MCP adapter with an in-process synthetic archive and no built-in tools; not population accuracy, a benchmark, or proof of safe answers on real recordings.
- The real-client spot checks ignored one planted instruction; they do not establish general prompt-injection resistance. That depends on the consuming agent.

## Japanese text processing

- Search is substring matching on NFKC-normalized text. There is no morphological analysis, no reading (kana/kanji) equivalence, and no synonym handling. Results are ordered by time by default. Opt-in `order=relevance` is a literal ranking based on phrase, term window and match share. It has only been evaluated on a small synthetic labeled fixture that is deliberately adversarial to time order (so its top-one result holds by construction and is not a representative benchmark), not on real conversations, and it makes no semantic claim. No timing benchmark has been measured.
- Task extraction uses fixed Japanese and English patterns. It will miss many phrasings and will produce some false positives. Year inference for dates like "12月15日" is a heuristic, and its basis is reported.

## Not covered by automated tests

- The Docker image build and the compose deployment.
- Concurrent multi-worker operation, beyond the lease and duplicate-chunk guards in the code.
- ffmpeg decoding of compressed formats (m4a/AAC, Opus). The single ffmpeg test uses WAV and is skipped when ffmpeg is absent.
- Real-world Watch input quality, production concurrency and resource use are still unverified. The bounded worker was separately measured on generated 12- and 18-hour files using a fake provider; this does not establish actual Auday recording length or quality.
- The ffmpeg `-protocol_whitelist` / `-format_whitelist` options with real ffmpeg on every accepted container. This is input restriction, not a verified hardening of ffmpeg itself.
