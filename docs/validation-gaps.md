# Validation gaps

The regular offline suite uses generated data, fake transcription, a mocked OpenAI transport and stand-in diarizers. Separate opt-in runs use local public speaker models and Japanese system voices. Historical live-provider and Claude Code spot checks are noted below. None of these reproduces a particular device, account or deployment. See the [v0.2 acceptance matrix](requirements-v0.2.md).

## Apple Watch / Auday

- The operator reports automatic Watch-to-iPhone transfer and successful transcription and date search for recordings that reached the server. These observations do not identify the exact transport, app version, upload time or server build. No device session was run for the changes described here.
- The default intake returns HTTP 202 Accepted with job details and no transcript. The opt-in [short synchronous](auday-sync.md) route can return HTTP 200 OK with timestamped JSON. The separate [native asynchronous](auday-async.md) route accepts complete PCM WAV with the documented request fields and header, then serves status and results. A generic receipt alone does not verify either native flow.
- The server distinguishes a supplied recording time, an explicitly enabled and validated Auday filename clock, an admin correction and an unknown clock. The last case retains relative offsets and never enters a dated answer. A date lookup succeeding on one recording does not establish the clock basis of another.
- The actual device's idempotency keys, retries, partial uploads, battery use and network latency remain unmeasured. Server-side deduplication on byte-identical retries can be tested without a device.
- Locked-iPhone scheduling is an app-side question. It is excluded from the server acceptance run. See [device validation](auday-validation.md) for a separate controlled trial.

## Live transcription API

- **One live spot check.** An image built from the unmodified standard Dockerfile ran in an isolated, disposable Linux environment, with an existing operator key supplied to the worker only. Exactly one 7.003 s synthetic Japanese utterance went through intake, silence detection, the worker and one `gpt-transcribe` request, and was found by read-only transcript search. That request succeeded, the in-process end-to-end time was 1.95 s, and the normalized character error rate was 0 (ignoring punctuation and whitespace, and treating 三 and 3 as equal). This shows the request shape (`model`, `file`, `response_format=json`, no language hint) and the `text` response field worked once. It is **one clean synthetic utterance, not an accuracy benchmark.**
- Still unverified against the live service: noisy, quiet or long audio, other formats and sample rates, the `usage` fields and actual billing, error-code handling (`insufficient_quota` treated as permanent), account and platform limits, and any other model you configure. Offline tests check these paths only against a mocked transport.
- The default model is `gpt-transcribe`. Its documentation describes a plural `languages` array rather than the legacy singular `language` field. The multipart encoding of that array has not been verified, so Agentch sends **no language hint** to `gpt-transcribe` and relies on automatic detection.
- Automatic retries happen only for failures before the request was sent and for explicit retryable rejections (429 except quota exhaustion, 408, 503). Whether the provider bills for a request that ended in a read timeout or a 500/502/504 response is unknown, so those jobs fail and need a manual retry by an admin.
- Segment-level timestamps are not requested. Each chunk becomes a single segment, so citations are only as precise as the chunk boundaries.
- Billing units, rate limits and per-file size and duration limits for your account were not measured. The default energy detector uses a maximum of 10 minutes per chunk of 16 kHz mono WAV (about 19 MB). The quiet-preserving mode caps chunks at 5 minutes.

## Silence detection

- The [generated worker replay](worker-restart-benchmark.md) compares the default energy detector with `AGENTCH_VAD_MODE=preserve`. In the 18-hour single-file example the latter preserved all 108 quiet tone intervals, while the default missed all 108. The separate [Japanese replay](japanese-review-benchmark.md) also retained 108 quiet utterances. Retention proves that samples reached the fake provider, not that they were intelligible. Wind, clothing rustle, music, distance and device gain still need real measurements.
- Splitting very long continuous speech at fixed lengths can cut a word at a chunk boundary.

## Diarization

- **Default: no diarizer.** With the default configuration, every speaker is `unknown` and `diarization_status` is `not_attempted`.
- **Optional local `sherpa-onnx` diarizer: offline tests.** The automated tests replace the `sherpa_onnx` module with an in-process stand-in that mirrors the official offline Python API and returns generated speaker turns.
- **Manual checks with the real package.** The adapter ran with the real `sherpa-onnx==1.13.7` and operator-provided models on an Apple Silicon Mac (local CPU, one thread). The input was 16.090 s of two fictional text-to-speech voices separated by 2 s of silence. Preset single-speaker spans got `A` and `B`, and one span covering the whole mixed input stayed `unknown`. It took about 0.96 s including model loading, with a process peak of about 247 MiB. A worker smoke with the same input and a fake transcription provider also produced A/B when the audio became two chunks, and unknown when the audio became one mixed chunk. With the fixture repeated to 300 s, inference completed but the second preset span stayed unknown. These are limited synthetic spot checks, not an accuracy benchmark or verification on a wearable, real conversations or a target Linux host.
- **Docker Compose packaging (opt-in overlay).** CI (`compose-smoke`) checks the rendered configuration, builds the optional `diarization` image, inspects the created (not started) worker's read-only single-file mounts, imports `sherpa_onnx` as uid 10001 without network, and checks fail-closed start-up for missing variables, missing, non-`.onnx` and unreadable files. It never loads a model: the placeholder files are not valid ONNX and are rejected before sherpa-onnx sees them. **Not verified:** loading real models and running inference inside the container (a separate manual opt-in run with published, matching model files), memory and time on the target Linux host, `aarch64` hosts (CI is `x86_64`), and that two different host paths are actually given (Compose cannot enforce distinct or absolute paths).
- A targeted [Linux real-model smoke](diarization-model-smoke.md) exercises the container with synthetic tones; see that page for run evidence and limitations.
- **Worker and pilot have different limits.** The optional worker diarizer labels recordings of at most 300 s. The read-only [operator pilot](voice-reference-pilot.md) checks selected windows of longer recordings locally, without attaching names or writing speaker labels. It does not produce a recording-wide diarization or split text by speaker.
- **No text-aligned split.** A segment is labelled only when exactly one detected speaker intersects it and covers at least 60 % of it. Any second speaker in it, even a brief interjection, leaves it `unknown`. Because transcription often returns one segment per chunk, many multi-speaker chunks stay `unknown`.
- Anonymous clusters are scoped to the recording. A cloud hint has an even narrower scope of one request. Matching letters alone do not identify a person.
- Stable A/B labelling, renaming and resetting through the worker were tested with deterministic fake diarizers.
- An admin can [link confirmed people](confirmed-people.md) across recordings. A voice candidate never confirms an identity or sets the owner. The [short comparison](speaker-screen.md) and [long replay](japanese-review-benchmark.md) separate false IDs from misses. In the four-example 18-hour replay 324 of 432 clean enrolled turns were missed. No wrong suggestion appeared in 540 other or overlapping turns. The same ten lines repeat throughout the file.
- An explicit per-recording owner marker is independent of a name or voice. Without it, a first-person statement alone cannot establish a personal task. Unmarked playback and multiple speakers in one transcript segment can still defeat attribution.

## Agents and MCP

- The stdio MCP server implements tools only. [Eight scripted journeys](requirements-v0.2.md#agent-user-journeys-fr-053--agent-02) check the shape of calls and their citations. The [short answer tool](api.md#short-japanese-answers) accepts a limited set of Japanese questions, checks source timing and revisions, and reports missing context. These checks measure the supplied reader, not arbitrary model behavior.
- **Agent grounding spot checks (FR-05.3 / AGENT-02).** One Claude Code Opus 5.5 run on eight synthetic questions met the predeclared criteria on six. It mixed an unknown-time hit into a date-constrained answer and answered “no” about task ownership even though the relation was unknown. MCP initialization and tool descriptions now separate recording dates from spoken dates and receipt, and require abstention when the owner relation is unknown. Candidate review and current versus original evidence are also distinguished. `tests/test_mcp.py` checks delivery of this guidance to clients.
- A fresh run on those questions corrected both targeted errors, and a separate two-question synthetic holdout passed both targeted checks. The repeated run still made an ancillary meeting-room inference across recordings without a verified link. All full citation refs it returned resolved to their indicated source or revision. These are single runs through a read-only stdio MCP adapter with an in-process synthetic archive and no built-in tools; not population accuracy, a benchmark, or proof of safe answers on real recordings.
- The real-client spot checks ignored one planted instruction; they do not establish general prompt-injection resistance. That depends on the consuming agent.
- The operator reports Dot search and hourly retrieval without a Mac. Direct Duet access, use of these saved briefs by a hosted client, end-to-end latency and actual delivery remain unverified. The [connector checks](operations.md#checking-an-upgrade) use an isolated reader and local mock receipts. No external notifications were sent.

## Japanese text processing

### Checking an overview on a busy day

Run `AGENTCH_RECALL_BENCHMARK=all python -m pytest -qs tests/test_day_brief.py -k comparison`.
The 52 eligible segments include 44 early morning remarks. Four later facts of interest are
the shopping plan, budget decision, reported purchase and document submission. Exclude
both an undated and a previous-day recording. TestClient on macOS arm64 with Python 3.12.13,
30 rounds after warm-up, limit 40. A read includes a version check. A search scans text.
The saved path includes local MCP request handling. No network or model response is timed.

| Read strategy | Reads | Searches | Missing / 4 | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Timeline first page | 1 | 1 | 4 | 2.77 | 3.08 |
| Timeline both pages | 2 | 2 | 0 | 5.25 | 6.98 |
| Fresh brief | 1 | 1 | 0 | 3.06 | 3.34 |
| Validate saved brief | 1 | 0 | 0 | 2.26 | 2.64 |

This is a fixture for checking time coverage. It cannot predict which details matter to a user.
The brief omits 12 segments and always needs a fresh text search for a specific question here.

### Eight quotes across eighteen active hours

Run `AGENTCH_RECALL_BENCHMARK=all python -m pytest -qs tests/test_day_activity.py -k first_eight`.
To reproduce the old selection, use the same test file with the source at `aac1a9f`.
The two coverage assertions fail on that version after printing the measurements.
One synthetic quote per hour from 05:00 to 22:00 JST includes six activity reports
deliberately placed between the old evenly spaced choices. Among them are a shopping
plan, a failed attempt and a later purchase. One other quote explicitly refers to
video playback. Each row measures 30 local MCP answers after warm-up with the
same TestClient setup as above. The saved path includes its version check.

| Selection | Reads | Searches | Missing / 6 | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Even spacing, fresh | 1 | 1 | 6 | 2.54 | 2.77 |
| Prioritize activities, fresh | 1 | 1 | 0 | 2.57 | 2.78 |
| Even spacing, saved | 1 | 0 | 6 | 2.02 | 2.20 |
| Prioritize activities, saved | 1 | 0 | 0 | 2.09 | 2.28 |

Both answers omit ten quotes. This is a counterexample to even spacing, not a
general recall rate. Unmarked playback, indirect wording and more reports than
available slots can still obscure events. Use the returned `more` request or a
topic search for detail. To revert the selection, roll the reader and API back
together and revalidate any stored briefs. The timeline data does not change.

### Following a shopping plan across recordings

Run `AGENTCH_RECALL_BENCHMARK=all python -m pytest -qs tests/test_purchase_follow_up.py -k before_and_after`.
For the baseline copy that test file alone to a disposable checkout of `6a9666e` and use
`AGENTCH_RECALL_BENCHMARK=legacy`. A single MCP call searches for `ソラマード 牛乳 買いに行く`.
The required excerpts are the plan, the sold-out report and a purchase at a different shop.
The short unidentified “bought it” remark is a separate lead, never a required answer.
The previous day and unknown dates stay excluded. Each column uses the same local TestClient,
30 rounds after warm-up, macOS arm64 and Python 3.12.13.

| Strategy | Reads | Searches | Missing / 3 | Unspecified leads | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior live | 1 | 1 | 2 | 0 | 2.14 | 2.49 |
| Prior saved | 1 | 0 | 2 | 0 | 1.96 | 2.45 |
| New live | 1 | 1 | 0 | 1 | 2.31 | 2.89 |
| New saved | 1 | 0 | 0 | 1 | 2.13 | 2.79 |

Search counts here are HTTP searches. A live search for a possible shopping plan makes an
additional database pass for mentions within that day to handle overlapping recordings.
The saved case filters a complete in-memory brief after one remote version check.
No network or model latency is included.

### Looking up a single recording or personal task

Run `AGENTCH_READ_SCALE=1 python -m pytest -qs tests/test_read_scaling.py`. Each case
adds 20,000 unrelated recordings and 20,000 dismissed tasks, then reads one item by
id. The point query runs inside the same date or owner and evidence gates as a page.
Before the change (`6a01b94`), an optional id expressed as an OR prevented a direct
lookup. The comparison uses a warmed TestClient, 30 requests per case on macOS arm64,
Python 3.12.13. All requests returned the expected item in a single read.

| Read | SQLite progress callbacks before → after | Median ms before → after | p95 ms before → after |
| --- | ---: | ---: | ---: |
| `/v1/recall?recording_id=…` | 3,801 → 0 | 4.29 → 2.01 | 4.84 → 3.28 |
| `/v1/tasks/mine?task_id=…` | 803 → 3 | 2.66 → 2.07 | 3.89 → 2.62 |

The counter samples the specific SQL lookup every 100 SQLite VM instructions, so zero
means fewer than 100. Timings cover the full local read. Neither figure measures
unfiltered lists, real network traffic, a notification delivery or an assistant response.
CI checks that the work stays bounded with 5,000 extra rows of each kind, without
requiring a particular wall-clock time.

### Rendering a short Japanese answer

The `answer` case of `AGENTCH_RECALL_BENCHMARK=all python -m pytest -qs tests/test_recall_comparison.py`
measures the in-process answer composer on the same three questions and eleven quotations
as the retrieval comparison below. It includes formatting and source checks. The daily
brief was already saved and complete. The two follow-ups specify the day and a topic.
Each strategy ran 30 times after one warm-up on macOS arm64 with Python 3.12.13.

| Method on the same build | Reads | Searches | Missing / 11 | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original request sequence | 8 | 2 | 2 | 16.95 | 18.00 |
| Daily recall, no saved overview | 3 | 3 | 0 | 6.37 | 6.77 |
| Validated in-memory excerpts | 3 | 0 | 0 | 5.68 | 6.57 |
| Japanese answers with validated excerpts | 3 | 0 | 0 | 6.06 | 7.16 |

As a control, putting the same test file on a clean export of `40629be` and setting
`AGENTCH_RECALL_BENCHMARK=legacy` yielded 8 reads, 2 searches, 2/11 missing, median
16.23 ms and p95 17.79 ms. These are full three-question sample times with TestClient.
They exclude process startup,
transport, remote assistants and model latency. Timing is descriptive only. The separate
`tests/test_japanese_answers.py` checks speaker attribution, overnight recordings, open
promises, omissions, bad evidence and server restoration.

### Finding later reports in a busy topic

Run `AGENTCH_HIGHLIGHT_BENCHMARK=all python -m pytest -qs tests/test_topic_highlights.py -k compare_short`.
For the control, copy that test file to a clean export of `a993e92` and use `legacy` in place of
`all`. The question is `今日ソラマードで牛乳買った？`. The three required quotes are a plan, a
failed attempt and a later report naming milk. An unspecified remark counts as none of them.
Both versions answer with at most eight quotes. The same TestClient setup and 30 measured
rounds as above include MCP serialization. Each round makes one read. The 16-hit case validates
a complete saved brief. The 46-hit case needs one search because the saved brief omits quotes.

| Hits | Selection | Searches | Missing / 3 | Median ms | p95 ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | First eight | 0 | 2 | 2.32 | 3.11 |
| 16 | Highlights | 0 | 0 | 2.33 | 2.93 |
| 46 | First eight | 1 | 2 | 3.56 | 3.80 |
| 46 | Highlights | 1 | 0 | 3.40 | 3.82 |

The gain here is coverage in one read. Timing differences are too small to claim a speedup.
The selection can still omit intermediate decisions. Follow `more` to review all matching sources.

### Speakers across a single recording

Run `AGENTCH_CONVERSATION_BENCHMARK=all python -m pytest -qs tests/test_conversation_brief.py -k compare_first`.
To check the previous version, copy this test and `tests/conversation_fixture.py` to their
same paths on a clean export of `6178568` and set the variable to `legacy`. The synthetic
recording has 28 Japanese turns. Two of the three labeled speakers join after turn 24.
The five target quotes are the opening, an alternative, a constraint, the decision and
the closing. Each MCP answer shows at most eight quotes. Measurements use the same local
TestClient and 30 measured rounds after one warm-up as above.

| Selection | Reads | Searches | Missing / 5 | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| First eight | 1 | 0 | 4 | 2.22 | 2.46 |
| Conversation sample | 1 | 0 | 0 | 2.33 | 2.98 |

The sample reads the recording's turns, so a longer recording may cost more than fetching
its first page. The speaker labels here came from a test double. These numbers measure
selection, not speaker recognition. Tests also clear one label, purge the synthetic audio at
ten days and check the surviving evidence IDs. Another case selects eight out of 100,000
unlabeled turns without treating them as one person.

### Near-term promises behind older suggestions

Run `AGENTCH_PRIORITY_BENCHMARK=current python -m pytest -qs tests/test_task_priorities.py -k one_request`.
To reproduce the old answer, run the same case on a clean export of `1059b42` with
this test file copied in and set the variable to `legacy`. The fixture has 12
unreviewed suggestions followed by six accepted owner promises. Count the three
due today, tomorrow or yesterday in the first eight displayed results. Each method
uses one HTTP read through TestClient on macOS arm64, Python 3.12.13, with one
warm-up and 30 samples. Both select from the same synthetic text.

| Selection | Reads | Missing / 3 | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| First eight IDs | 1 | 3 | 2.53 | 3.11 |
| Priority sample | 1 | 0 | 2.70 | 4.16 |

The priority sample scans eligible rows. A large backlog can take longer than a
single ordinary page. These timings exclude network and model latency.

### Other search and task limits

- `/v1/search` uses NFKC-normalized substrings. It has no morphological analysis, kana/kanji equivalence or synonym handling. Results default to time order. The opt-in literal ranking (`order=relevance`) uses phrase, term window and match share. Its small labeled fixture deliberately disadvantages time order. The separate [daily recall API](api.md#daily-recall) adds limited kana and purchase variants. Neither test measures real-world semantic accuracy.
- Run `AGENTCH_RECALL_BENCHMARK=all python -m pytest -qs tests/test_recall_comparison.py`. Three scripted questions cover a day, a plan followed by a purchase in a later recording and a one-kana store error. Four recordings on that day plus two distractors, 11 required quotations across questions. Each sample measures all three questions through in-process TestClient on macOS arm64 with Python 3.12, excluding setup and one warm-up, 30 samples. The old plan lists recordings then reads their segments, or searches literally then fetches neighbors. On `40629be` it made 8 reads (2 searches), missed 2/11, median 16.64 ms, p95 21.48 ms. Daily recall made 3 reads (3 searches), missed 0/11, median 6.23 ms, p95 6.71 ms. With the overview previously saved, 1 validation plus 2 searches missed 0/11, median 5.95 ms, p95 7.41 ms. These selected regression cases measure required quote recall. They do not measure irrelevant hits, model answers, network latency or a live assistant.
- Task extraction uses fixed Japanese and English patterns. It will miss many phrasings and will produce some false positives. Year inference for dates like "12月15日" is a heuristic, and its basis is reported.

## Compressed audio and original offsets

Run `python -m pytest -q tests/test_compressed_timeline.py` on POSIX with FFmpeg
including AAC and libopus encoders. The tests generate nine seconds of synthetic
tones with peaks at 2–3 and 6–7 seconds, separated by silence over faint noise.
The second tone is about −43 dBFS RMS. The recording starts four seconds before
midnight in Japan and arrives at noon the next day. A fake provider supplies the
words. These checks exercise decoding and citation offsets, not recognition.

- The general multipart route accepts AAC in M4A (44.1 kHz stereo), ADTS AAC and
  Ogg Opus (48 kHz mono). Both energy and preserve modes retain the quieter tone
  on the second day. After an identical retry there are no extra transcription
  calls. After the ten-day purge both citations still resolve without audio.
- A ZIP containing an encoded M4A uses only an explicit timestamp mapping.
  Re-import cannot change the clock. A date-like filename alone leaves it unknown.
  The native asynchronous WAV route rejects compressed bytes, even under a WAV
  filename. A header-only M4A on general intake is a receipt followed by a decode
  failure, with no provider request.
- On macOS with FFmpeg 9.0.2, preserve mode kept an extra 474 ms at the end
  of the ADTS sample. The last partial frame and its 450 ms guard are deliberate.
  A decoder or encoder can change padding. Count calls before and after a retry,
  independently of the number of tone bursts.

## Not covered by automated tests

- CI builds images, runs the [Compose smoke](operations.md#ci-compose-smoke-test) on synthetic data and exercises [archive upgrades](operations.md#ci-archive-upgrade-smoke). It does not confirm the version, volume settings, scheduler or service health on a particular VPS.
- Concurrent multi-worker operation, beyond the lease and duplicate-chunk guards in the code.
- Real-world Watch input quality, production concurrency and resource use are still unverified. The bounded worker was separately measured on generated 12- and 18-hour files using a fake provider; this does not establish actual Auday recording length or quality.
- The ffmpeg `-protocol_whitelist` / `-format_whitelist` options with real ffmpeg on every accepted container. This is input restriction, not a verified hardening of ffmpeg itself.
