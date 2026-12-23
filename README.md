# Agentch

**English** · [日本語](README.ja.md)

A self-hosted, AI-agent-first conversation archive for wearable audio.

Agentch receives audio from a wearable (or a manual upload), drops long silences while keeping soft speech, transcribes the speech, and keeps searchable text after the audio itself expires. It has **no web UI and no playback**. Agents use a read-only HTTP API or an MCP server.

> **Status: v0.1, early development.** The operator reports automatic Watch-to-iPhone sync, transcription and date lookup for recordings that reached Agentch, and hourly retrieval and search by Dot without a Mac. These observations do not establish which build is running on the VPS. Use of the new saved briefs by Dot, direct access from Duet and live notification delivery remain unverified. See [rollout checks](docs/operations.md#checking-an-upgrade), [validation gaps](docs/validation-gaps.md) and the [v0.2 acceptance matrix](docs/requirements-v0.2.md).

For a first answer with sources, see [Japanese questions](#short-answers-with-sources). On the API host, `agentch ask` reads one question from standard input. Connectors can use the same read-only MCP tool. The [hourly handoff](docs/operations.md#private-briefs-across-restarts) runs separately from the question.

## What v0.1 does

- **Intake**: an authenticated multipart `POST /v1/audio/transcriptions` endpoint, shaped like OpenAI's transcription API, serves as a *candidate* adapter for Auday. Manual uploads use the same endpoint with `source=manual`. Intake is idempotent: an `Idempotency-Key` header, or identical bytes, map to one recording.
- **Persistent jobs**: transcription jobs live in SQLite and survive restarts. Retries are bounded, use exponential backoff and never re-send chunks that already succeeded.
- **Silence clipping**: ffmpeg decodes the audio, and an energy detector biased toward keeping quiet speech finds speech regions. Only speech chunks go to the provider. Every timestamp refers to the original recording.
- **Transcription**: the local quick start and tests use a deterministic fake provider. An OpenAI provider reads your existing `OPENAI_API_KEY` in the worker process only. Usage is **metered, not capped**.
- **Retention**: tracked audio (the original and its derivatives) expires 10 days after a trusted, manually supplied recording end, never later than receipt + 10 days. Without a trusted end it expires 10 days after the earlier of a trusted recording start and server receipt, or after receipt alone when the recording time is unknown. The purge scheduler deletes due audio while it is running and catches up after a restart; there is no deletion while it is down, and no guarantee of physical (on-disk) erasure or of removal from backups. Transcripts, speaker labels, tasks and provenance remain.
- **Agent API (read scope)**: Japanese/English substring search with date and speaker filters, newest-first by default or an opt-in literal relevance order (`order=relevance`; not semantic, checked only on a small synthetic fixture with distractors; quality on real conversations is unverified), cited snippets, transcripts and task candidates. No audio URLs.
- **Speakers**: diarization is pluggable. By default no diarizer runs (`AGENTCH_DIARIZER=none`), so speakers are `unknown`. An optional local diarizer (`sherpa-onnx`, CPU only, model files you provide) labels **short recordings only (≤ 300 s)**. It labels a transcript segment only when exactly one detected speaker is in it and covers enough of it. Silence, overlapping speech and any second speaker in the segment, even a brief interjection, leave it `unknown`. Labels are anonymous, not inferred identities. Segments are not split by text, and transcription often returns one segment per chunk, so many multi-speaker chunks stay `unknown`. Long recordings are not diarized yet. See [Optional local diarizer](#optional-local-diarizer). An admin can assign speakers manually. Labels `A`, `B`, … are fixed per recording. Only an admin sets names, which can be changed and reset later, and can explicitly mark the recording owner. Names and owner identity are never guessed. An admin can also register a confirmed person once and explicitly link that person to one speaker slot in each recording. Agents can then search by that person (opt-in; the default search response is unchanged). Linking is manual. The archive stores no voiceprints. See [Confirmed people](docs/confirmed-people.md). With an opt-in setting (off by default), an admin can also record a revocable authorization to use one exact span of a linked, single-speaker segment as a future voice reference. Recording this authorization alone reads no audio and stores no vectors. See [Voice reference intents](docs/voice-reference-intents.md).
- **Task candidates**: local rule-based extraction that records the source segment, the owner label, the due date and whether the commitment was explicit or uncertain. Review state is local and has no external side effects.
- **Confirmed open todos**: `GET /v1/tasks/confirmed-open` (MCP tool `list_confirmed_open_tasks`) lists only tasks an admin accepted that are not completed, not canceled and whose source transcript evidence is still valid. Tasks with no deadline are included. A computed due date is returned only when it is trusted. Other computed dates, such as one whose year was guessed or one not revalidated after a recording-clock correction, are withheld (`date: null`). Tasks whose owner is unknown are listed with `owner_relation: "unknown"`; they must not be treated as the user's. It is read-only and sends nothing. It is available only through the Agentch read API and the stdio MCP server; it is not connected to a live Dot or Duet assistant. See [Confirmed open todos](docs/api.md#confirmed-open-todos).
- **Untrusted text**: transcripts are treated as data. Control and bidi characters are stripped, every response carries a content notice, and Agentch does not send stored transcripts to a separate LLM.

## Quick start (local, fake provider)

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest

export AGENTCH_DATA_DIR=./data AGENTCH_TIMEZONE=Asia/Tokyo
agentch token create --scope ingest --name my-watch   # prints the secret once
agentch token create --scope read --name my-agent
agentch token create --scope admin --name me
agentch serve &                                       # http://127.0.0.1:8080
AGENTCH_TRANSCRIPTION_PROVIDER=fake agentch worker &

export READ_TOKEN=...                                  # paste the generated read token
AGENTCH_INGEST_TOKEN=... agentch ingest ./synthetic.wav --recorded-at 2026-12-01T10:00:00+09:00
curl -H "Authorization: Bearer $READ_TOKEN" 'http://127.0.0.1:8080/v1/search?q=見積書'
```

Optional native Auday async (disabled by default): long PCM WAV uploads with `X-Auday-Async: 1` get a 202 receipt, then status polling and a token-protected result. Limit 128 MiB or 1 h, whichever comes first (16 kHz mono: the 1 h limit); FLAC is not supported in this mode. It needs a separate server-generated result-token key mounted only into the API: `docker compose -f docker-compose.yml -f docker-compose.auday-async.yml up -d`. Headerless short-clip sync behavior is unchanged. See [docs/auday-async.md](docs/auday-async.md); real-device retry/restart behavior is not yet verified.

Fallback for an Auday batch-export ZIP (one M4A per hour): `AGENTCH_INGEST_TOKEN=... agentch import-auday export.zip`. Recording times stay unknown unless you pass an authoritative `--timestamps` mapping; see [docs/operations.md](docs/operations.md#auday-batch-export-import-fallback). It is not proof of unattended or physical-device compatibility.

ffmpeg must be on `PATH` for the worker (the Docker image includes it).

### Docker

```sh
cp .env.example .env    # set AGENTCH_TRANSCRIPTION_PROVIDER etc.
docker compose up -d --build
docker compose exec api agentch token create --scope read --name my-agent
```

The API binds to `127.0.0.1:8080`. Put a TLS reverse proxy in front of it before a device sends audio over a network.

Search terms and feed cursors appear in request URLs. The built-in API and feed commands disable Uvicorn access logs. MCP and one-shot sync suppress HTTPX request logs. [Check proxy and external logs separately](docs/operations.md#request-logs).

### Using OpenAI for transcription

Set `AGENTCH_TRANSCRIPTION_PROVIDER=openai`. The model defaults to `gpt-transcribe`; set `AGENTCH_OPENAI_MODEL` to use another one. The worker reads `OPENAI_API_KEY` (or `OPENAI_API_KEY_FILE`) from **its own** environment. The API process never needs the key. Agentch does not enforce a spending cap; set limits in your provider account. See [docs/operations.md](docs/operations.md).

Keep `gpt-transcribe` for transcription. The experimental `gpt-4o-transcribe-diarize` mode gives anonymous hints within a single chunk. OpenAI [lists its shutdown on 2027-02-26](https://developers.openai.com/api/docs/deprecations). Do not migrate to it or treat repeated labels as one person. Use the optional local review below for suggestions. An admin confirms names and links locally. See [chunk-local hints](docs/cloud-speaker-hints.md).

### Optional local diarizer

Off by default. To enable it (local CPU inference, no cloud, no account, no token):

```sh
pip install -e '.[diarization]'        # includes pinned sherpa-onnx==1.13.7 from PyPI
export AGENTCH_DIARIZER=sherpa-onnx
export AGENTCH_DIARIZER_SEGMENTATION_MODEL=/abs/path/segmentation.onnx   # pyannote segmentation model
export AGENTCH_DIARIZER_EMBEDDING_MODEL=/abs/path/embedding.onnx         # speaker-embedding model
```

Agentch never downloads model files. Obtain them yourself and check their licenses. A missing package, wrong version or unreadable model makes the worker refuse to start before it claims any job. The diarizer runs after transcription. If it fails, the transcript is kept with `unknown` speakers and `diarization_status=failed`, and the provider is not called again. Recordings longer than `AGENTCH_DIARIZER_MAX_AUDIO_SECONDS` (default and maximum 300) are skipped (`not_attempted`) before any extra decode. Labels are anonymous and per recording. No speaker embedding or identity is stored. See [docs/operations.md](docs/operations.md#optional-local-diarizer) and [what is not verified](docs/validation-gaps.md#diarization).

With Docker Compose, the default images stay without `sherpa-onnx`. Opt in for the worker only with the overlay, which builds the `diarization` Dockerfile target and mounts exactly two model files read-only (no directories, no download):

```sh
export AGENTCH_DIARIZER_SEGMENTATION_MODEL_HOST_FILE=/abs/path/outside/repo/segmentation.onnx
export AGENTCH_DIARIZER_EMBEDDING_MODEL_HOST_FILE=/abs/path/outside/repo/embedding.onnx
docker compose -f docker-compose.yml -f docker-compose.diarization.yml up -d --build worker
```

Both paths are required, must be distinct absolute paths, and the files must be readable by uid 10001. To roll back, run `docker compose -f docker-compose.yml up -d --build --force-recreate worker` (never `down -v`; data and volumes are kept). See [Diarization with Docker Compose](docs/operations.md#diarization-with-docker-compose-opt-in).

### Optional transcription dictionary

The [dictionary guide](docs/auday-dictionary.md) describes an opt-in, field-shape-only
Auday intake diagnostic and the independent worker vocabulary file for `gpt-transcribe`.
Automatic Auday dictionary import remains unverified. Enable the diagnostic only temporarily,
and use explicitly authorized vocabulary; hints are not proof of speech.

### Checking speaker suggestions offline

An [operator pilot](docs/voice-reference-pilot.md) can keep encrypted voice references in a separate store with explicit consent. The [synthetic Japanese evaluation](docs/speaker-screen.md) tests a stricter rule for automatically selected spans. It withholds a suggestion on detected overlap or noise, a close tie, or a weaker match than the person's own examples have with each other. This also misses genuine speakers. A candidate requires human confirmation and cannot set a name, a task owner or a notification.

For generated fixtures, run [`voice-reference-pilot review-recording`](docs/voice-reference-pilot.md#6c-review-a-later-recording-without-choosing-a-speaker-or-time-range) after enrolling two recordings of the same synthetic person. The command checks a later recording in windows of up to 15 s, including unlabelled segments of long recordings. It returns the exact original offsets and a provisional person ID when available. It never repeats transcription. Stop running the command and revoke test consent to remove the examples. Real conversations remain unverified.

In a [comparison of two to five examples](docs/speaker-screen.md#changing-the-number-of-confirmed-examples), four gave the most correct suggestions for two distinct synthetic voices (8 of 12). All 12 utterances from two similar voices remained unknown at every count. On the [one-hour recording](docs/japanese-review-benchmark.md#additional-examples-on-the-same-timeline), increasing the count from two to four left 18 of 24 clean utterances unmatched in both trials. These results do not establish how many examples to collect from a real person.

Before enrolling, check [witness compatibility](docs/voice-reference-revocation-witness.md#compatibility-and-recovery). The first new enrollment or individual stop extends the file. Older versions cannot open it. A separate record prevents reusing one grant for a different reference after restoring the store.

Use [`voice-reference-pilot purge-references`](docs/voice-reference-pilot.md#7b-remove-expired-or-ended-references) to count references past the audio or consent deadline. Add `--include-ended` to check corrections and erasures. Only `--apply` records individual stops and deletes encrypted references. This is a manual step.

### Speech-preserving VAD mode (opt-in, experimental)

By default the worker uses the energy VAD, and that behavior is unchanged. Set `AGENTCH_VAD_MODE=preserve` in `.env` and recreate the worker (`docker compose up -d --force-recreate worker`) to switch on a recall-first profile. In this mode the worker avoids classifying noise as non-speech and retains potentially relevant sound, including noise and hum. It removes only the inside of near-silent stretches (≤ -65 dBFS for at least 1 s) and keeps 450 ms on each side that borders sound. A final partial frame is always kept. Within each retained region, provider chunks are contiguous and do not overlap. They are at most 5 minutes long (300000 ms by default in this mode). You can set a shorter length such as `AGENTCH_VAD_MAX_CHUNK_MS=60000` or `30000`; values above 300000 are rejected. Changing the setting affects only recordings analysed afterwards; registered chunks keep their original boundaries, and completed chunks are not sent again. In steady background noise little or nothing is removed, so expect provider audio close to the recording length. The 5-minute default rests on a small synthetic check (two 5-minute clips, identical PCM in each arm, `gpt-transcribe` as one 5-minute request vs five 60 s requests): character errors were 23/100 vs 65/100 for steady noise and 39/100 vs 68/100 for bursty noise. It is a rationale, not a general accuracy guarantee. Timestamps stay relative to the original recording.

Notes:
- This mode does **not** guarantee that every word gets transcribed. It only lowers the risk of quiet speech being dropped before transcription. The provider may still return empty text for noisy or quiet chunks.
- Shorter chunks mean more provider requests, each with its own overhead and latency. Noise is sent and billed too, so expect more audio to be sent than with the default.
- In this mode, `speech_ms` (the "kept" figure) means *retained* ms, which includes noise. It is not measured speech.
- Switching modes affects new preprocessing only. An unfinished pass-1 checkpoint from the other mode is discarded and analysed again. Recordings whose chunks are already registered are never re-chunked or retranscribed.

### Checking long recordings and restarts

The [offline benchmark](docs/worker-restart-benchmark.md) uses 1, 12 or 18 hours of generated tones and a fake provider. For the 18 h input, `AGENTCH_VAD_MODE=preserve` kept all 108 quiet test tones. The default energy mode missed all 108. These measurements exclude the Watch, real speech, the network and cloud inference.

After a restart during WAV writing, the worker reuses the analysis and rewrites the interrupted file from the start. It skips chunks whose results have been saved and holds uncertain requests for operator review.

A separate [Japanese speech test](docs/japanese-review-benchmark.md) runs local speaker matching on repeated synthetic phrases. After a restart, the 18 h review recomputed one page of eight intervals and delivered all 1,080 once. The models missed the enrolled voice in 324 of 432 clean intervals. These repeated samples cannot predict accuracy on real conversations.

### MCP

```sh
AGENTCH_API_URL=http://127.0.0.1:8080 AGENTCH_READ_TOKEN=... agentch mcp
```

This starts a stdio MCP server with read-only tools for search, recording and transcript retrieval, task candidates, confirmed open todos and deadline follow-ups. See the [MCP tool list](docs/api.md#mcp-agentch-mcp).

### Short answers with sources

The read-only MCP tool [`answer_question`](docs/api.md#short-japanese-answers) answers in Japanese with up to eight quotes. Numbers in the answer refer to the corresponding entries in `sources`. Each source includes the recording start, speech window, citation ID and any correction reference. It makes no automatic claim about actions or identity.

The source gives the basis of the recording clock (`time_basis`). The time window covers the transcription chunk (`time_precision: "chunk"`). If a saved quote's offsets or correction reference disagree with its source, the reader fetches the evidence again. If the service itself returns inconsistent evidence, the reader withholds the answer.

| Question | Tool arguments |
| --- | --- |
| What happened today? | `{"question":"今日何をした？"}` |
| Who said what in yesterday's conversation about the budget? | `{"question":"あの会話で誰が何を言った？","day":"昨日","topic":"予算"}` |
| What has the recording owner promised to do? | `{"question":"自分がやることは？"}` |

You can also ask “昨日の予算の話で誰が何を言った？” in one line. The reader looks for “予算” on yesterday's Japan date. “昨日の会議で誰が何を言った？” alone does not identify which meeting you mean. Add a topic or a recording ID.

To ask about one recording, pass its `recording_id`. The answer samples across speaker labels and includes later turns, such as changes to an earlier plan (`view=conversation`). Add a day to restrict the sample to that date. Unlabeled speech stays unattributed. The tool will not guess a conversation from insufficient context.

For a topic it samples early and later matches from the whole day (`view=highlights`). When either sample omits results, `more` starts at the beginning of the matching timeline. Use `get_segment_context` to check truncated quotes. It supports fixed questions and search terms without calling a language model to interpret arbitrary questions.

To try the same questions privately on the API host, set `AGENTCH_READ_TOKEN` and run [`agentch ask`](docs/operations.md#asking-on-the-api-host). Type a Japanese question or one of the JSON examples above on standard input. The command reads only from `127.0.0.1`. The output contains sensitive transcript text and source IDs. Keep the terminal and any output files private.

### Looking up a day or a conversation

For a closer look at the day's activity, call `recall_day` with `{"day":"今日","view":"brief"}`. The result draws quotes from across the day and includes a count of omitted segments (`omitted_segments`). If any are missing, leave out `view` and search for the topic or read the full timeline. A speaker's statement alone does not establish who took the action.

When there are more active hours than the first eight quotes can cover, the answer favors the earliest and latest active hours and mentions of activities such as purchases, decisions and cancellations. It gives lower priority to quotes with playback cues. [The selection rules](docs/api.md#daily-recall) also apply to saved briefs. The reader requests a new brief from the API if the saved one used the previous rules.

For a question such as `ソラマートで牛乳買った？`, the search can also surface later remarks that omit the shop. A later quote naming milk (`later_item`) is stronger evidence than “I bought it” without an item (`later_unspecified`). Check both the speaker and the full quote. Neither establishes where someone shopped.

Use the read-only MCP tool `recall_day` or [`GET /v1/recall`](docs/api.md#daily-recall). Set `day` to `今日`, `昨日` or a date such as `2026-12-01` in Japan time. For a particular conversation, pass its `recording_id`. Add `q` to find a topic. Similar kana spellings, related purchase expressions and neighboring quotes are leads. Check who spoke and distinguish a plan from a purchase or a failed attempt. Cite the recording start, speech window, segment reference and any correction reference. A segment crossing midnight has no definite day. Receipt time never supplies a missing recording time.

The MCP server keeps up to seven overview pages in memory and validates the saved `version` before reuse. If the evidence is insufficient, it searches the current text. Use `get_segment_context` for omitted details.

To reuse today's and yesterday's briefs after a restart, run `sync-once --refresh-summaries` with a private reader directory, then start `agentch mcp --summary-dir` with its `summaries` subdirectory. The optional [local handoff](docs/operations.md#private-briefs-across-restarts) stores sensitive plaintext excerpts. It still requires an online version check for each use. Live Dot and Duet connections have not been tested here.

With that directory, the client records version IDs superseded by edits or erasures during sync. After a whole transcript is erased, the client also blocks previously unseen versions of the same recording. Answers, searches, transcript reads and task lists withhold a page that quotes any such version. After a [server restore](docs/operations.md#restoring-a-server-with-a-surviving-reader) reconcile any edits or erasures the reader may have missed and check task cancellations.

The client also [checks individual quotes](docs/operations.md#checking-edits-in-a-restored-feed) against observed edits and erasures. If the recording version changes after a clock correction or a revised quote has the same revision number on a different version, sync again before using the affected answer.

After you enable summaries or reminder previews, keep using the same reader directory. A plain `sync-once` also checks existing task history and drops saved days that quote withdrawn evidence. It does not fetch new briefs or run a preview. If it reports `history=failed`, [check the local files and task history](docs/operations.md#checking-task-history) before resuming.

### What do I need to do?

Use [`GET /v1/tasks/mine`](docs/api.md#personal-promises) or `list_my_tasks`. Only explicit promises from a speaker marked as the recording owner qualify. Show accepted promises (`confirmed`) separately from unreviewed candidates (`needs_review`). Each has a citation.

For “自分がやることは？” the first answer considers the entire open list. It shows up to eight entries, accepted promises first. Within each group, trusted deadlines for today and tomorrow in Japan come first, followed by overdue, later and undated items. For the complete list, use `list_my_tasks` without a view and follow `next_after_id`.

Playback or reported speech can exclude a whole segment. The check also uses the immediately preceding and following segments in the same recording when the gap between chunks is at most 10 seconds. This can hide a genuine promise or miss an unmarked quote. The read itself never sends a notification.

### Hourly reads

The optional [private reader](docs/transcript-feed.md) saves full transcripts and its position together. It rechecks edits and deletions even when there are no new completions. Raw Watch marks are unavailable. Scheduling and notifications belong to the connector. Protect the local plaintext copies.

Run [`agentch sync-once`](docs/operations.md#one-shot-sync-check) on the loopback host to check for new completions, upload shortfalls, work in progress, processing failures and sync failures. Supply an expected count only when known. Use [`intake_status`](docs/api.md#intake-status) in MCP to check receipts and processing separately.

With [`--preview-reminders`](docs/operations.md#local-reminder-rehearsal), the same command checks accepted owner promises due today or tomorrow in Japan time against current evidence. A local mock recipient counts duplicates. Nothing is sent.

`--refresh-summaries` and `--preview-reminders` keep the same private task counters. If a server restore appears to have lost a completion or cancellation, task reads using that directory and reminder previews are held. Keep the counters and follow the [restore instructions](docs/operations.md#checking-task-history). Unobserved changes and loss of both copies cannot be detected.

A date such as `2027年1月9日` retains the stated year. In “今日の会議の資料を明日までに送ります”, the deadline is tomorrow. When the year is inferred or dates compete, check the quote before treating a date as a deadline.

## Documentation

- [docs/architecture.md](docs/architecture.md): components, data model, pipeline and design decisions
- [docs/api.md](docs/api.md): HTTP endpoints, scopes and the Auday candidate adapter
- [Transcript feed](docs/transcript-feed.md): opt-in, loopback-only delivery of new transcripts and recording metadata
- [docs/security.md](docs/security.md): threat model, secrets, data paths and untrusted transcripts
- [docs/operations.md](docs/operations.md): configuration, tokens, retention and usage metering
- [docs/validation-gaps.md](docs/validation-gaps.md): what has **not** been verified

## Prior art

Boswell, Omi and Auday informed the problem framing (wearable capture, conversation memory, phone/watch upload). Agentch contains no code from those projects and makes no claim of compatibility with their hardware or software beyond what [docs/validation-gaps.md](docs/validation-gaps.md) states.

## License

Apache License 2.0. See [LICENSE](LICENSE).
