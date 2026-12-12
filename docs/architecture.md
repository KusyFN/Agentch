# Architecture

## Components

```
device / manual upload
        │  multipart POST /v1/audio/transcriptions   (ingest token)
        ▼
┌──────────────┐   SQLite (WAL)   ┌──────────────────────────────┐
│  API process │◀────────────────▶│ worker process               │
│  FastAPI     │   data/audio/    │ ffmpeg → VAD → chunks →      │
│  (no secrets)│◀────────────────▶│ provider → segments → labels │
└──────────────┘                  │ → task candidates; purge     │
        ▲  read token             └──────────────────────────────┘
        │                                  │ OPENAI_API_KEY (worker only)
 agents / `agentch mcp` (stdio)            ▼
                                   transcription provider
```

| Module | Responsibility |
| --- | --- |
| `agentch/intake.py` | Streams an upload to a private temp file, hashes it, decides whether the recording time is trustworthy, applies idempotency and creates the recording, the original audio row and the job in one transaction. |
| `agentch/audio.py` | Decodes with ffmpeg, detects speech regions and plans/writes speech-only WAV chunks. |
| `agentch/worker.py` | Claims jobs, runs the pipeline, handles retries and writes results. |
| `agentch/providers.py` | `FakeTranscriptionProvider` (default for tests) and `OpenAITranscriptionProvider`. |
| `agentch/diarization.py` | The `Diarizer` protocol, stable A/B labelling, PCM normalization, diarizer result validation and conservative turn-to-segment alignment. |
| `agentch/diarizer_sherpa.py` | Optional local sherpa-onnx diarizer (off by default, short recordings only). |
| `agentch/pcm_windows.py` | Building block only, not wired into the worker or any diarizer: lazily cuts a contiguous 16 kHz mono int16 `PcmBlock` stream into overlapping half-open sample windows (default 60 s, 4 s overlap; ≤ 300 s per window, ≤ 18 h source, explicit window-count cap, overlap ≤ half a window) with one fixed buffer. Overlap is model context only, not ownership, citation or dedup; windows are provisional until the source ends cleanly, and nothing is persisted. It does not diarize, link speakers across windows or imply any quality. |
| `agentch/diarization_window_links.py` | Building block only, not wired in: a pure function that compares the diarization turns of two directly adjacent windows of the same recording (window metadata only, no PCM or text; turns already in original sample units). Within the shared interval it uses an exact integer sweep. Time counts as support only where exactly one cluster is active on each side; repeated turns of one cluster are unioned. A pair is linked only with ≥ 400 ms support covering ≥ 80 % of each cluster's activity there, reciprocal uniqueness and no simultaneous speech involving either cluster. Splits, merges, ties, short or partial evidence and silence stay unlinked. Malformed or over-limit input (> 2,000 turns or > 26 clusters per window, bad indices or ranges, mismatched scope) is rejected. The output is window-local integer cluster pairs plus support counts. It does no multi-window stitching and produces no labels, identities or task owners. |
| `agentch/task_extraction.py` | Rule-based task candidates. |
| `agentch/retention.py` | Purges audio at expiry. |
| `agentch/retention_daemon.py` | `agentch retention`: startup + periodic purge independent of API and worker. |
| `agentch/queries.py`, `agentch/api/` | Read, admin and ingest HTTP layers. |
| `agentch/mcp_server.py` | stdio MCP server that calls the read API with a read token. |

## Pipeline

1. **Intake.** The upload is streamed to `audio/incoming/*.part` (mode 0600) with a size limit while it is hashed. A transaction then checks idempotency, rejects audio whose retention window has already closed, moves the file to `audio/originals/<recording_id><ext>` and inserts the `recordings`, `audio_files` and `jobs` rows.
2. **Claim.** The worker selects a queued job whose `next_attempt_at_ms` has passed, or a running job whose lease expired after a worker crash. It increments `attempts` and `lease_generation` and sets a lease. A job that already used all its attempts is marked failed instead of being started again. If the lost worker may have had a provider request in flight (`inflight_chunk_id` is set), the job fails for admin review instead of being resent.

   Every later write by the worker first updates its job row on the condition `status = 'running' AND lease_generation = <claimed value>`, in the same transaction as any recording or chunk change. A replaced worker therefore cannot requeue, fail or finish a job that a newer claim owns; it rolls back and stops quietly. This holds for the supported single worker and for an accidental second worker.
3. **Decode and detect speech.** ffmpeg converts the audio to 16 kHz mono PCM. Frames of 30 ms are measured in dBFS, and the threshold is `clamp(p10_noise_floor + 8 dB, -60, -38)` dBFS. Pauses shorter than 1.5 s stay inside a region, blips shorter than 120 ms are dropped after merging (so fragmented soft speech survives), and 400 ms of padding is added. Each region becomes one or more contiguous chunks of at most 10 minutes.
4. **Transcribe chunks.** Each chunk is sent once. Its segments are mapped back with `original_ms = chunk.start_ms + chunk_relative_ms`, clamped to the chunk. The segments, the `transcribed` status and a usage event are written in one transaction, so a retry skips finished chunks and never pays for them twice.
5. **Finalize.** Diarization runs if a diarizer is configured, task candidates are extracted, and the speaker labels, tasks and final status are written in one transaction. Labels are never rewritten afterwards.
6. **Purge.** At `audio_expires_at_ms`, every audio file of the recording (the original, the chunks and any unregistered leftovers in its chunk directory) is deleted, and `audio_purged_at_ms` is set. Unfinished jobs fail with "audio expired before transcription completed".

### Retry policy

| Error | Handling |
| --- | --- |
| Failure before the request was sent (connect error, connect timeout, connection-pool timeout), or an explicit retryable rejection (HTTP 429 except quota exhaustion, 408, 503) | Retryable: delay = `min(base·2^(attempt-1), max) × U(0.5, 1.0)` |
| Outcome unknown after the upload started (read/write timeout, dropped connection, protocol error) and other 5xx such as 500, 502 and 504 | Permanent failure. The provider may already have processed and billed the chunk, so the job is not retried automatically. An admin checks the provider side and requeues it manually. |
| Provider HTTP 4xx, 429 `insufficient_quota`, malformed response | Permanent failure |
| ffmpeg cannot decode the file, or decoded audio exceeds `AGENTCH_MAX_AUDIO_DURATION_SECONDS` | Permanent failure before any chunk is sent to the provider |
| ffmpeg missing or timed out, unexpected exceptions | Retryable, still bounded by `max_attempts` |
| Unexpected exception raised by the provider call, or worker lost while a provider request may be in flight | Permanent failure for admin review, because the request may have been billed |
| Audio expired | Permanent failure |

An admin can requeue a failed job with `POST /v1/admin/jobs/{id}/retry` while its audio is retained and its recording is not already transcribed.

## Data model (SQLite)

| Table | Role |
| --- | --- |
| `recordings` | One row per upload: source, idempotency key, content hash, time basis, retention, status and diarization status. |
| `audio_files` | The original file and each chunk file with its expiry (always the recording's expiry) and deletion time. |
| `chunks` | Speech chunks with offsets on the original timeline and their transcription status. |
| `jobs` | The persistent job queue with attempts, backoff and lease. |
| `streaming_analysis_checkpoints` | Schema 11. At most one small row per unfinished streaming job: the verified pass-1 result (sample count, CRC-32, VAD threshold and regions) plus the original, decoder and analysis identity it belongs to. Lets a retry or restart during pass 2 skip pass 1; removed on chunk registration, job failure, purge, expiry shortening, original deletion and erasure. See [Operations](operations.md#pass-1-checkpoint-what-can-be-resumed). |
| `segments` | Transcript text, NFKC/casefolded search text, original offsets and an immutable `speaker_label`, which is NULL when the speaker is unknown. |
| `recording_speakers` | Per-recording labels with an optional admin-assigned display name. |
| `people` | Schema 17. Admin-registered confirmed people: an opaque `person_id`, one unique display name, and optional private attributes that only the admin scope can read. See [Confirmed people](confirmed-people.md). |
| `recording_speaker_people` | Schema 17. Explicit admin links from one recording slot (label + `speaker_id`) to one person. A link is never created automatically and is deleted with its slot or its person. |
| `voice_reference_intents` | Schema 18. Admin-granted, revocable authorizations to use one exact centisecond span of one linked segment as a future voice reference. A row holds ids, offsets, revisions and timestamps only. Triggers end it when its link, person, segment or audio changes. It is deleted with its person or segment. See [Voice reference intents](voice-reference-intents.md). |
| `task_candidates` | Extracted tasks with source segment, owner label, due date, commitment level and review state. |
| `usage_events` | One row per provider call: audio milliseconds, bytes, outcome and tokens. |
| `api_tokens` | SHA-256 digests of tokens, each with exactly one scope. |

## Design decisions

- **Recording time trust.** A client `recorded_at` is used only when it has an explicit UTC offset, is not more than 5 minutes in the future and is not earlier than 2015. Otherwise the source time is unknown, with the reason in `recorded_at_basis`. The receipt clock may be retained internally for sorting and retention only; it is never exposed as source time or used in date filters. Trusted start plus measured duration yields a derived end. Retention remains anchored at the earlier of trusted start and receipt until a separate end-based policy migration is verified.
- **Already-expired uploads are rejected** (HTTP 422 `recording_already_expired`) rather than stored past the policy.
- **Dedupe.** An `Idempotency-Key` match wins, and reusing the key for different bytes returns 409 Conflict. Without a key, byte-identical audio returns the existing recording.
- **Search uses `LIKE` on normalized text.** Token-based full-text search misses one- and two-character Japanese terms, so v0.1 scans with escaped `LIKE`. This is linear in the number of segments. A planned optimization is a SQLite FTS5 `trigram` index for terms of 3 or more characters, to be added once real archive sizes are measured.
- **Chunks never join separate regions.** This keeps the offset mapping a single addition. Most OpenAI transcription models return only text, so a segment spans its whole chunk. Finer timestamps need a provider that returns segment times.
- **Task extraction is rule-based.** No LLM reads transcripts, so prompt-injection text in speech cannot steer extraction or trigger actions.
- **Memory.** The production worker decodes in bounded blocks. It computes frame levels in the first pass and writes only speech WAVs in the second. A completed first pass is stored as a small validated checkpoint so an interrupted second pass does not repeat it; neither pass resumes mid-way. The default 18-hour sample cap is independent of the chunk-count and derived-byte budgets. An over-limit recording fails before any provider call; longer or denser recordings can be split by the operator. See the operating limits and synthetic benchmark in [Operations](operations.md).
- **ffmpeg input restriction.** ffmpeg runs with `-protocol_whitelist file` and a `-format_whitelist` of the audio container demuxers accepted at intake, so a stored upload cannot make it open network or playlist inputs. Its stderr is discarded and never copied into job errors or logs. These options are covered only by command-construction tests and by the optional WAV test that runs when ffmpeg is installed; they have not been checked against every supported container.
