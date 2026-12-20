# HTTP API

Every endpoint except `GET /healthz` requires `Authorization: Bearer <token>`. Each token has exactly one scope, and scopes do not overlap:

| Scope | Allowed |
| --- | --- |
| `ingest` | `POST /v1/audio/transcriptions` only. It cannot read anything back. |
| `read` | `GET /v1/recall`, `/v1/search`, `/v1/recordings…`, `/v1/people…`, `/v1/intake/status`, `/v1/tasks`, `/v1/tasks/mine`, `/v1/tasks/confirmed-open`, `/v1/tasks/progress` and `/v1/follow-ups`. It cannot write. |
| `admin` | `/v1/admin/*`. It cannot read transcripts through the agent endpoints. |

Errors use `{"detail": {"code": "...", "message": "..."}}`. 401 Unauthorized means the token is missing, unknown or revoked. 403 Forbidden (`insufficient_scope`) means the token is valid but has the wrong scope. 422 Unprocessable Entity means the input is invalid.

Interactive docs (`/docs`) are disabled. The machine-readable schema is at `/openapi.json`.

## Intake: `POST /v1/audio/transcriptions` (ingest)

This endpoint is the **Auday candidate adapter**, and manual intake uses it too. The request is `multipart/form-data` in the shape OpenAI-compatible transcription clients send.

| Field | Required | Meaning |
| --- | --- | --- |
| `file` | yes | The audio bytes. The format is detected by ffmpeg in the worker. Only the extension is kept from the filename. |
| `model` | no | Recorded as provenance (`client_model`) only. The server's configured model is always used. |
| `response_format` | no | `json` (default) or `text`. |
| `recorded_at` | no | ISO 8601 with a UTC offset (Agentch extension). Used for time and retention only if trustworthy. |
| `recorded_end_at` | no | ISO 8601 with a UTC offset (Agentch extension, schema 7). Trusted only for `source=manual`, with a trusted `recorded_at`, strictly after it, at most 48 h after it, and not later than receipt plus the `recorded_at` clock-skew allowance (`recorded_at_max_future_skew_seconds`, 300 s, tolerating a device clock slightly ahead). The raw value is kept as provenance even when untrusted. |
| `source` | no | `auday` (default) or `manual` (Agentch extension). |
| other fields | no | Ignored (for example `language`, `prompt`, `temperature`). |

Headers: `Idempotency-Key` is optional and may contain 1-200 characters of `[A-Za-z0-9._:-]`.

Response `202 Accepted` (for both `response_format` values):

```json
{"object": "agentch.transcription_job",
 "agentch": {"recording_id": "rec_…", "job_id": "job_…", "status": "queued", "duplicate": false,
             "status_url": "/v1/recordings/rec_…", "note": "Accepted for asynchronous transcription. …"}}
```

Transcription is asynchronous. The response is intentionally **not** a transcription result: it has no `text` field, so a client cannot mistake an accepted upload for a finished, empty transcript. A duplicate upload also returns 202, and its `status` shows the recording's current state. To get the result, poll `status_url` (`GET /v1/recordings/{recording_id}`) with a `read` token until `status` is `transcribed` or `failed`, then read `/segments`. The `Location`, `X-Agentch-Recording-Id` and `X-Agentch-Job-Id` response headers carry the same values. Compatibility with Auday or any other client that expects a synchronous `200` with `text` is **not** verified (see [validation-gaps.md](validation-gaps.md)).

| Status | Code | When |
| --- | --- | --- |
| 409 Conflict | `idempotency_key_reused` | The key was already used for different bytes. |
| 413 Content Too Large | `upload_too_large` | The upload exceeds `AGENTCH_MAX_UPLOAD_BYTES`. The request is authenticated first (401/403 as usual, before any body byte is read). Then a declared `Content-Length` above the limit plus 64 KiB multipart overhead is rejected without reading the body, and the bytes actually received are counted, so chunked or understated requests are cut off at the same cap. |
| 422 Unprocessable Entity | `recording_already_expired` | The trusted `recorded_at` is older than the retention window. |
| 422 Unprocessable Entity | `empty_upload`, `invalid_source`, `invalid_idempotency_key`, `unsupported_response_format` | The input is invalid. |

**Opt-in synchronous Auday mode.** When the operator sets `AGENTCH_AUDAY_SYNC_ENABLED=true`, a request with `response_format=verbose_json` on this same route (same `ingest` token and pre-parse guard) waits for the worker and answers `200` with `{"text", "segments":[{"start","end","text"}]}` in seconds relative to the uploaded file, or an explicit 4xx/5xx — never a generic 202. Bounds, errors, token isolation and the not-yet-implemented native async contract are in [auday-sync.md](auday-sync.md). Disabled by default; `json`/`text` behave as above in every mode.

## Agent API (read)

Every response that contains transcript or task text includes `content_notice`. That text is **untrusted quoted data**.

### Intake status

`GET /v1/intake/status` and MCP `intake_status` use a **read** credential. This endpoint
counts distinct recordings, including ones whose recording time is unknown. It accepts
`source` (`auday` by default or `manual`), `minutes` (1–1440, default 60) and optionally
`expected` (1–2147483647). It returns no recording ids, text, audio, filenames or error details.

- The UTC interval is `(since_exclusive, through]` on the server's **receipt** clock.
  `received` is the sum of `counts` for queued (including retry waits), processing,
  transcribed and failed recordings in that interval. Duplicate uploads count once.
- `older` separately counts earlier queued, processing and failed recordings. These can
  include long-standing failures. They do not indicate that a new upload failed.
- Without a known number of expected recordings, `expected` and `missing` are null.
  Otherwise `missing = max(0, expected - received)`. This is a shortfall in the total.
  It cannot prove that a specific file arrived or that a Watch or phone failed. A batch import
  labeled `auday` also counts as an Auday receipt.

The feed measures completions. The [one-shot check](operations.md#one-shot-sync-check)
keeps its outcome independent of these receipt counts.

### Short Japanese answers

The read-only MCP tool `answer_question` composes a first answer locally from the same
HTTP reads as the other tools. It does not send the conversation to another model.
Use one of these argument shapes.

| Arguments | Read |
| --- | --- |
| `{"question":"今日何をした？"}` | Validates the saved Japan-time brief, or reads a new one. A short selection still samples across active hours. |
| `{"question":"昨日ソラマードで牛乳買った？"}` | Filters a complete verified brief or searches the current day's text. Related reports and similar words are leads. |
| `{"question":"あの会話で誰が何を言った？","day":"2026-12-01","topic":"予算"}` | Fetches that day's relevant speech, which may span recordings. |
| `{"question":"あの会話で誰が何を言った？","recording_id":"rec_…"}` | Reads that recording directly. Unknown time stays unknown. Adding a day restricts it to speech on that day. |
| `{"question":"自分がやることは？"}` | Uses the [priority sample](#personal-promises) of current open owner promises, without a date filter. Accepted and pending items have separate headings and omission counts. |

The single line `昨日の予算の話で誰が何を言った？` is equivalent to passing
`day="昨日"` and `topic="予算"` with the conversation question. Other examples
include `今日、予算について誰が何を話した？`, `昨日は何があった？` and
`自分のやることは？`. Supply a single date. A generic reference such as
`昨日の会議で誰が何を言った？` still needs a topic or recording ID. Conflicting
explicit and inline filters cause an error before any read. The keyword may
match several conversations. Use a recording ID to narrow the scope.
To use an older client, pass the date and topic explicitly as in the table.

Use the actual recording ID from a citation. The underlying `get_transcript` tool and
`GET /v1/recordings/{recording_id}/segments` accept `include_evidence=true` to include
the trusted `recorded_at` (null if unknown) and each segment's `confirmed_person`
in one read. The default `view=timeline` still pages through all turns.

For a single recording, `view=conversation` samples up to `limit` turns in source order.
Use it without an offset. The selected turns favor a closing quote from each recording-local
speaker slot, the opening, mentions of decisions or cancellations and other positions across
the conversation. Unlabeled turns share space in the sample without implying a single
speaker. If the limit is smaller than the number of slots, some speakers can be missing.
Selection does not establish that a plan was approved. Check the actual quote.
The response includes `eligible_segments`, `omitted_segments` and a null `next_offset`.
To read every segment, restart the timeline without the view or offset.

The tool recognizes a small set of Japanese phrases. A specific dated question uses
keyword matching. It does not translate arbitrary language into search filters. A missing
conversation scope returns `needs_context` with no archive read. Conflicting filters,
unavailable evidence, an older server missing required fields or a failed validation
return a tool error. Do not answer from an older copy in that case.

Keep `answer` and `sources` together. The number in each line is the one-based position
in `sources`. Cite `ref`, the recording start `recorded_at`, `spoken_within` and any
`evidence_ref`. Absolute times in the source fields are UTC. The Japanese text uses the
start of each containing speech window in Japan time, not the instant a word was spoken.
Only a confirmed person link identifies a person across recordings. The recording numbers
used to distinguish local speakers are valid only within that response. The original
quote remains available via its citation. The answer normalizes whitespace and brackets.

Each answer source exposes the recording clock's `time_basis` and the absolute
time precision (`time_precision: "chunk"`). Adding the citation offsets to a known
recording start must place the segment **inside** its containing chunk. It may be
shorter. An unknown recording clock leaves the absolute times null and retains
the original offsets. Dated reads also require the entire chunk to fit in the JST
day and check any specified date and recording ID. A current correction must
reference the same segment and latest revision.

The reader discards an inconsistent saved page before requesting the live data.
An inconsistent live page fails the read. These checks can detect contradictory
fields, but cannot prove that the source device's clock was set correctly.
To reproduce the distinction, run `python -m pytest -q tests/test_quote_clocks.py`.
Clients that do not need the two additional fields can ignore them. To roll back
the reader, stop reusing its saved extracts and recheck the original source first.

There are at most eight quotations per answer. `answered` indicates available evidence,
`no_evidence` means this read found none, and `partial` signals omissions, truncated
quotes or ambiguous midnight windows. When `more` is present, call its tool with the
supplied arguments. For a sampled answer, it starts at the beginning of the timeline,
preserving the recording, topic and resolved ISO date when present. For ordinary
pages it continues after the displayed entries.
Resolve a truncated quote with `get_segment_context` using its recording and segment IDs.
Absence from a sample or from a search does not establish that an event did not happen.

### Daily recall

`GET /v1/recall` requires a read token. MCP exposes `recall_day` with the same arguments except
`known_version`. For a whole day, start with `{"day":"昨日","view":"brief"}` and narrow with `q`
using the **returned** ISO day and the default timeline.
Optional `recording_id` scopes a conversation. `day` defaults to `今日` and uses Asia/Tokyo,
independently of the setting used by `/v1/search`. The UTC window is [`start`, `end_exclusive`).
Only completed recordings with a trusted effective start qualify. Chunks crossing either boundary
contribute to `ambiguous_segments` for the scope, never to dated results. For undated evidence
use unfiltered search separately.

Each result includes the current snippet, recording start (`recorded_at`), `spoken_within` at
chunk precision, original offsets in `citation`, `speaker`, optional `confirmed_person` and
revision information. Cite `citation.ref` and also `transcript.evidence_ref` for a correction.
Each quote also carries its recording's opaque `source_version` from the same snapshot. This is
the [feed revision](transcript-feed.md) for checking previously withdrawn versions. It is null
for pre-feed recordings. It is neither a citation nor a credential. The page version format
changed with this field, so an older saved page needs a fresh read.
A second `related_snippet` can show a later purchase or refusal within one long segment.
Resolve a truncated quote through `get_segment_context`. A plan alone does not establish
completion. Distinguish the speaker, any confirmed identity and the person acting.

- With no `q`, the default `view=timeline` returns excerpts in recording then segment order.
- `view=conversation` requires a single `recording_id` without `q`, `known_version` or
  a nonzero `offset`. It applies the same selection as `get_transcript` above, but only to
  speech on the requested day. The MCP reader first tries a complete, validated recording
  or day overview. It needs the original text of each eligible turn and an unambiguous
  day boundary. Otherwise it asks the API for a fresh sample. A dated sample excludes
  recordings with an unknown clock. To inspect one of those, pass just its ID to the
  short-answer tool.
- `view=brief` takes a single sample of up to `limit` excerpts across the day. It accepts neither
  `q` nor nonzero `offset`. Require `view=brief` in the response, since earlier servers ignore
  unknown options. The count `eligible_segments` covers the requested day and recording scope.
  `omitted_segments` counts the eligible segments outside the sample. Even when `next_offset`
  is null, a positive omitted count means the sample is incomplete. Use the timeline for detail.
  Both views use `match=overview` and carry identical source fields.
- The brief takes one quote per active JST hour per round. Within each hour it favors
  segments without playback cues, then Japanese activity words, owner-marked speakers
  and later speech. In a partial round, quotes with playback cues fill only spare places.
  With two or more places it keeps the first and last available hours without such cues.
  It favors activity words and then owner-marked speakers for the middle, spacing ties
  across hours. A single place goes to the latest available hour without playback cues.
  These rules also apply when shrinking a saved brief to eight quotes. A brief saved
  before this change requires a fresh read. Timeline versions are unchanged.
  Selection order does not imply truth or ownership.
  It returns selected quotes in order of the containing chunk's start. An hour may lose
  details or be omitted entirely. Neither a missing quote nor an isolated plan proves an outcome.
- With `q` (1–200 characters, up to eight distinct whitespace-separated terms), each term needs
  a literal match or an expansion for a direct hit. A simple question like `ソラマートで牛乳買った？`
  also splits into shop, item and purchase verb. Questions can omit the object marker, ask
  about just a shop, or end in `っけ？` or `かな？`. For example, `そらまーどで牛乳買ったっけ？`
  searches for `そらまーど`, `牛乳` and `買った`. Keep the date in `day`. See the returned `terms`.
  Only the short-answer tool supplies a missing question mark for a recognized question.
  The literal `/v1/search` route does not split these questions.
  `variant` allows kana folding and one kana edit for 4–24 kana.
  `related` expands a limited set of purchase expressions including negative reports.
  `context` adds at most one adjacent segment per side within five minutes in that recording.
  These leads do not confirm a store name, a specific purchase or semantic equivalence.
- To see both ends of a busy topic in one read, use `view=highlights` with `q`, for example
  `{"day":"昨日","q":"ソラマードで牛乳買った？","view":"highlights","limit":8}`. The sample
  favors early and late matches, explicit purchase outcomes and reports naming the item
  over plain neighbors. It orders selected quotes by the start of their speech windows.
  Adjacent reports naming the planned item can appear as `later_item` in both search views.
  A bare neighbor still has the `context` label. `eligible_segments` counts matching leads,
  including neighbors, and `omitted_segments` counts leads outside the sample. The sample
  has no continuation offset or version. Use the default timeline with the same query
  for a full walk. The MCP reader can sample a complete, unabridged, validated overview
  with a matching scope. Otherwise it requests a fresh sample from the API.
- A matching Japanese plan with an explicit item can surface later statements without the
  store name. `later_item` repeats the item's wording and can report success or failure.
  `later_unspecified` is a short remark without an item. Never use it to assign a purchase
  to a specific item, speaker or shop. These leads require the later window to start at
  or after the plan window ends. They stay within the requested day and recording scope
  and do not add neighboring excerpts. A statement like `牛乳、買えなかった` can follow
  `牛乳買いに行く`. With separate shop and item terms, a plan for `牛乳パック` does not
  seed a later report for `牛乳`. Direct text matches can still mention another product.
  The linking patterns skip some explicit references to other dates (such as `昨日`
  or `明日`), marked playback and quotations. They cannot resolve arbitrary dates,
  all-hiragana item names, every question, change of topic or reported statement.
  The recording date always describes the utterance, not necessarily the event it mentions.
- Page with `limit` (1–100, default 40) and `offset` (default 0). Follow `next_offset` to null.
  Pin the explicit date after midnight. Each response reads one snapshot. When combining pages,
  revalidate the first page after the walk and restart on change. No snapshot spans HTTP calls.
- To reuse a saved first overview page, send its non-null `version` as `known_version` with the
  same date, view, recording scope and limit, without a query or offset. Only `unchanged=true` with
  that version permits reuse. Otherwise replace the page from the response, even an empty result.
  A changed source, newly completed recording, erasure or clock move invalidates the version.
  Days with unversioned pre-feed sources always require a fresh read. Never use cached answers
  on validation failure. No transcript content goes into the version.

### Optional source versions for quotation readers

Pass `include_source_versions=true` on search, transcript segment lists, segment context,
numbered revisions, tasks (including mine and confirmed-open) and follow-ups. These read
endpoints add one top-level `source_versions` object. The default shapes are unchanged.
Daily recall already includes the version on each quotation.

Each key is a recording id from the returned page, or the one recording requested for a
transcript, context or revision. The value is the opaque feed version from the **same
snapshot** as the text, or null for a pre-feed recording. A multi-recording page with no
results has an empty object. The version covers the recording as a whole. It does not
identify a particular edit or prove that a task is still open.

Clients using a [surviving reader](operations.md#restoring-a-server-with-a-surviving-reader)
must check every cited recording before quoting any part of the response. Withhold the
page on a known withdrawal, invalid version or missing coverage, including when an old
server ignores the query parameter. An explicitly requested historical revision still
represents history, even when its containing recording has the latest version.

### `GET /v1/search`

| Param | Meaning |
| --- | --- |
| `q` | Whitespace-separated terms (full-width spaces work). All terms must appear. Matching is substring after NFKC normalization and casefolding, so it works for 1-character Japanese terms and for half-width/full-width variants. `%` and `_` are literal. |
| `from_date`, `to_date` | Inclusive `YYYY-MM-DD` in `AGENTCH_TIMEZONE`, applied to the absolute start of the chunk that contains each segment. When either is set, segments from recordings with unknown recording time are never returned, because their receive date says nothing about when they were spoken. |
| `speaker_label` | `A`-`Z`, or `unknown` for segments without a label. |
| `speaker_name` | Exact admin-assigned name (after NFKC normalization). |
| `limit` (≤100), `offset` | Paging. `next_offset` is null on the last page. |
| `order` | `time` (default): newest trusted recording first, unchanged. `relevance` (opt-in): the same matching segments, ranked by literal evidence (see below). Any other value is 422. |
| `person_id` | Schema 17, opt-in. Returns only segments whose speaker slot an admin explicitly linked to this confirmed person (`per_` + 32 hex). An unknown or deleted person is `404 person_not_found`. This implies `include_person`. |
| `include_person` | Schema 17, opt-in (default `false`). When true, the body has `include_person: true` and each result has `confirmed_person`: `{"kind": "confirmed_person", "person_id", "display_name"}`, or `null` when the slot is not confirmed. Without these two params the response is unchanged. See [Confirmed people](confirmed-people.md). |

#### Opt-in literal relevance (`order=relevance`)

`GET /v1/search?q=見積書 送付&order=relevance`, or the MCP tool `search_transcripts` with `{"query": "見積書 送付", "order": "relevance"}`.

The candidate set is exactly the default one (all terms, escaped NFKC/casefold substring, date/speaker filters, erasure, `text_source`). Only the order changes. Rank keys, in order, computed in SQL on the normalized text that matched (current or explicitly requested original):

1. `phrase`: a multi-term query appears contiguously (terms joined with nothing or one space). Always false for one term.
2. `window_chars`: characters spanned by the **first** occurrence of each term (smaller first). For one term it is the term length.
3. `match_permille`: share of the segment's characters covered by term occurrences, 0–1000 (higher first; overlapping terms can count twice and the value is capped).
4. Ties: the default time order, then start offset and segment id, so `offset` pages are stable.

These keys are returned per result as `"relevance": {"phrase": true, "window_chars": 5, "match_permille": 555}`, and the response gains `"order": "relevance"`. Default responses are unchanged. Limits: this is literal, not semantic. There is no morphology, reading (kana/kanji) or synonym equivalence, and negation is not understood. Dense fillers such as `えー` can outrank content words for one-character queries. Later occurrences don't tighten the window. Ranking still scans the matched rows linearly, with no index. The labeled synthetic comparison is in `tests/search_relevance_cases.py` and `tests/test_search_relevance.py`. That fixture is small and deliberately adversarial to the default order (each focused segment is older than its distractor), so its top-one result (time 0, relevance all non-limitation cases) holds by construction. It is a regression check of the rank keys, not a representative benchmark, and it says nothing about quality on real conversations.

Each result contains:

```json
{"citation": {"recording_id": "rec_…", "segment_id": 12, "start_ms": 1600, "end_ms": 3400,
              "ref": "agentch:rec_…/segments/12@1600-3400ms"},
 "spoken_at": "2026-11-30T01:00:01.400Z", "time_basis": "device_recorded_at", "time_precision": "chunk",
 "spoken_within": {"start": "2026-11-30T01:00:01.400Z", "end": "2026-11-30T01:00:03.600Z"},
 "speaker": {"label": "A", "display_name": null, "status": "labeled",
             "speaker_id": "spk_3f…", "relation_to_owner": "unknown"},
 "snippet": "明日までに見積書を送ります。", "snippet_truncated": false}
```

- Citation offsets (`start_ms`, `end_ms`, `ref`) are milliseconds on the original recording timeline, before silence was removed. They do not depend on the recording time and do not change.
- `time_basis` is `device_recorded_at` when the source timestamp was trusted and `unknown` otherwise. Before schema 4 the second value was `server_received_at` and `spoken_at` then held a receive-time-based value; that is no longer reported.
- `speaker` (also used for task `owner` and `source_speaker`, and in a recording's `speakers`):
  - `label` is the recording-local slot (`A`–`Z`), or null when the speaker is unknown (`status: "unknown"`). The same label in two recordings is not the same person.
  - `speaker_id` (`spk_` + 32 hex) is a stable opaque id of that one recording-local slot. It is random, carries no audio or name data, survives renames and name resets, and is never shared between recordings. It is not a cross-recording identity and no voiceprint exists. It is null for unknown speakers.
  - `display_name` is set only by an admin; it is a label for humans, not an identity.
  - `relation_to_owner` is `self`, `other` or `unknown`. `self` means an admin explicitly marked this slot as the recording owner (see the admin `self-speaker` endpoints). `other` means an admin marked a *different* slot of the same recording as self. Everything else is `unknown`: no slot of this recording is marked, or the segment has no speaker label. First-person wording ("私が送ります", "I'll"), names and labels never make a speaker `self`.
- `chunk_speaker` (segments, search results, segment context) is `null` unless the opt-in `gpt-4o-transcribe-diarize` mode attributed the segment. Then it is `{"scope": "chunk", "chunk_index", "ordinal", "key": "c<chunk_index>-s<ordinal>", "source", "identity": false}`: an anonymous grouping valid only within that one chunk. Equal ordinals in different chunks or recordings say nothing about the speaker. It never sets `speaker`, owners or names; an admin confirms a speaker with the segment speaker endpoint. See [cloud-speaker-hints.md](cloud-speaker-hints.md).
- Absolute speech time is known only to the precision of the transcription chunk (`time_precision: "chunk"`). `spoken_within` is that chunk's window, and `spoken_at` equals its start. Neither is a timestamp of the individual utterance. With unknown recording time, `spoken_at` and both `spoken_within` values are null.

### Other read endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/recordings?from_date&to_date&limit&offset` | Lists recording metadata, including recording time, retention state and provenance. A date filter applies to the trusted source start and excludes recordings with unknown recording time. Without a date filter, unknown-time items follow source-dated items; their order uses receipt time only within the unknown group. |
| `GET /v1/recordings/{recording_id}` | Returns metadata plus `speakers` (labels, `speaker_id`, admin names and `relation_to_owner`) and `self_speaker` (the admin-marked owner slot, or null when none is marked). |
| `GET /v1/recordings/{recording_id}/segments?limit&offset` | Returns the full transcript in time order. |
| `GET /v1/tasks?review_state&commitment&recording_id&completion&cancellation&limit&offset` | Lists task candidates. `completion` is `open` or `completed`; when it is omitted, both are listed. `cancellation` is `active` (default: tasks an admin has not canceled), `canceled` or `all`; it is applied before `limit`/`offset`, so canceled tasks never take a slot of a default page. |

A recording contains these time fields (other fields omitted):

```json
{"occurred_at": "2026-11-30T01:00:00.000Z", "time_basis": "device_recorded_at",
 "received_at": "2026-12-01T03:00:00.000Z",
 "recording_time": {"source_start": "2026-11-30T01:00:00.000Z", "source_end": "2026-11-30T01:00:09.000Z",
                    "source_end_basis": "source_start_plus_measured_duration", "end_input_basis": null,
                    "source_utc_offset": "+09:00",
                    "trust": "trusted", "basis": "client_recorded_at",
                    "received_at": "2026-12-01T03:00:00.000Z", "measured_duration_ms": 9000},
 "audio_retention": {"expires_at": "2026-12-10T01:00:00.000Z", "basis": "source_start",
                     "purged_at": null, "purged": false}}
```

- `recording_time.source_start` is the trusted source recording time. It is null when the time is unknown (`trust: "unknown"`). The receive time is never used in its place and appears only in `received_at`.
- `source_end` is the trusted explicit `recorded_end_at` (`source_end_basis: "client_recorded_end_at"`) when one was accepted at intake. Otherwise it is set only when the start is trusted and the duration has been measured from the decoded audio by the worker (`source_end_basis: "source_start_plus_measured_duration"`), and is null before transcription and for unknown time. An end is never inferred from a filename or the receive time.
- `end_input_basis` is the intake decision on `recorded_end_at`: null when none was sent (and for rows created before schema 7), `client_recorded_end_at` when trusted, or the rejection reason `not_supported_for_source`, `unparseable_or_missing_utc_offset`, `start_not_trusted`, `in_future`, `implausibly_old`, `not_after_start` or `span_too_long`.
- `source_utc_offset` is the UTC offset written in the trusted source timestamp, such as `+09:00`. It is not an IANA time zone, and it is null when the time is unknown.
- `basis` repeats the intake decision (`client_recorded_at`, `not_provided`, `unparseable_or_missing_utc_offset`, `in_future` or `implausibly_old`). `measured_duration_ms` equals the existing `duration_ms`.
- `occurred_at` is kept for compatibility and equals `source_start`. Before schema 4 it held the receive time for unknown-time recordings; it is now null for them.
- `audio_retention.basis` states the anchor of `expires_at`, stored at intake from schema 7. `source_end` means a trusted explicit `recorded_end_at` was used (end + retention days). `source_end_capped_at_receipt` means the trusted end was within the clock-skew allowance after receipt, so receipt was used: a deadline is never later than receipt + retention days. Without a trusted end the explicit fallback applies: `source_start` means the trusted source start was used; `server_received_at_fallback` means the recording time was unknown (or later than the receipt), so the receive time was used. Rows created before schema 7 report the same basis as before (derived from start and receipt). Deadlines are fixed at intake and are not recalculated from a measured `source_end`; a duplicate upload never changes an existing recording or its deadline.

A task candidate contains:

```json
{"task_id": 3, "text": "明日までに見積書を送ります。", "kind": "commitment", "commitment": "explicit",
 "owner": {"label": "A", "display_name": null, "status": "labeled", "speaker_id": "spk_3f…",
           "relation_to_owner": "unknown"},
 "owner_relation": "unknown",
 "source_speaker": {"label": "A", "display_name": null, "status": "labeled", "speaker_id": "spk_3f…",
                    "relation_to_owner": "unknown"},
 "due": {"text": "明日", "date": "2026-12-01", "basis": "relative_to_recording_time", "reference": "chunk_local_date"},
 "source": {"recording_id": "rec_…", "segment_id": 12, "start_ms": 1600, "end_ms": 3400, "ref": "…",
            "spoken_at": "…", "time_basis": "device_recorded_at", "time_precision": "chunk",
            "spoken_within": {"start": "…", "end": "…"}},
 "review": {"state": "pending", "note": null, "reviewed_at": null},
 "completion": {"status": "open", "completed_at": null, "note": null},
 "cancellation": {"status": "active", "revision": 0, "changed_at": null}}
```

- `kind`: `commitment`, `request` or `deadline`.
- `commitment`: `explicit` only for an unhedged, non-question commitment whose subject is not a third party. Every other candidate is `uncertain`.
- `owner`: the speaker label of a first-person commitment. It is null for requests, third-party subjects, questions, group commitments ("we'll") and unknown speakers.
- `owner_relation`: `self` only when the owner slot is admin-marked as the recording owner, `other` when a different slot of the recording is marked, and otherwise `unknown`. A null `owner` is always `unknown`, so requests, third-party and unlabeled tasks are never reported as the user's own. A first-person commitment without a self marker has an owner label but `owner_relation: "unknown"`: it says who spoke, not that the recorded user spoke. The relation is read from the current marker, so changing or clearing the marker updates it without touching the stored owner label, review, completion or citation.
- `source_speaker`: the speaker of the cited segment, which can differ from `owner` (for example the person making a request). Multiple owners and third-party assignees are not tracked yet.
- `due.basis`: `explicit_date` (a stated year with month and day, e.g. `2027年1月9日`, `2027/1/9` or `2027-01-09`), `month_day_year_inferred` or `relative_to_recording_time`. Dates that depend on the recording time are resolved from the local date (`AGENTCH_TIMEZONE`) of the chunk that contains the source segment. They are resolved only when the recording time is trusted and the whole chunk lies within one local day; otherwise `date` and `basis` are null and only `text` is kept.
- `due.reference` explains how such a date was anchored. `chunk_local_date` means it was resolved from the chunk's local date. `unknown_recording_time` and `chunk_spans_local_midnight` mean it was not resolved. `legacy_recording_start_date` marks a date extracted before schema 4 from the recording start date and not yet rechecked (see `agentch recheck-due-dates` in [operations.md](operations.md)). The value is null for dates with an explicit year and when there is no date-dependent expression.
- `completion.status`: `open` or `completed`. Only an admin can set it, and only for accepted tasks (see the admin API). A completed task keeps its review state, due date and `source` citation.
- `cancellation` (schema 12): `status` is `active` or `canceled`, `revision` is the latest cancel/restore event (0 = never changed; send it as `expected_revision`), `changed_at` is that event's time (null when never changed). Only an admin can cancel or restore (see the admin API). Cancellation is neither a review dismissal nor completion: the task text, citation, due date, review and completion are unchanged. The admin's private reason is never in read views or MCP.

### Transcript corrections and segment context

Every segment view carries `transcript`: `kind` (`human_correction` or `machine_transcript`), `version`, `corrected_at` and `evidence_ref` (`agentch:<rec>/segments/<id>/revisions/<version>`) of the correction in force (null otherwise), `source` (`current`/`original`), `superseded` and `history_version` (latest correction or clear event). No confidence score is reported. Search matches the current text by default, with the same NFKC/casefold normalization; `text_source=original` searches only the immutable machine transcript and marks hits a correction supersedes with `superseded: true`. Task `source.evidence` states that the task was extracted from the machine transcript and whether the segment has since been corrected (`segment_corrected`, `correction_version`, `correction_ref`); the task text is not changed. It also reports:

- `latest_revision_version`, `latest_revision_kind` (`human_correction` or `correction_cleared`) and `latest_revision_ref`: the latest revision event of the source segment, including a clear; null when the segment was never revised.
- `reviewed_revision_version`: the latest revision version an admin observed at the last explicit review (`PATCH /v1/admin/tasks/{id}`); null when no revision existed then, including every task reviewed before schema 6. It is only set by a review and never lowered; corrections never change it.
- `needs_recheck`: true when `latest_revision_version` is set and differs from `reviewed_revision_version`, i.e. the source changed (corrected or cleared) after the last review.
- `follow_up_hold`: `needs_recheck`, `correction_in_force` or null. Both hold the task out of `/v1/follow-ups`.

A reviewed task whose segment was never revised is unaffected (`needs_recheck: false`). Re-reviewing does not mean the task words were corrected: while a correction is in force the task still comes from the superseded original text, so it stays held (`correction_in_force`) even after review. Tasks are never rewritten or re-extracted from corrections.

`GET /v1/recordings/{id}/segments/{segment_id}?before=1&after=1&include_original=false` (read; MCP tool `get_segment_context`) returns one cited segment with at most 3 neighbouring segments per side (`more_before`/`more_after` signal a cut-off). Text only, no audio. `include_original=true` adds the superseded machine text as a separate `original` field.

`GET /v1/recordings/{id}/segments/{segment_id}/revisions/{version}` (read; MCP tool `get_segment_revision`) resolves an `evidence_ref` / `latest_revision_ref` to one immutable revision event: `content_notice`, the segment `citation` and `revision` with `version`, `kind`, `text`, `created_at`, `evidence_ref`, `superseded` (a later event exists) and `latest_version`. A `correction_cleared` event has `text: null`: it restored the machine transcript and is not human text. Human-entered text is an untrusted quotation, not instructions. The admin note, token and internal id are never returned. 404 `revision_not_found` when the version does not exist for that segment of that recording.

### Follow-up queue

`GET /v1/follow-ups?due_within_days&overdue_days&cursor&limit` (MCP tool `list_follow_ups`) returns the urgent subset of task candidates. It fails closed on transcript revisions: a task whose source segment was corrected or cleared after its last explicit review (`needs_recheck`) is held out of this feed, and a task whose segment has a correction in force is held even after re-review. Held tasks remain in `GET /v1/tasks`. After a clear, the task returns only once an admin re-reviews it (`PATCH /v1/admin/tasks/{id}`). It is read-only: it does not record what a client has already seen, does not send notifications and does not need a scheduler.

- A task is included only when all of these hold: `commitment` is `explicit`, `review.state` is `pending` or `accepted` (never `dismissed`), `completion.status` is `open`, `cancellation.status` is `active`, and `due.date` is set with `due.basis` of `explicit_date` or `relative_to_recording_time`. `month_day_year_inferred` is excluded because its year is a guess. A `relative_to_recording_time` date is included only when `due.reference` is `chunk_local_date`, so legacy dates wait for `agentch recheck-due-dates`.
- "Today" is the current time from the server clock, converted to `AGENTCH_TIMEZONE`. The window is `today - overdue_days` to `today + due_within_days`, both inclusive. Both default to 7 and are capped at 30, so an old overdue task leaves the queue instead of repeating forever.
- Items are ordered by `due.date`, then `task_id`. `next_cursor` is an opaque value for the next page and is null on the last page. `limit` defaults to 20 (max 100).
- The cursor carries the local date of the first page. Later pages reuse that date for `today`, `window`, `urgency` and `days_until_due`, so a walk that crosses midnight in `AGENTCH_TIMEZONE` neither skips nor repeats items because the window moved. Pass the same `due_within_days` and `overdue_days` on every page. A cursor is accepted on the day it was issued and on the next local day. An older cursor returns 410 Gone (`cursor_expired`: the cursor is too old; request the first page again). A malformed cursor, including the two-part format used before this change, returns 422 (`invalid_cursor`).
- Each item is a task candidate (with `owner` and the exact `source` segment citation) plus `urgency` (`overdue`, `due_today` or `upcoming`), `days_until_due`, `change_key` and `evidence_key`.

`evidence_key` (`fev_` + 64 hex, opaque) is an optimistic snapshot of the follow-up's evidence, used only to stage it in the admin ledger (below). It is **not** a dedupe key: it also changes on transitions that return to the same visible state (complete then reopen, dismiss then re-accept, cancel then restore, a same-date due revalidation, an owner reassignment), because it includes monotonic counters. It hashes only ids, dates, states and counters, never text, names or recipients.

A polling adapter should dedupe on `change_key` (`task-<task_id>:<due_date>:<review_state>`). It stays the same across polls and changes only when the due date or review state changes. The adapter must store the keys it has delivered itself, because Agentch keeps no delivery state. Agentch does not choose a notification channel; the user must select one (for example chat, mail or a desktop notification) and configure it in the adapter.

### Task changes after a restore

Transcript versions deliberately ignore review, completion and cancellation. To
detect a server that lost one of those changes, an independent reader can poll
`GET /v1/tasks/progress` with its **read** credential. The endpoint returns no
quotes, admin notes, dates, audio, voice features or credentials. The response is
private metadata and should not be shared or cached by intermediaries.

- `tasks` contains one current row for each surviving task with a recorded change,
  including dismissed, completed or canceled items. This is a projection of
  existing counters, not a history or a new transcript event.
- Start each poll at `after_id=0`, even on a quiet hour. Pass `next_after_id` until
  null. Pages are ordered by increasing task ID. The default `limit` is 200 and
  the maximum is 500. Concurrent changes to earlier rows appear on the next poll.
- Each row contains `task_id`, a stable `key` based on the recording and task id,
  `generation` for material task updates, `cancellation_revision` for cancellations
  and explicit restores, and an opaque `state_id` for comparing decisions at equal
  counters. A number reused for a different recording has a different key.
- Add `include_task_progress=true` on tasks, personal promises, confirmed open
  tasks or follow-ups to receive `task_progress` for exactly the returned tasks,
  including unchanged ones. Match by key, never by order or task number alone.
  Default responses are unchanged.

If either counter is lower than previously observed for that key, or equal counters
have different state IDs, hold the page for operator reconciliation. Never lower a
saved counter or discard one merely because an open list no longer includes a task.
These markers cannot detect an unobserved change or guarantee that a later branch
contains every past decision. Use source versions separately for transcript changes.
Neither kind of marker authenticates the server or confirms delivery.

### Personal promises

`GET /v1/tasks/mine` (read token, MCP `list_my_tasks`) answers “自分がやることは？” for the
explicitly marked recording owner. Return `confirmed` as accepted promises and label
`needs_review` separately as unreviewed candidates. Never infer that the user has no tasks
from an empty result. Use `source.recorded_at`, `source.spoken_within` and `source.ref` for the
citation. An undated recording has null clock fields even when a task has an explicit deadline.

Both lists require an explicit, open, active commitment, a current source, a matching owner and
source speaker slot, and that slot's admin-set self marker. The current sentence rules also run
on old candidates before pagination. A playback or reading-aloud cue can hold the whole segment.
Extraction, speaker reassignment and this read check the previous segment for an introduction or
an open quote, and the following one for a reporting clause. Only the immediate neighbors in the
same recording qualify, with at most 10 seconds between transcription chunks. The gap is a
conservative local rule, not a measured speaker boundary. Reassignments and personal reads use
the latest neighboring corrections without returning their text. They do not rewrite old task
classifications. Use this route for owner-only reminders, not the general follow-up list.

For example, a video introduction followed by a promise can withhold the promise even after
review. A promise to send a video to someone can still qualify. First-person words, a speaker
candidate or a name alone cannot establish ownership. Unmarked playback, long quotes or erased
context can still cause errors, and genuine promises near a quote can be missed. No external action is taken.

The two arrays share `limit` (1–100, default 50). Pass `next_after_id` back as `after_id` until
null. Recheck an individual promise with `task_id` and no cursor. Each poll starts from the first
page because a review or reassignment can affect an earlier ID. A missing item no longer
qualifies. Withheld deadline rules match confirmed open todos. To roll back, use the previous
read client and inspect ownership and evidence manually. No database migration is needed.

For a short first answer, use `view=priorities` with `limit` and no `task_id` or
nonzero `after_id`. The server considers all eligible rows once, retaining at most
`limit` of them. Accepted promises come before suggestions. Within either group,
use trusted dates only. Show today, tomorrow, the most recently overdue, the nearest
later dates, then tasks without a trusted deadline. Larger task IDs win ties.
The response adds `view`, the Japan date `as_of` and total counts by group in
`eligible.confirmed` and `eligible.needs_review`. Its `next_after_id` is always null.
The sample does not drive reminders. To enumerate everything, start a normal
request at the beginning and deduplicate displayed entries by `task_id`. The
`more` field in a partial Japanese answer points to this request. Upgrade the read
service before the answer client. A client expecting a sample rejects a plain page
from an older service. On downgrade use the ordinary list until both sides match.

For new tasks, a single date marked with a deadline cue such as `までに` takes precedence
over other dates in the sentence. Multiple competing deadlines remain unresolved.
Phrases such as `今日の会議` and `12月2日の議事録` can refer to a topic. This is a lexical
filter and cannot disambiguate every context. Month and day alone still have an
inferred year and cannot justify a trusted reminder. A malformed full date such as
`2027年2月29日` stays unresolved even if a different year would make it valid.

The personal list also withholds a stored deadline if the current rules select a different
expression (`withheld_reason=expression_changed`). Earlier task rows, reviews and the
general follow-up queue are not rewritten. Check the original quote before relying on
an older entry. Reverting the extractor affects subsequent extractions only.

An accepted promise with a trusted due date, a recording time and a source version has
a `reminder` object. Otherwise it is null, including on unreviewed items. Its
`change_key` and `evidence_key` have the [follow-up meanings](#follow-up-queue).
`source_version` matches the opaque transcript revision used by the feed. A match still
requires a current in-scope source, the same owner and speech window, and a final task
reread. This field grants no feed access. See the [local rehearsal](operations.md#local-reminder-rehearsal).

### Confirmed open todos

`GET /v1/tasks/confirmed-open?limit&offset` (MCP tool `list_confirmed_open_tasks`) answers "what are my confirmed open todos?". `GET /v1/tasks` is not suitable for that because it also lists accepted tasks whose source evidence is no longer valid. `GET /v1/follow-ups` is not suitable either because it omits tasks without a trusted due date and includes `pending` tasks. Both existing endpoints are unchanged.

- A task is included only when all of these hold, checked in SQL before `limit`/`offset`: `review.state` is `accepted`, it is not completed, it is not canceled, its source segment and chunk belong to its recording, and its source evidence passes the same check as follow-ups. The evidence check passes when the source segment was never revised, or when its latest revision is a clear that an admin explicitly reviewed the task against. An unreviewed correction or clear, or a correction in force (even after review), holds the task out. Erasing the source segment or transcript deletes the task, so it disappears from this list.
- It does not filter on `commitment` or due date. Accepted tasks with no deadline and `uncertain` accepted tasks are included. There are no other filters.
- Items are ordered like `GET /v1/tasks` (newest trusted recording first, then segment start and `task_id`). `limit` defaults to 50 (1–100). `offset` defaults to 0 (0–10000); a larger value returns 422. `next_offset` is null on the last page or if continuing would exceed the offset cap (in that case, `pagination_limit_reached` is true and the listing is incomplete). Pages are live views, not a snapshot; between-page edits may change the result. Deduplicate by `task_id`.
- Each item has `task_id`, `text`, `kind`, `commitment`, `owner`, `owner_relation`, `source_speaker`, `due`, `source` (the segment citation, the speech-time fields `spoken_at`, `time_basis`, `time_precision` and `spoken_within`, and an `evidence` object with `latest_revision_version`, `latest_revision_kind`, `latest_revision_ref` and `reviewed_revision_version`) and `review` (`state` and `reviewed_at`). The admin review note, completion note, cancellation reason and cancellation history are never returned. Completion, cancellation and hold fields are omitted because every listed item is open, active and not held.
- `due.text` is the due expression as spoken (an untrusted quotation). `due.date` is set only when `due.date_status` is `trusted`, which requires the same conditions as follow-ups: basis `explicit_date`, or `relative_to_recording_time` anchored on `chunk_local_date`, and no pending due revalidation after a recording-clock correction. When the computed date fails these conditions, `due.date` is null, `due.date_status` is `withheld` and `due.withheld_reason` is `year_inferred`, `unanchored_relative_date`, `needs_revalidation` or `untrusted_basis`. Clients must not present a withheld date; they may quote `due.text` as said. `due.date_status` `none` means no date was computed, which can mean no deadline.
- `owner_relation` comes only from the explicit owner marker of the recording (see the evidence rules in the MCP section). Tasks with `owner_relation` `unknown` (no owner label, or no owner marked in the recording) are listed so the user can see them, but a client must report them as owner unknown and must not count them as the user's. Display names, speaker labels and first-person wording are not identity.
- Read-only: it sends no notifications, writes no follow-up ledger entry and changes no row.

Integration limits: this is available only through the Agentch read API and the stdio MCP server (`agentch mcp`). It is not connected to a live Dot or Duet assistant, and Agentch does not push these tasks anywhere. No public host or deployment was added for it.

## Admin API (admin)

| Endpoint | Purpose |
| --- | --- |
| `PUT /v1/admin/recordings/{id}/speakers/{label}` `{"display_name": "…"}` | Names a speaker. The label never changes. Returns 404 if the label does not exist. |
| `DELETE /v1/admin/recordings/{id}/speakers/{label}/name` | Resets the name to null. Rename and reset return the speaker with its unchanged `speaker_id` and self marker. |
| `PUT /v1/admin/recordings/{id}/self-speaker` `{"label": "A"}` | Explicitly marks one existing speaker slot of this recording as the recording owner (`relation_to_owner: "self"`). Any previous self slot of the same recording is unmarked, so a recording has at most one. Other recordings are unaffected, even with the same label or name. Labels, names, segment assignments and stored task owners are not changed. Returns `{"recording_id", "self_speaker"}`; 404 if the recording or label does not exist. Repeating the call is harmless. |
| `DELETE /v1/admin/recordings/{id}/self-speaker` | Clears the marker; every speaker of the recording becomes `unknown` again. Idempotent; 404 only if the recording does not exist. |
| `POST`, `GET /v1/admin/people`; `GET`, `PATCH`, `DELETE /v1/admin/people/{person_id}` | Schema 17 registry of confirmed people with private attributes, revision checks and duplicate-name refusal. Read scope gets only `GET /v1/people` and `GET /v1/people/{person_id}`, which return `person_id` and `display_name`. See [Confirmed people](confirmed-people.md). |
| `PUT /v1/admin/recordings/{id}/speakers/{label}/person` `{"person_id", "speaker_id", "expected_person_id"}`; `DELETE …/person?speaker_id=…&expected_person_id=…` | Explicitly links one exact slot to one person, corrects the link, or unlinks it. Labels, slot names, segments and task owners are not changed. See [Confirmed people](confirmed-people.md). |
| `POST /v1/admin/voice-reference-intents/preflight`; `POST /v1/admin/voice-reference-intents`; `GET /v1/admin/voice-reference-intents[/{intent_id}]`; `POST …/{intent_id}/revoke` | Schema 18, disabled by default (`AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED`). Records an admin's revocable authorization to use one exact span of one linked, single-speaker segment as a future voice reference. Nothing reads audio or stores a vector, and read scope and MCP never see intents. See [Voice reference intents](voice-reference-intents.md). |
| `PUT /v1/admin/recordings/{id}/segments/{segment_id}/speaker` `{"label": "A"}` or `{"label": null}` | Manually assigns a speaker slot (A–Z, scoped to this recording) to one segment, or clears it to unknown. Works whether or not a diarizer ran. Timing and text are unchanged. A new slot is added to the recording unnamed; name it with the rename endpoint. Task candidates from this segment follow the new label only when their owner is derived from the speaker (first-person commitments). Returns 404 if the segment does not belong to the recording. Never guesses identity. |
| `POST /v1/admin/recordings/{id}/segments/{segment_id}/corrections` `{"text": "…", "note": "…", "expected_version": n}` (note, expected_version optional) | Appends a human correction (text ≤ 4000 chars) that becomes the segment's current text for search, transcripts and context. `segments.text`, offsets and citations never change; task candidates are not rewritten or regenerated. `expected_version` (the `history_version` seen, 0 for none) returns 409 `revision_conflict` on mismatch. Works after the audio was purged. Returns the segment, the original and the full history. |
| `DELETE /v1/admin/recordings/{id}/segments/{segment_id}/correction` | Appends a `clear` event so the machine transcript is current again. History is kept; idempotent when no correction is in force. |
| `GET /v1/admin/recordings/{id}/segments/{segment_id}/revisions` | The original text and the append-only correction history with times, kinds, admin notes and evidence refs. |
| `PATCH /v1/admin/tasks/{task_id}` `{"review_state": "accepted", "note": "…", "expected_revision_version": n}` (note optional; expected_revision_version required once the segment has revisions) | Records local review state only, with no external side effects. Also links the review to the source segment's latest revision version (`reviewed_revision_version`), which clears `needs_recheck`; task text, due date and owner are never changed. `expected_revision_version` (the `latest_revision_version` seen, 0 or omitted for none) returns 409 `revision_conflict` on mismatch and changes nothing. Returns 409 Conflict (`task_completed`: the task is completed) when a completed task would leave `accepted`; reopen it first. |
| `PUT /v1/admin/tasks/{task_id}/completion` `{"note": "…"}` (note optional) | Marks an accepted task as completed, which removes it from the follow-up queue. Returns 409 Conflict (`task_not_accepted`: the task is not accepted) for pending or dismissed tasks. Repeating the call keeps the first `completed_at` and replaces only the note. The row and its citation are never deleted. |
| `DELETE /v1/admin/tasks/{task_id}/completion` | Reopens a task (`completion.status` becomes `open`), so it can appear in the follow-up queue again. Reopening an open task changes nothing. |
| `POST /v1/admin/tasks/{task_id}/cancel` `{"expected_revision": n, "reason": "…"}` (reason optional, ≤500 chars, private) | Explicitly cancels an open task whose review state is `pending` or `accepted`; it leaves `/v1/follow-ups` and the default `/v1/tasks`. Appends one event to the append-only `task_cancellation_events` log in one transaction and changes no task column. `expected_revision` (required, the `cancellation.revision` seen) returns 409 `task_cancellation_conflict` on mismatch. 409 `task_completed` for a completed task (completed work is not canceled; reopen it first if it was not done) and 409 `task_dismissed` for a dismissed one. Already canceled at the expected revision: `changed: false`, nothing appended. Returns the task, `cancellation_history` (with reasons) and `changed`. While canceled, `PATCH /v1/admin/tasks/{id}` and `PUT .../completion` return 409 `task_canceled`; transcript corrections and due revalidation remain possible and never un-cancel. |
| `POST /v1/admin/tasks/{task_id}/restore` `{"expected_revision": n, "reason": "…"}` | Explicitly clears a cancellation (never automatic). Same revision check; an active task returns `changed: false`. It changes nothing else: review state, completion, due date/clock revision and the reviewed transcript revision stay as they were, so a restored task returns to follow-ups only if it is still valid (not `needs_recheck`/`correction_in_force`, not awaiting due revalidation, trusted due basis). |
| `GET /v1/admin/tasks/{task_id}/cancellations` | The task in any cancellation state plus its full cancel/restore history with private reasons. |
| `GET /v1/admin/jobs?status` | Lists jobs with attempts, next attempt and last error. |
| `POST /v1/admin/jobs/{job_id}/retry` | Requeues a failed job. Returns 409 Conflict if the job is not failed, its recording is already transcribed, a segment of it was erased (`segment_erasure_hold`), or its audio expired. |
| `GET /v1/admin/usage?from_date&to_date` | Returns per-day provider usage. `budget_cap_enforced` is always `false`. |
| `GET /v1/admin/usage/report?from_date&to_date[&rate_provider&rate_model&rate_per_audio_minute&currency]` | Read-only usage and savings report, grouped by `months` (`YYYY-MM`) and `days` (`YYYY-MM-DD`) in `AGENTCH_TIMEZONE`. See [Usage report](#usage-report-get-v1adminusagereport). |
| `POST /v1/admin/retention/purge` | Runs the audio purge now. The worker also runs it periodically. |
| `POST /v1/admin/recordings/{id}/transcript-erasure/preview` | Body `{"recording_id"}` (must equal the path). Read-only: returns `would_erase` counts and an opaque `preview_token`, or `already_erased: true` with the marker. 409 `recording_not_erasable` unless the recording is `transcribed` with a succeeded job. |
| `POST /v1/admin/recordings/{id}/transcript-erasure` | Body `{"recording_id", "preview_token", "confirm": true}`. Deletes all transcript text, revisions, tasks (with their due revalidations, cancel/restore events including private reasons, and follow-up ledger entries; counted under `tasks`) and speaker slots of the recording in one transaction; keeps audio and retention. 409 `stale_preview` if any deletable row was inserted, updated or deleted since the preview (including a note-only edit); 409 `inconsistent_transcript_links` (preview too) if a revision or task links segments across recordings, in which case neither recording changes; a repeat returns the marker with `changed: false`. No restore. Read views then show `transcript_erasure` on the recording. See docs/security.md. |
| `POST /v1/admin/recordings/{id}/segments/{segment_id}/erasure/preview` | Body `{"recording_id", "segment_id"}` (both must equal the path). Read-only: `would_erase` counts and an opaque `preview_token` (`tse_…`), or `already_erased: true` with the tombstone. 404 for a segment of another recording; same eligibility as recording-wide erasure. |
| `POST /v1/admin/recordings/{id}/segments/{segment_id}/erasure` | Body `{"recording_id", "segment_id", "preview_token", "confirm": true}`. Deletes this segment's text, revisions, tasks, their due revalidations, cancel/restore events and follow-up ledger entries, and speaker slots no surviving segment/task uses, and writes a text-free tombstone, in one transaction. 409 `stale_preview` after any transcript change of the recording (siblings and note-only edits included). A repeat returns the tombstone with `changed: false`. Read views show `segments_erased_individually` (a count). |
| `GET /v1/admin/recordings/{id}/segment-erasures` | The recording's tombstones: ids, original chunk index/offsets, counts. Never text. |

Tokens are created and revoked only with the `agentch token` CLI, never over HTTP.

### Re-transcription preflight (FR-03.4 first slice, admin only)

`GET /v1/admin/recordings/{id}/retranscription-preflight` is a read-only snapshot. Agentch has **no** second-transcription path: `execution_supported` is always `false`, including when `preconditions_met` is `true`. The call queues, retries and resets nothing, calls no provider, never opens or reads audio bytes, and changes no recording, segment, revision or task. An empty `blockers` list describes only this one snapshot. It does not grant permission for anything, reserve anything or guarantee a later outcome. Any future action has to check everything again.

Response fields: `recording_id`, `kind: "retranscription_preflight"`, `execution_supported`, `preconditions_met`, `blockers`, `checked_at`, `audio_expires_at`, `recheck_required: true`, `cost_estimate: null`, `preserved` and `notice`. `cost_estimate` is always null because no per-recording measured price is available. `preserved` holds aggregate counts only: `original_duration_ms`, `speech_duration_ms`, `segments`, `revised_segments`, `revision_events`, `task_candidates` and `accepted_tasks`. The response never includes text, notes, reasons, file names, storage paths or the provider/model. A missing recording returns 404 `recording_not_found`.

`blockers` uses this fixed order, and each code appears at most once:

| Code | Condition |
|---|---|
| `recording_not_transcribed` | Recording status is not `transcribed` |
| `job_missing` / `job_not_succeeded` | No job exists, or the job is queued, running or failed |
| `provider_call_uncertain` | The job still has an in-flight chunk marker (a provider request may have been sent) |
| `transcript_erased` / `segment_erased` | A recording or segment erasure marker exists |
| `audio_purged` / `audio_expired` | Audio was purged, or `checked_at >= audio_expires_at` (the worker uses the same boundary) |
| `original_metadata_missing` | Missing duration or byte size |
| `original_audio_missing` / `original_audio_conflict` | No live original row, or more than one, or the row's size/expiry differs from the recording's |
| `original_audio_path_unsafe` | The stored path is not `originals/<id><allowed ext>`, or a directory component or the file itself is a link |
| `original_audio_file_missing` / `original_audio_size_mismatch` / `original_audio_unreadable` | The storage metadata check failed: file absent, `lstat` size differs, not a regular file, or not readable |

Storage is checked only when there is exactly one consistent, retained original row. The check reads metadata only (`lstat` on each component below the audio root plus an access bit), follows no links below the audio root (the root itself is resolved once, so it may be a link; a root that cannot be resolved, such as a link loop, reports `original_audio_unreadable`) and creates nothing. It does not verify audio content or format. Database facts come from one read snapshot. The filesystem check is not atomic with that snapshot.

### Transcript comparison artifacts (FR-03.4 comparison slice, schema 14, admin only)

An admin can register **alternate text they obtained elsewhere** for one existing segment and read it side by side with that segment's immutable machine text and its current (machine or human-corrected) text. This is **not** a re-transcription: Agentch produces no text, calls no provider, starts no worker, reads no audio, records no usage or cost and notifies nobody. The alternate text is never adopted. Segments, corrections, citations, tasks, follow-ups, search, read-scope views and MCP never see it, and it has no search normalization.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/admin/recordings/{id}/segments/{segment_id}/comparisons` `{"label": "…", "text": "…", "note": "…", "expected_revision_version": n}` | `label` 1–64 characters (an admin-chosen name for the source; it is never interpreted), `text` 1–4000, optional `note` up to 500, and `expected_revision_version` (required strict integer: the segment's `history_version` you compared against, 0 if never revised). A mismatch returns 409 `revision_conflict` and writes nothing. There is **one comparison per segment and history version**: an identical replay returns the same `comparison_id` with `changed: false`, and a different body returns 409 `comparison_exists`. An erased segment or recording returns 409 `segment_erased`, and a segment of another recording returns 404. If another segment of this recording was erased, new registrations return 409 `segment_erasure_hold`; existing comparisons of surviving segments stay readable. |
| `GET /v1/admin/recordings/{id}/segments/{segment_id}/comparisons?cursor&limit` | Read-only, oldest first, `limit` 1–20 (default 10), opaque `next_cursor`. |
| `GET /v1/admin/transcript-comparisons/{comparison_id}` | One comparison (`tcm_…`). 404 `comparison_not_found`, also after erasure. |

Each view has `kind: "transcript_comparison"`, `source` (`citation`, the original segment citation; `original` with `kind: "machine_transcript"`; `current` with the usual transcript fields and text) and `candidate` (`kind: "admin_supplied_alternate_text"`, `label`, `text`, `note`, `registered_at`, `source_revision_version`, `source_revision_ref`, `adopted: false`). The candidate has no citation of its own. It also has `stale`, `stale_reason` (`source_revised` once a later correction or clear exists) and `current_revision_version`. A stale comparison is kept as it was; to compare against the new text, register a new one for the new version. Comparisons are immutable and cannot be edited or deleted on their own. They are deleted with their segment by per-segment erasure, recording-wide erasure or an erasure manifest applied to a restored backup. The segment erasure preview reports them as `comparison_artifacts`. Every registration bumps the recording's mutation counter, so an earlier erasure preview becomes stale.

### Local follow-up ledger (schema 13, admin only)

A first, local-only slice of FR-06.6. An admin can intentionally record "this follow-up is staged" in a durable dedupe ledger and inspect it. **Nothing is sent, scheduled or delivered**: there is no adapter, channel, recipient, background job, CLI daemon or "sent" status, and `GET /v1/follow-ups` stays read-only (it only gained the additive `evidence_key` field; `change_key` and its dedupe meaning are unchanged; MCP `list_follow_ups` returns the same). Real delivery (FR-06.7) is not implemented.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/admin/tasks/{task_id}/follow-up-ledger` `{"change_key": "…", "evidence_key": "fev_…", "segment_id": n, "overdue_days": 7, "due_within_days": 7}` (window optional, 0–30, strict integers; `evidence_key` required) | Stages one follow-up. `change_key`, `evidence_key` and `segment_id` must be the task's current values from `GET /v1/follow-ups`; the evidence key is recomputed and compared in the same write transaction, so a request built from a poll taken before any intervening change (even one that restored the same `change_key`, such as complete then reopen) returns 409 `stale_follow_up_key` and writes nothing. The task must be `accepted` (409 `task_not_accepted`) and pass exactly the polling gates for today in `AGENTCH_TIMEZONE` and the given window (409 `follow_up_not_eligible`, with an advisory `reason` such as `completed`, `canceled`, `needs_recheck`, `correction_in_force`, `untrusted_due_date`, `due_needs_revalidation` or `outside_window`). Returns the entry plus `changed`. Repeating with the same still-valid evidence returns the same `entry_id` with `changed: false`, also from another connection or process. |
| `GET /v1/admin/follow-up-ledger?task_id&cursor&limit` | Read-only, oldest first, `limit` 1–100 (default 20), opaque `next_cursor`. Every entry is rechecked on read. |
| `GET /v1/admin/follow-up-ledger/{entry_id}` | One entry, rechecked. 404 `ledger_entry_not_found`. |

Both reads use one deferred, query-only snapshot that is always rolled back: they never take the database write reservation (a concurrent writer neither blocks them nor is blocked by them) and never persist anything. In particular `expired` is computed from today's local date on every read; the stored entry stays unsuppressed until a later explicit stage suppresses it as `expired`. A suppressed entry never becomes active again.

An entry has `entry_id` (`ful_` + 32 hex, random, stable), `task_id`, `source` (`recording_id`, `segment_id`), `change_key`, `evidence_key` (opaque `fev_` fingerprint), `due_date`, `staged` (`at`, `local_date`, `overdue_days`, `due_within_days`), `basis` (revision numbers), `status`, `status_reason`, `checked_local_date` and `delivery: "not_implemented"`. It never contains task or transcript text, notes, names, recipients, tokens or audio.

`status` is one of:

- `staged`: the evidence is unchanged and the task still passes the gates today.
- `expired`: today is after `due_date + overdue_days` (staging again with a wider valid window suppresses it as `expired` and creates a new entry).
- `stale`: the evidence or gates changed in a way the triggers did not record (fail closed; staging again suppresses it as `evidence_changed`).
- `suppressed` (terminal; `status_reason` says why): `completed`, `review_changed` (review state or reviewed transcript revision changed), `due_changed` (due fields or due revalidation), `canceled` (any cancel or restore), `transcript_revised` (any correction or clear of the source segment), `recording_clock_corrected` (only for clock-dependent due dates), `evidence_changed` (e.g. the task's owner label was reassigned, also if later reassigned back) or `expired`. Database triggers set this when the event happens and it can never be cleared, so reopening, restoring or re-accepting a task never reactivates an old entry; stage it again to get a new entry. A task has at most one non-suppressed entry (database unique index).

How to stage and inspect (local, admin token only):

```sh
# 1. Accept the task (if not already), then poll for its current change_key, evidence_key and source segment.
curl -s -H "Authorization: Bearer $ADMIN" -X PATCH "$BASE/v1/admin/tasks/42" -d '{"review_state":"accepted"}' -H 'Content-Type: application/json'
curl -s -H "Authorization: Bearer $READ" "$BASE/v1/follow-ups"    # task_id 42: change_key, evidence_key, source.segment_id
# 2. Stage it with exactly those values (same window as the poll).
curl -s -H "Authorization: Bearer $ADMIN" -H 'Content-Type: application/json' -X POST \
  "$BASE/v1/admin/tasks/42/follow-up-ledger" \
  -d '{"change_key":"task-42:2026-12-05:accepted","evidence_key":"fev_<64 hex from the poll>","segment_id":7}'
# 3. Inspect.
curl -s -H "Authorization: Bearer $ADMIN" "$BASE/v1/admin/follow-up-ledger?task_id=42"
curl -s -H "Authorization: Bearer $ADMIN" "$BASE/v1/admin/follow-up-ledger/ful_<32 hex>"
```

Erasure: entries belong to their task. Recording-wide and per-segment erasure (and manifest replay) delete them with the task (counted under `tasks`), deleting a task cascades, and every stage or suppression bumps the recording's mutation counter, so an erasure preview made before it is stale. The v12 → v13 upgrade adds an empty ledger and changes no existing row.

### Usage report (`GET /v1/admin/usage/report`)

Admin scope only (401 without a token, 403 for `ingest`/`read`). It reads stored rows and changes nothing. It is not a quota: `budget_cap_enforced` and `is_quota` are always `false`, and nothing is limited, alerted on or blocked. `GET /v1/admin/usage` is unchanged.

**Parameters.** `from_date` and `to_date` are required, inclusive local dates spanning at most 366 days. Errors (422): `invalid_date_range` (from after to), `date_range_too_long`, `date_out_of_range` (0001-01-01 or 9999-12-31, whose day bounds cannot be computed), `incomplete_rate` (only some of the four rate parameters). `rate_per_audio_minute` is a plain non-negative decimal (up to 12 integer and 12 fractional digits; no sign, exponent, NaN or Infinity). `currency` is three uppercase letters. The rate is not stored; it is echoed back in `rate` with `"source": "request_parameter"`.

**Each period** has a `source` object and a `providers` list (one entry per provider/model).

`source` is grouped by server receive time:

| Field | Meaning |
| --- | --- |
| `recordings_received` | Recordings received in the period. |
| `recordings_duration_measured` / `recordings_duration_unknown` | Whether the worker has decoded the duration yet. Unknown ones are counted but not summed. |
| `source_decoded_ms` | Sum of decoded original durations. |
| `recordings_speech_measured`, `speech_kept_ms` | Speech that voice-activity detection kept, where measured. |
| `silence_removed_ms` | Decoded duration minus kept speech, only for recordings where both are known. |

`providers[]` is grouped by the time each call's outcome was recorded:

| Field | Meaning |
| --- | --- |
| `attempts_recorded`, `audio_ms_attempted` | Every recorded provider call (success or error) and its audio. |
| `succeeded`, `audio_ms_succeeded` | Calls with outcome `success`. Only this audio is priced. |
| `retryable_errors`, `permanent_errors` | Error outcomes. |
| `audio_ms_error_billing_unknown` | Audio of error calls. It is uncertain whether the provider received or billed it, so it is never priced and never added to the estimate. |
| `request_bytes`, `input_tokens`, `output_tokens` | Totals as reported; missing tokens count as 0. |
| `chunks_with_repeated_attempts`, `repeated_chunk_attempts`, `recordings_with_repeated_attempts` | Chunks with more than one recorded call in this period (normally retries after an error) and the extra calls. Retries are not reprocessing of finished work. |
| `chunks_succeeded_more_than_once` | Chunks with more than one successful call in this period, i.e. real reprocessing. Expected to be 0. |
| `estimated_cost`, `cost_status` | See below. |

**Cost.** `estimated_cost` is `{"amount": "<decimal string, 6 places, half-up>", "currency": "XXX"}` = successful audio minutes × the given rate, computed with exact decimal arithmetic. It is only produced for the exact `rate_provider`/`rate_model` pair (`cost_status: "estimate_successful_audio_only_not_actual_billing"`). Otherwise it is `null` with `cost_status` `unknown_no_rate_supplied`, or `not_billable_offline_provider` for the offline `fake` provider. It is an estimate, not actual billing.

**Limitations** (also returned in `limitations`): one recording can fall in different periods for `source` and `providers`; a call whose worker was lost before recording its outcome has no usage row and is not counted; repeated attempts are detected only when all rows for a chunk fall inside the requested range.

## MCP (`agentch mcp`)

`agentch mcp` runs a stdio JSON-RPC server that implements `initialize`, `ping`, `tools/list` and `tools/call`. It advertises protocol versions 2025-06-18, 2025-03-26 and 2024-11-05. Its tools include `search_transcripts`, `list_recordings`, `get_transcript`, `get_segment_context`, `list_task_candidates` and `list_follow_ups`. All of them are read-only and call the HTTP read API with `AGENTCH_READ_TOKEN`. `search_transcripts` accepts `order` (`time` by default, or `relevance`), which is passed through to `GET /v1/search`.

`list_confirmed_open_tasks` (inputs `limit` 1–100 and `offset` 0–10000) calls `GET /v1/tasks/confirmed-open`; see [Confirmed open todos](#confirmed-open-todos). Its description tells the client that only `owner_relation` `self` can be the user's and that a withheld due date must not be stated.

Schema 17 adds the `list_confirmed_people` and `search_confirmed_person` tools. The existing `search_transcripts` tool keeps its inputs and output; use `search_confirmed_person` to filter by the explicitly confirmed person. See [Confirmed people](confirmed-people.md).

Display-name search can match the same name in different recordings; it is not an identity lookup. Reassigning a source segment can also reassign a first-person candidate derived from that segment.
