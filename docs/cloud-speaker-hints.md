# Chunk-local speaker hints from `gpt-4o-transcribe-diarize` (opt-in, experimental)

Status: first slice, **opt-in only, not deployed to production**. The default production path
(`gpt-transcribe`, `response_format=json`, no speakers) is unchanged.

> **Model lifetime.** The provider has announced that `gpt-4o-transcribe-diarize` shuts down on
> **2027-02-26**. Do not build workflows that depend on it past that date. After shutdown, requests
> fail with a provider error; the worker classifies it with the existing retry rules (normally a
> permanent failure for admin review), and the default model keeps working.

## What it does

Set both of these for the worker (and do not set a local diarizer):

```sh
AGENTCH_TRANSCRIPTION_PROVIDER=openai
AGENTCH_OPENAI_MODEL=gpt-4o-transcribe-diarize
```

The worker then sends **one request per chunk** (the same chunks as the default mode, no second pass)
with `response_format=diarized_json` and `chunking_strategy=auto`. It reuses the existing
`OPENAI_API_KEY` / `OPENAI_API_KEY_FILE`; nothing about key handling changes. No language hint and no
`known_speaker_names` / `known_speaker_references` are sent. No separate reference clips or user-assigned names are added to the request. Just like in
ordinary cloud transcription, the uploaded recording itself can contain identifying information.

Each segment in the response becomes a transcript segment. When the provider attributed it to a speaker,
the segment gets a **chunk-local** speaker hint, shown in read views, search results and MCP as:

```json
"chunk_speaker": {"scope": "chunk", "chunk_index": 1, "ordinal": 1, "key": "c1-s1",
                  "source": "openai_diarized_json", "identity": false}
```

`chunk_speaker` is `null` for every segment in the default mode and for unattributed segments.

## What it does not do

- **No stable speakers across chunks or recordings.** The provider labels speakers per request. Label `A`
  in chunk 0 and label `A` in chunk 1 can be different people, so Agentch never treats them as one:
  the raw label is replaced with an ordinal (`1`, `2`, …) by order of first appearance in that one
  response, and the key includes the chunk index. The model doesn't provide stable cross-recording
  speaker identities.
- **No recording-level labels, names, owners or identities.** `segments.speaker_label`, the `speaker`
  block, `recording_speakers`, task owners, `relation_to_owner` and `diarization_status` stay exactly as
  in the default mode (unknown / `not_attempted`). Search filters `speaker_label` and `speaker_name`
  ignore chunk hints.
- **No identity matching.** There is no voiceprint, embedding or cross-chunk merge in the worker, API or MCP. The
  only exception is the default-off operator review of one hint described below, which never merges or writes.

## Validation (whole response rejected, never partially used)

A malformed answer fails the job without automatic retry (the request was already processed and may be
billed), and nothing from that chunk is stored. Rejected: missing `text` or `segments`; a time that is
not a number, negative, non-finite or far out of range (checked before arithmetic, so huge values
cannot overflow); a reversed span; speech with zero duration; a segment starting outside the chunk or
ending more than 0.5 s after it; a segment starting before the previous one; a speaker label that is not
a short plain token (`[A-Za-z0-9_-]{1,32}`); more than 2000 segments or 26 speakers per chunk; a reported
`duration` more than 1 s away from the chunk length; `text` and segments disagreeing about whether
anything was said. A silent chunk (empty `text`, no speech segments) is valid.

**Overlapping speech** (a segment starting more than 20 ms before an earlier one ends) is kept with its
text and times, but **both overlapping segments are stored without a speaker**. Agentch does not guess
who said the overlapping words.

Chunks are at most 600 s (`AGENTCH_VAD_MAX_CHUNK_MS` above that is rejected in this mode), and a chunk
file above the endpoint's 25 MB limit is refused before anything is sent.

## Configuration that is rejected at start

- A model name that starts with `gpt-4o-transcribe-diarize` but is not exactly it.
- The diarized model with `AGENTCH_TRANSCRIPTION_PROVIDER=fake`.
- The diarized model together with `AGENTCH_DIARIZER=sherpa-onnx`: the local diarizer would describe the
  same transcript with a second, conflicting speaker source. The worker also refuses this combination.

## Storage, restart and erasure

Hints are stored in `segment_chunk_speakers` (schema 16), one immutable row per segment with ids and the
ordinal only, written in the same transaction as the chunk's segments and `transcribed` status. A worker
restart therefore keeps completed chunks and their hints and never resends them. Upgrading a schema 15
archive adds the empty table and changes no existing row. Segment and recording transcript erasure delete
the rows together with their segments.

## User-controlled correction

A hint is evidence, not a decision. To confirm who spoke, an admin assigns a recording-level label with the
existing `PUT /v1/admin/recordings/{id}/segments/{segment_id}/speaker`, and names it with the existing
rename endpoint. Assigning one segment never propagates to other segments with the same hint key.

## Operator review of one hint (default-off pilot)

The default-off local operator pilot can propose a confirmed person for one span of one hinted segment:
`agentch voice-reference-pilot chunk-hint-candidate` ([pilot guide, step 6b](voice-reference-pilot.md)). It addresses a
hint only by the exact recording, chunk index and ordinal, never groups equal keys across chunks, never reads segment
text, compares only against consented local references, and writes nothing. Its answer is a proposal for that one
segment; an admin still decides through the segment speaker assignment above.

## Future portable interface (not implemented)

A later provider-independent interface should keep person names, attributes and confirmed matches
**local** in Agentch: the provider only returns anonymous per-request groupings, and any mapping from a
grouping to a person is an explicit, reversible admin action stored locally. Sending voice references or
names to a provider would need a separate design and consent review.

## Not verified

The request and response match the documented [OpenAI diarization API](https://developers.openai.com/api/docs/guides/speech-to-text#speaker-diarization). Automated integration tests use mocked HTTP with synthetic audio, not the live provider.
Accuracy, Japanese quality, provider limits, billing and the behaviour of real overlapping speech are
unmeasured.
