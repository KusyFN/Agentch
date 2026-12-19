# Voice reference operator pilot (Issue #66, local CLI, off by default)

[日本語](voice-reference-pilot.ja.md)

`agentch voice-reference-pilot` lets one operator, on the host that owns the archive, run the retained voice
reference steps by hand. It connects the existing library gates. It does not add a policy of its own:

| Step | Library it calls |
| --- | --- |
| `init` | [revocation witness](voice-reference-revocation-witness.md), then the [encrypted store](voice-reference-store.md) |
| `authorize-retention` | `ReferenceStore.register_consent` (consent B), after checking one named and confirmed [intent](voice-reference-intents.md) |
| `enroll` | [`enroll_reference`](voice-reference-enrollment.md) with the bounded local extractor |
| `candidate` | [`propose_speaker_candidate`](voice-speaker-candidate.md) with the [archive-checked store source](voice-reference-snapshot.md) |
| `chunk-hint-candidate` | `agentch.voice_chunk_hint_span`, then `propose_chunk_hint_candidate` with the same source (see 6b) |
| `review-recording` | Verify and screen short windows of a later recording using local models, then check their candidates together (see 6c). |
| `revoke-consent` | `RevocationWitness.publish_consent_revocation`, then `replay_stops` |
| `purge-references` | Checks deadlines and optional archive evidence, then publishes and replays individual ends only with `--apply`. |
| `replay` | `replay_stops` |

What it does **not** do:

- It adds no HTTP route, worker step, scheduler or background assignment. Nothing runs unless an operator types a
  command.
- It never links, names or relabels a speaker. `candidate` prints a proposal that an admin checks and, if correct,
  confirms through the existing link operation.
- It sends nothing over the network. Audio, vectors and the key stay on the host.
- It does not change any production default. Without a pilot config that says `"enabled": true` and
  `AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED=1`, every step except `revoke-consent`, `purge-references`, `replay` and `new-id` refuses
  before it touches a file.

## Before you start

- Install the optional extras: `pip install 'agentch[voice-references,diarization]'`. `diarization` provides
  sherpa-onnx for the embedding model. Agentch never downloads a model. Without a Python environment, build the
  optional Docker target instead: [pilot image](voice-reference-pilot-image.md).
- Put one embedding `.onnx` file in a directory that only you can write, and record its SHA-256
  (`shasum -a 256 model.onnx`).
- The archive must exist and run the current schema. The pilot never creates or migrates it.
- Intents are granted through the existing admin API, as before (`docs/voice-reference-intents.md`). The pilot does
  not grant or revoke intents.
- Use synthetic data until the pilot has been reviewed for real people. Do not test with real recordings or names.

## 1. Choose three separate directories

| Directory | Holds | Backup rule |
| --- | --- | --- |
| store directory | `voice-reference-store.sqlite3` | May be backed up with the archive. |
| witness directory | `voice-reference-revocation-witness.sqlite3` | A separate restore domain. Never restore it from a backup and never over a newer copy. |
| key directory | the 32-byte key file | Never in the same backup as the store. |

Every path must be absolute and free of symbolic links. On macOS, write `/private/tmp/...`, not `/tmp/...`. The
three directories and the archive data directory (`AGENTCH_DATA_DIR`) must be pairwise separate: none may lie inside
another. The parent of each directory must exist; `init` creates the last component with mode `0700`.

## 2. Write the pilot config

```sh
agentch voice-reference-pilot new-id store     # {"id": "vrs_..."}
```

```json
{
  "format": "agentch.voice-reference-pilot.v1",
  "enabled": true,
  "archive_data_dir": "/srv/agentch/data",
  "store_id": "vrs_<32 hex digits from new-id>",
  "store_dir": "/srv/agentch-voice/store",
  "witness_dir": "/srv/agentch-witness/witness",
  "key_file": "/srv/agentch-keys/voice/pilot.key",
  "key_id": "pilot-key-1",
  "embedding_model": {"path": "/srv/agentch-models/speaker.onnx", "sha256": "<64 hex digits>"}
}
```

Save it with `chmod 600` and make sure you own it. A config that someone else can write, a symbolic link, an unknown
key or an `archive_data_dir` other than the running `AGENTCH_DATA_DIR` is refused. The last rule keeps one config from
being used against another archive. `embedding_model.namespace` is optional.

## 3. Turn the pilot on and initialize

```sh
export AGENTCH_DATA_DIR=/srv/agentch/data
export AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED=1
agentch voice-reference-pilot init --config pilot.json --create-key
```

`init` creates the witness first and the store second. `--create-key` writes 32 random bytes with mode `0600` and
`O_EXCL`; it refuses an existing file and never prints the key. To use a key you already have, place it at `key_file`
(exactly 32 raw bytes, mode `0600`) and omit `--create-key`. `init` never reuses an existing store or witness.

## 4. Authorize retention for one exact source intent

Record outside Agentch who agreed, when and how. Then run:

```sh
agentch voice-reference-pilot new-id consent
agentch voice-reference-pilot authorize-retention --config pilot.json \
  --consent-id vrc_... --person-id per_... \
  --intent vri_... --confirm-intent vri_... \
  --expires-at 2027-06-30T23:59:59+09:00 \
  --purpose retain_reference --purpose suggest_for_human_review \
  --subject-consented
```

The pilot refuses unless `--confirm-intent` repeats `--intent` exactly, the intent is usable now, and the intent's
person is `--person-id`. Without `--subject-consented` it answers `explicit_consent_missing` and writes nothing. The
store then refuses a consent the witness ever stopped, an expired date, or another purpose. A retry with the same
values answers `changed: false`.

## 5. Enroll

```sh
agentch voice-reference-pilot new-id reference
agentch voice-reference-pilot enroll --config pilot.json \
  --intent vri_... --confirm-intent vri_... --consent-id vrc_... --reference-id vrr_...
```

One intent yields at most one reference. Enrollment checks the [witness](voice-reference-revocation-witness.md#compatibility-and-recovery)
before reading audio. The first new enrollment extends the witness. Check compatibility and recovery before
enrolling because older versions will refuse this file.

After an error or lost reply, run the same command with the same `--reference-id`. An existing reference returns
`already_enrolled`. If the reservation committed but the store write failed, only the same binding can retry.
Derivation still requires current authorization and consent. Enrollment replays missing stops first.

## 6. Ask for a candidate (read-only)

```sh
agentch voice-reference-pilot candidate --config pilot.json \
  --recording-id rec_... --label A --start-cs 120 --end-cs 520
```

The span must be 3 to 15 s long, lie inside one transcript segment of that slot, overlap no other segment, and come
from a retained chunk with writer commitments. A name is proposed only from references of at least two other source
recordings, and only while every reference's original intent is still usable. `candidate` writes nothing and does
not replay; if it answers `references_unavailable` after a restore, run `replay` first. The result shows
`requires_human_confirmation: true` and `calibrated: false`.

## 6b. Ask for a candidate for one chunk-local cloud hint (read-only)

A recording transcribed by the opt-in `gpt-4o-transcribe-diarize` mode has no recording slots (`--label`), only
chunk-local hints such as `c1-s2` ([cloud speaker hints](cloud-speaker-hints.md)). `candidate` therefore answers
`slot_not_found` for it. To review one hinted segment, name the exact recording, chunk index and ordinal of the
hint key `c<chunk-index>-s<ordinal>` and one span:

```sh
agentch voice-reference-pilot chunk-hint-candidate --config pilot.json \
  --recording-id rec_... --chunk-index 1 --ordinal 2 --start-cs 1450 --end-cs 1850
```

The provider numbers speakers per request, so ordinal 1 of chunk 0 and ordinal 1 of chunk 1 can be different people.
The query looks only at the named chunk: it never groups segments with an equal key, ordinal, provider label, speaker
order or text, and the answer concerns only the one segment it names (`segment_id`). Segment text is never read.

The span must be 3 to 15 s long, lie inside exactly one segment of that chunk that carries the hint, overlap no other
segment (attributed or not) and no erased segment, and lie inside the retained chunk with writer commitments. Fixed
codes in addition to those of `candidate`:

| Code | Meaning |
| --- | --- |
| `chunk_not_found` | The recording has no transcribed chunk with this index. |
| `hint_not_found` | The chunk has no hint with this ordinal (or it was erased with its segment). |
| `span_not_in_hint_segment` | No segment carrying this hint contains the whole span (for example a span from another ordinal, from another chunk, or across a speaker turn). |
| `hint_segment_ambiguous` | More than one segment carrying this hint contains the span. |
| `span_overlapped` | Another segment, or an erased segment, overlaps the span. |
| `source_not_canonical` | The span lies outside the chunk's attested bounds, or the chunk is not the retained canonical file. |
| `authorization_changed` | A hint, segment, speaker assignment, text revision, erasure, chunk or attestation changed while the span was embedded or references were checked. |

A successful answer looks like
`{"ok": true, "code": "candidate", "hint_key": "c1-s2", "segment_id": 42, "candidate_person_id": "per_...",
"requires_human_confirmation": true, "calibrated": false}`. Nothing is written. To act on it, an admin assigns that
one segment with the existing `PUT /v1/admin/recordings/{id}/segments/{segment_id}/speaker`; the proposal is never
copied to other segments with the same hint key.

## 6c. Review a later recording without choosing a speaker or time range

Keep the pilot isolated and use generated fixtures only. With the same synthetic
person explicitly linked and enrolled in two other recordings, try:

```sh
export AGENTCH_DIARIZER=sherpa-onnx
export AGENTCH_DIARIZER_SEGMENTATION_MODEL=/absolute/path/to/segmentation.onnx
export AGENTCH_DIARIZER_EMBEDDING_MODEL=/absolute/path/to/embedding.onnx
agentch voice-reference-pilot review-recording --config pilot.json --recording-id rec_... --limit 8
```

Set these variables only for the operator process. The embedding file must match
the pilot config and fingerprint. The local diarizer must allow at least 15 s.
Transcription and the worker's 300 s diarization cap are unchanged. The streaming
worker must have captured block commitments when writing the chunks. There is
no read from the original upload, provider call or retroactive attestation.

The archive opens read-only. Each segment, even without a label, is divided into
windows of at most 15 s. The offsets `start_ms` (inclusive) and `end_ms` (exclusive)
are relative to the original recording. Cite the returned recording ID, segment ID,
recording start (null if unknown) and this exact interval. Never extend a result
to a surrounding conversation. A human assignment (`manual`) takes precedence.
Only a provisional `candidate` includes a person ID. Short, weak, overlapping,
noisy or ambiguous speech can be `unknown`. See [the synthetic evaluation](speaker-screen.md)
for the high miss rate. No link, new reference, owner flag or notification is created.

Request 1–32 windows per page. Repeat with `--cursor` set to `next_cursor` until
it is null. On `stale_cursor` or `authorization_changed`, discard provisional results
and start again. Do not save or reuse old candidates. A page is a point-in-time
review, not a grant for a later action. On `references_unavailable`, check the
current archive intents, consent and restore state before retrying. After a
restore, replay published stops. An expired recording cannot be compared.

For an isolated replay, use the setup in [speaker-screen.md](speaker-screen.md),
install the `dev` and `voice-references` extras, then run
`AGENTCH_EVAL_SPEAKER_CLI=1 python -m pytest -q tests/test_voice_review_models.py`.
The real models process a selected synthetic phrase with fake transcription
and fixture labels. The test checks the suggestion and its disappearance
after revocation. This is a functional check, not an accuracy estimate.
To roll back, stop running the command, unset its three model variables and
follow step 7 for any test references you retained.

## 7. Revoke and replay

```sh
agentch voice-reference-pilot new-id stop
agentch voice-reference-pilot revoke-consent --config pilot.json \
  --consent-id vrc_... --confirm-consent vrc_... --stop-id vst_...
agentch voice-reference-pilot replay --config pilot.json
```

`revoke-consent` publishes the stop to the witness first, then tombstones every reference of that consent and
deletes their envelopes in the store. A retry with the same `--stop-id` is safe. These two steps also run when the
pilot is disabled, so stopping retention never waits for a switch. Run `replay` after a restart or after restoring
the store: a restored older store refuses every access until replay re-applies the stops.

Revoking consent does not end the archive intent. To end it, revoke the intent through the admin API. The
candidate step then refuses every set that still contains that reference.

## 7b. Remove expired or ended references

```sh
agentch voice-reference-pilot purge-references --config pilot.json
agentch voice-reference-pilot purge-references --config pilot.json --include-ended
```

Both previews show counts only. The earlier of the audio and retention consent deadlines applies, including
the exact deadline. No key, model or audio is read. The first command works without the archive. The second
also reads one archive snapshot for terminal intents (including corrections and reassignments) and whole
transcript erasures. An explicit source end takes precedence over an expiry in the reason counts.

Without an archive check, `missing_intents` is null. A missing intent alone could mean a restored archive.
If a segment or person was erased, verify the exact intent id in your independent registration record before
adding `--confirm-erased-intent vri_...` to the second command. This confirms only that missing intent.
Other missing rows still count as unresolved and block a candidate for any set that includes them. Deadlines still apply.

To commit, repeat the chosen command with `--apply`. It selects again at execution time and applies **all**
matching stops. Use `selected`, `applied` and `reasons` to check the counts. This is a separate operation from
the archive edit. Run it after edits and at expiry even if the pilot is disabled. No scheduler is installed.
After interruption or restore, run `replay` before previewing again. The first committed individual end extends
the [witness](voice-reference-revocation-witness.md#compatibility-and-recovery). Older readers refuse it.
Disable the pilot to roll back and keep the latest witness. Manage backups and residual pages separately.

## Output and exit codes

Successful steps print JSON with fixed codes, counts or review metadata. They never print a key, vector, path or name.

| Exit | Meaning |
| --- | --- |
| 0 | Allowed (`ok: true`) |
| 1 | A policy refused; see `code` |
| 2 | Refused config, path, key file, input, disabled pilot or storage failure. A stop may already be committed. See Known gaps. |

## Known gaps

- `init` can leave newly created empty directories or a new key file behind if a later step fails. Delete them or
  run `init` again without `--create-key`.
- After a published stop, a failed write can leave the store behind. Run `replay` before using the store.
- Archive edits block candidates immediately. Publish individual stops before restoring an older archive.
  A restore that hides an edit before publication can evade this check.
- The original `candidate` and `chunk-hint-candidate` commands rely on the operator to choose
  clean, single-speaker spans. Only `review-recording` checks the signal and local turns.
- For `chunk-hint-candidate`, the span is chosen by the provider's unverified grouping and time stamps. A provider
  error inside one segment (two voices under one ordinal, or a turn placed too late) is not detected. One query
  covers one span of one segment; there is no aggregation over several segments or chunks.
- Real conversations and long-running deployments remain untested. Regular tests use stand-ins,
  synthetic tones and isolated SQLite files. Step 6c includes an opt-in real-model check.
