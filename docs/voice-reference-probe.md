# Voice reference extraction probe (Issue #66, library only, not wired in)

[日本語](voice-reference-probe.ja.md)

`agentch/voice_reference_probe.py` answers one question for one granted
[voice reference intent](voice-reference-intents.md): can the exact span it authorizes be read from the
recording's stored speech chunk and embedded right now, without the authorization changing meanwhile? The answer
is only a status. The probe is a step towards enrollment, not enrollment itself.

What this slice does **not** do:

- It returns no vector. The vector is computed in memory, checked, and discarded. Nothing is stored, encrypted,
  compared or logged, and nothing is written to the database or the filesystem.
- It adds no API route, CLI command, worker step, scheduler, migration, setting or model download. Nothing in
  Agentch calls it yet; only the tests do. Storing a reference later is a separate change with its own review.
- It never opens the original upload, never decodes a whole recording, and never accepts a path from a caller.
- It never computes or stores [WAV block commitments](wav-block-commitments.md). It only reads the commitments
  the streaming worker stored when it wrote the chunk, so no earlier chunk is attested after the fact.
- It is not enabled anywhere by default. The commitment capture (`AGENTCH_WAV_BLOCK_COMMITMENTS_ENABLED`) is off by
  default and is meant only for an [isolated synthetic canary](wav-block-commitments.md#isolated-synthetic-canary-before-real-enrollment).
  In a deployment without it, every chunk is unattested and every probe ends with `source_unattested`. With it,
  only chunks written after the worker started with it can pass.

## Usage

```python
from agentch.db import connect
from agentch.timeutil import utc_now
from agentch.voice_reference_probe import probe_reference_extraction

result = probe_reference_extraction(conn, settings, "vri_...", backend, clock=utc_now)
# ProbeResult(succeeded=True, code="succeeded") or ProbeResult(succeeded=False, code="source_changed")
```

`backend` is an `EmbeddingBackend` from [voice-span-embedding.md](voice-span-embedding.md), normally the pinned,
hash-checked sherpa-onnx backend. `conn` must not be inside a transaction. The result holds only `succeeded`
and `code`. It never includes the vector, samples, paths, ids or timings.

`derive_reference_embedding` runs the same steps and also returns the verified vector when every step passed. Its
only caller is the [enrollment library](voice-reference-enrollment.md), which seals the vector into the encrypted
store in the same operation.

## Steps

| Step | Check | Code on failure |
| --- | --- | --- |
| 1 | `AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED` is on. If it is off, nothing is read, even for an intent granted while it was on. | `feature_disabled` |
| 2 | The backend exposes a valid `ExtractorSpec`. | `invalid_backend` |
| 3 | In one read snapshot (no write lock), the intent with this exact id exists, and the fresh check of [voice-reference-intents.md](voice-reference-intents.md) passes at the current clock: active, not expired, still eligible, bound facts unchanged. | `intent_not_found`, `intent_not_usable` |
| 4 | The bound chunk row and its `audio_files` row belong to the intent's recording, are the chunk and file the intent names, are not deleted, have the intent's audio deadline, and contain the span. The stored `relative_path` is exactly `chunks/<recording_id>/<index:04d>.wav` (in-memory worker) or `chunks/<recording_id>/generation-<n>/<index:04d>.wav` (streaming worker). `n` has no leading zeros and is at most the job's `lease_generation`. Any other path is refused. | `source_not_canonical` |
| 5 | The stored `byte_size` equals the size the worker writes: 44 header bytes plus 2 bytes per sample. A chunk `[start_ms, end_ms)` holds samples `[start_ms × 16, end_ms × 16)` of the original timeline at 16 kHz. | `source_size_mismatch` |
| 6 | In the same snapshot and at the same clock reading, `load_chunk_commitments` reads the chunk's [writer-issued block commitments](wav-block-commitments.md). A chunk without live commitments is refused as unattested: every chunk of the in-memory worker, every chunk written before schema 19 or while the capture was off or failed, and every expired, deleted, purged or erased chunk. Commitments that do not decode, no longer match the live rows, or do not name exactly the grant's chunk, file, recording, chunk index, offsets and path, with a generation no later than the job's `lease_generation`, are refused. | `source_unattested`, `commitments_invalid` |
| 7 | Outside the snapshot, the file is opened from the audio root one path component at a time, relative to directory descriptors, with `O_NOFOLLOW`. The probe does not call `Path.resolve()` and reopen the result. A symlink anywhere below the audio root, a missing file, a file with multiple hard links or a non-regular file is refused. The opened file's size must equal the stored size. | `source_unavailable`, `source_size_mismatch` |
| 8 | The span is read through that same descriptor with `read_committed_span`. The header must be the canonical 16 kHz mono 16-bit header for the chunk's sample count. Each block that overlaps the span is read once and compared with its commitment, and the samples are cut from those same checked bytes. A same-sized canonical WAV installed before the open fails here. The file is never reopened, and unverified bytes are never used as a fallback. The read offset in the chunk is `intent start_ms − chunk start_ms`, an exact integer. Nothing is clamped. | `source_layout_mismatch`, `source_content_mismatch` |
| 9 | The backend runs with no database transaction open and receives only the verified samples. Silence, a backend error or an invalid vector is refused. | `extraction_refused` |
| 10 | The held descriptor and a fresh walk of the path must still show the same file: device, inode, size, modification time, change time, mode and link count. A replaced, removed or modified file is refused. | `source_changed` |
| 11 | The clock is read again, and steps 3 to 6 run again in a new snapshot. The result must be identical to the first one, commitments included. A revoke, an automatic end, the audio deadline passing, any change of the intent, chunk, file or job row, or commitments removed by deletion, purge or erasure is refused, and the computed vector is discarded. | `authorization_changed` |

Only database errors and interrupts such as `KeyboardInterrupt` propagate. Every other outcome is one of the codes
above. The codes are fixed strings. No result, exception message or log carries a digest, the commitment context,
a path, an id or audio values.

## Assumptions and limitations

- The probe passes `SpanQuality(speech_ms=span length, overlap=False, noisy=False)` to the extractor. The basis is
  the grant itself: the admin confirmed that only the linked person speaks in the whole span, and the preflight
  excluded overlapping segments. No automatic noise detector exists. The extractor's silence guard still applies.
- The audio root itself may be a symlink placed by the operator, as for `AudioStore`. Links below it are refused.
- A file changed and restored to identical metadata between two checks cannot be detected. The audio directory
  must be writable only by Agentch, as for the rest of the archive. Within the span's overlapped blocks the
  writer's commitments detect any change, including a same-sized canonical WAV installed before the first check.
  Blocks outside the span are not read or checked. Whoever can rewrite both the file and its commitment row
  defeats the check, so the database must also be writable only by Agentch.
- Commitments prove only that the bytes equal what the streaming worker wrote. They do not prove where the
  original upload came from, and chunks written without the capture are never trusted.

## Rollout and remaining requirements

Nothing is enabled by this slice. Before any reference can be enrolled, separate reviewed changes still need to:

1. read the commitment capture setting from the environment, and only after that, decide whether new
   recordings are captured by default; existing chunks stay unattested;
2. define encrypted storage, retention, revocation-driven deletion and export rules for reference vectors,
   since nothing persists a vector today. The proposed design and its open questions are in
   [voice-reference-reuse-policy.md](voice-reference-reuse-policy.md);
3. calibrate the extractor, block size and match thresholds on consented, non-production data, and add a
   noise and overlap detector instead of the asserted `SpanQuality`;
4. add any admin endpoint or worker step that calls the probe, with its own review.
- The probe needs `os.open` with `dir_fd`, `O_NOFOLLOW` and `O_DIRECTORY` (Linux and macOS). Without them it
  refuses with `source_unavailable`.

## Reusable reader pieces

- `agentch.wav_span.read_wav_span_from_descriptor(fd, start_ms, end_ms)` applies the rules of `read_wav_span` to a
  descriptor that the caller opened and still owns. It does not close the descriptor.
- `agentch.voice_embedding.embed_wav_span(pcm, start_ms, end_ms, span, backend)` embeds an already read span under
  the same rules as `extract_span_embedding`.

## Tests

`tests/test_voice_reference_probe.py` uses only synthesized WAV chunks and a stand-in backend. The chunks are
written by the real streaming worker with the commitment capture enabled, so every success runs end to end from
the writer's commitments through the grant to the verified span. It covers success on the first chunk and on a
later chunk at an offset (the samples must match the original timeline), the lease-generation layout, a foreign
or escaping path, an attested chunk moved to another canonical layout, symlinked files and directories,
hard-linked files, a missing file, size and header mismatches, the setting turned off after a grant, and a revoke,
expiry, row change or file replacement while the backend runs. For commitments, it covers chunks of the in-memory
worker and of the streaming worker with the capture off (unattested, and still without commitments afterwards), a
same-sized canonical substitute installed before the open, a missing row, flipped, malformed or borrowed digests,
a row naming another generation, commitments removed while the backend runs, and the end of the span: the last
overlapped block is checked, and the block after it is not read. Passing these tests says nothing about embedding
quality on real speech.
