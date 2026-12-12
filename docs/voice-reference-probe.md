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

## Steps

| Step | Check | Code on failure |
| --- | --- | --- |
| 1 | `AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED` is on. If it is off, nothing is read, even for an intent granted while it was on. | `feature_disabled` |
| 2 | The backend exposes a valid `ExtractorSpec`. | `invalid_backend` |
| 3 | In one read snapshot (no write lock), the intent with this exact id exists, and the fresh check of [voice-reference-intents.md](voice-reference-intents.md) passes at the current clock: active, not expired, still eligible, bound facts unchanged. | `intent_not_found`, `intent_not_usable` |
| 4 | The bound chunk row and its `audio_files` row belong to the intent's recording, are the chunk and file the intent names, are not deleted, have the intent's audio deadline, and contain the span. The stored `relative_path` is exactly `chunks/<recording_id>/<index:04d>.wav` (in-memory worker) or `chunks/<recording_id>/generation-<n>/<index:04d>.wav` (streaming worker). `n` has no leading zeros and is at most the job's `lease_generation`. Any other path is refused. | `source_not_canonical` |
| 5 | The stored `byte_size` equals the size the worker writes: 44 header bytes plus 2 bytes per sample. A chunk `[start_ms, end_ms)` holds samples `[start_ms × 16, end_ms × 16)` of the original timeline at 16 kHz. | `source_size_mismatch` |
| 6 | Outside the snapshot, the file is opened from the audio root one path component at a time, relative to directory descriptors, with `O_NOFOLLOW`. The probe does not call `Path.resolve()` and reopen the result. A symlink anywhere below the audio root, a missing file, a file with multiple hard links or a non-regular file is refused. The opened file's size must equal the stored size. | `source_unavailable`, `source_size_mismatch` |
| 7 | The span is read through that same descriptor. The WAV must be the canonical 16 kHz mono 16-bit layout and declare exactly the chunk's sample count. The read offset in the chunk is `intent start_ms − chunk start_ms`, an exact integer. Nothing is clamped. | `source_layout_mismatch` |
| 8 | The backend runs with no database transaction open. Silence, a backend error or an invalid vector is refused. | `extraction_refused` |
| 9 | The held descriptor and a fresh walk of the path must still show the same file: device, inode, size, modification time, change time, mode and link count. A replaced, removed or modified file is refused. | `source_changed` |
| 10 | The clock is read again, and steps 3 to 5 run again in a new snapshot. The result must be identical to the first one. A revoke, an automatic end, the audio deadline passing, or any change of the intent, chunk, file or job row is refused, and the computed vector is discarded. | `authorization_changed` |

Only database errors and interrupts such as `KeyboardInterrupt` propagate. Every other outcome is one of the codes
above.

## Assumptions and limitations

- The probe passes `SpanQuality(speech_ms=span length, overlap=False, noisy=False)` to the extractor. The basis is
  the grant itself: the admin confirmed that only the linked person speaks in the whole span, and the preflight
  excluded overlapping segments. No automatic noise detector exists. The extractor's silence guard still applies.
- The audio root itself may be a symlink placed by the operator, as for `AudioStore`. Links below it are refused.
- A file changed and restored to identical metadata between two checks cannot be detected. The audio directory
  must be writable only by Agentch, as for the rest of the archive. The probe does not use per-chunk content commitments, so it cannot attest that a same-sized canonical WAV installed before its first check is the original chunk. [wav-block-commitments.md](wav-block-commitments.md) describes the commitments, their opt-in capture for newly streamed chunks (off by default) and the remaining step of using them here.
- The probe needs `os.open` with `dir_fd`, `O_NOFOLLOW` and `O_DIRECTORY` (Linux and macOS). Without them it
  refuses with `source_unavailable`.

## Reusable reader pieces

- `agentch.wav_span.read_wav_span_from_descriptor(fd, start_ms, end_ms)` applies the rules of `read_wav_span` to a
  descriptor that the caller opened and still owns. It does not close the descriptor.
- `agentch.voice_embedding.embed_wav_span(pcm, start_ms, end_ms, span, backend)` embeds an already read span under
  the same rules as `extract_span_embedding`.

## Tests

`tests/test_voice_reference_probe.py` uses only synthesized WAV chunks written by the test worker and a stand-in
backend. It covers success on the first chunk and on a later chunk at an offset (the samples must match the
original timeline), the lease-generation layout, a foreign or escaping path, symlinked files and directories, hard-linked files, a
missing file, size and header mismatches, the setting turned off after a grant, and a revoke, expiry, row change
or file replacement while the backend runs. Passing these tests says nothing about embedding quality on real
speech.
