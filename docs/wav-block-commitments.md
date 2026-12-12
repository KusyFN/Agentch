# WAV block commitments (Issue #66, library only, not wired in)

[日本語](wav-block-commitments.ja.md)

`agentch/wav_block_commitments.py` records what a finished speech chunk contained, so that a later step can check
that the bytes it reads are those bytes. It addresses the gap left by the
[voice reference probe](voice-reference-probe.md): the probe can show that the opened file is the one the database
names and that it did not change while open, but it cannot tell the original chunk apart from a same-sized
canonical WAV installed before the first open.

What this slice does **not** do:

- Nothing in Agentch calls it. No worker step, API route, CLI command, setting, table or migration is added, and
  the probe still uses the plain reader.
- It stores nothing. Commitments exist only in memory in the caller. No digest is logged, returned by an endpoint
  or written to the database or the filesystem.
- It does not prove where audio came from. See [What a match proves](#what-a-match-proves).

## Usage

The example uses placeholder values only.

```python
from agentch.wav_block_commitments import commit_wav_blocks, read_committed_span

# Right after the chunk writer has closed the file, through a descriptor the caller holds:
commitments = commit_wav_blocks(fd, expected_samples=chunk_samples, context=chunk_context)

# Later, through a descriptor bound to the same database row:
span = read_committed_span(fd, commitments, expected_samples=chunk_samples, context=chunk_context,
                           start_ms=local_start_ms, end_ms=local_end_ms)
# span is an agentch.wav_span.WavSpan and can go to voice_embedding.embed_wav_span.
```

`expected_samples` is the chunk's sample count from the caller's own record (`end_ms × 16 − start_ms × 16`, as the
chunk writers compute it). `context` is 1 to 256 bytes that identify the chunk unambiguously, for example
length-prefixed recording id, chunk index, audio file id and lease generation. Both functions use `os.pread`, so
they neither move nor close the caller's descriptor.

## Format (version 1)

The chunk's PCM is cut into fixed blocks of `block_samples` samples, counted from the first sample of the chunk.
The block size is 1 to 4 seconds (16,000 to 64,000 samples) and is 2 seconds by default. The last block holds
the remainder and may be shorter.

Each block digest is SHA-256 (`hashlib`) over these fields in order:

| Field | Encoding |
| --- | --- |
| Domain | the 32 bytes `agentch.wav-block-commitment.v1\0`, used for nothing else |
| Format version | `u16`, value 1 |
| Sample rate | `u32`, value 16000 |
| Total samples of the chunk | `u64` |
| Block size in samples | `u32` |
| Block index | `u64`, from 0 |
| Samples in this block | `u32` (shorter only for the last block) |
| Context length | `u16` |
| Context | the caller's bytes |
| PCM | the block's bytes exactly as stored (little-endian int16) |

All integers are little-endian. The 44-byte WAV header is not hashed. With the sample count fixed, it has no free
field, so it is compared byte for byte with the header that the chunk writers produce
(`canonical_header(total_samples)`).

`BlockCommitments.encode()` gives the following bytes, and `BlockCommitments.decode()` accepts only those bytes:

| Offset | Field |
| --- | --- |
| 0 | magic `AWBC` |
| 4 | format version, `u16` |
| 6 | sample rate, `u32` |
| 10 | total samples, `u64` |
| 18 | block size in samples, `u32` |
| 22 | block count, `u32`, must equal `ceil(total / block size)` |
| 26 | block-count digests of 32 bytes, in block order |

The encoded form holds no context. The context must be supplied again from the caller's own record. Decoding checks
the exact length against the declared block count before it slices anything, and refuses inputs longer than
`MAX_ENCODED_BYTES` (26 + 64,800 × 32 bytes, the count for 18 hours of 1-second blocks). `repr()` of the
commitments does not show the digests.

## Checks and error codes

Every refusal raises `BlockCommitmentError` with one fixed `code`. Messages never contain paths, digests, context
or audio.

| Code | Meaning |
| --- | --- |
| `invalid_request` | A bad argument: context, block size, sample count, descriptor, or a span that is empty, longer than 15 s or past the end of the chunk. Spans are never clamped. |
| `malformed_commitments` | The commitments are not a valid version-1 structure: unknown magic or version, wrong sample rate, block size outside 1 to 4 s, wrong digest count or size. |
| `source_unavailable` | The descriptor is not a readable regular file. |
| `layout_mismatch` | The file size, the header or the length recorded in the commitments differs from `expected_samples`, or the file is truncated. |
| `source_changed` | The file's identity, size or times changed while the commitments were being made. |
| `content_mismatch` | An overlapped block differs from its digest. This includes a block moved to another position, commitments made for another chunk or under another context, and a block size relabelled after the fact. |

`read_committed_span` reads every block that overlaps the span in one bounded read and compares all their digests
in constant time, without stopping at the first difference. Only then does it copy the span's samples out of those
same bytes and return them as a read-only array. It never checks first and reads the file again afterwards.

## What a match proves

- A match proves only that the overlapped blocks read now equal the blocks read when the commitments were made,
  under the same context. Bytes outside the overlapped blocks are neither read nor checked.
- It proves nothing about where the audio came from. Commitments made from a file that was already replaced commit
  to the replacement. Recordings written before commitments existed are not trusted retroactively (no backfill).
- The check is only as strong as the place the commitments are kept. Whoever can rewrite both the file and its
  commitments defeats it. Storing them where a worker or database lease protects them is future work, and this
  helper on its own does not guard a writable database.
- The caller must make the commitments while it holds the exact descriptor of the file the writer just closed, and
  must later read through a descriptor bound to the same row (as the probe does).

## Why blocks rather than one digest per chunk

Chunks are up to 10 minutes long by default (`AGENTCH_VAD_MAX_CHUNK_MS`), which is 19.2 MB of PCM, while a voice
reference span is at most 15 seconds.

| | One digest per chunk | Blocks (this module, 2 s default) |
| --- | --- | --- |
| Bytes read to check one span | the whole chunk, 19.2 MB for 10 minutes | the span plus less than one block on each side, at most 608,000 bytes |
| Memory to return checked samples | either the whole chunk, or a streaming pass that keeps only the span (bounded, but still reads everything) | at most the covered blocks |
| Stored per 10-minute chunk | 32 bytes | 300 digests, 9,626 bytes encoded |
| Changes detected | anywhere in the chunk | only inside overlapped blocks |

A single digest is stricter, but every check reads the whole chunk, and a check that also returns the samples must
either keep the chunk in memory or keep the span while hashing everything. Blocks keep both reading and memory
proportional to the span. Bytes outside the span are not used for the embedding, so not checking them is acceptable
for this purpose. A Merkle tree would only shorten the stored list, and a few kilobytes per chunk do not need
that.

## Incremental plan

Each step is a separate change with its own review.

1. Define the context as a versioned, length-prefixed encoding of recording id, chunk index, audio file id, lease
   generation and chunk start and end.
2. Make commitments in the worker right after each chunk is closed, through the descriptor of that file. The writer
   could also hash the bytes as it writes them, and this module would then serve as the reference for that path.
3. Store the encoded commitments with the chunk's `audio_files` row, in the same transaction and under the same
   lease generation check, and delete them together with the chunk on retention or erasure.
4. Switch the probe to `read_committed_span`. A chunk without commitments, including every existing recording, is
   refused rather than trusted.

## Tests

`tests/test_wav_block_commitments.py` uses only synthetic random PCM written by `write_wav_slice`. It covers exact
samples for 1-, 2- and 4-second blocks, including spans through the shorter last block; the encoded round trip; a
same-sized canonical replacement that the plain reader accepts; a changed byte inside the span, just before and after
it, and at both ends of the overlapped blocks; a changed byte just outside them (accepted, as documented); a changed
header; reordered blocks and reordered digests; another context, another chunk and a relabelled block size; length
mismatches and truncation; malformed encodings and structures; one-pass bounded reads; and the fact that the
returned samples come from the checked bytes even if the file is overwritten right after the read.
