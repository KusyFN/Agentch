# WAV block commitments (Issue #66)

[日本語](wav-block-commitments.ja.md)

`agentch/wav_block_commitments.py` records what a finished speech chunk contained, so that a later step can check
that the bytes it reads are those bytes. It addresses the gap left by the
[voice reference probe](voice-reference-probe.md): the probe can show that the opened file is the one the database
names and that it did not change while open, but it cannot tell the original chunk apart from a same-sized
canonical WAV installed before the first open.

The streaming worker can store these commitments for the chunks it writes (see
[Worker capture](#worker-capture-opt-in-off-by-default)). The capture is off by default and has no environment
variable yet.

What this does **not** do:

- Only the library-only [voice reference probe](voice-reference-probe.md) reads the stored commitments, and only
  tests call it. No API route, CLI command or MCP tool returns, accepts or mentions them.
- No digest is logged, returned by an endpoint or used as an identity of a recording, chunk, person or voice.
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
chunk writers compute it). `context` is 1 to 256 bytes that identify the chunk unambiguously. The worker capture
uses `ChunkCommitmentContext.encode()` (see [Context](#context-version-1)). Both functions use `os.pread`, so they
neither move nor close the caller's descriptor.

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
  commitments defeats it. The worker capture stores them only through the lease-fenced registration, which stops
  a stale or replaced worker, but nothing protects a database that someone else can write directly.
- The caller must make the commitments from the bytes it writes (`BlockCommitmentBuilder`) or while it holds the
  exact descriptor of the file the writer just closed (`commit_wav_blocks`). It must later read through a
  descriptor bound to the same row (as the probe does).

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

## Worker capture (opt-in, off by default)

`agentch/chunk_block_commitments.py` and the streaming path of `agentch/worker.py` store the commitments of new
chunks. `Settings.wav_block_commitments_enabled` turns this on and is `False` by default. It is deliberately not
read from the environment yet, so no deployment can switch it on by accident; only code that builds `Settings`
explicitly (the tests, or a later reviewed change) can. When it is off, the worker writes the same files as before
and stores no commitments.

### What gets commitments

Only chunks that the streaming worker writes into its own generation directory
(`chunks/<recording>/generation-<n>/<index>.wav`) get commitments. A lease generation has exactly one writer, and
an unregistered generation is never adopted.

The following chunks never get commitments, and a later enrollment step must refuse them:

- chunks written by the in-memory worker path (`chunks/<recording>/<index>.wav`); a later attempt of that path
  deletes and rewrites the shared directory, so it cannot give the same guarantee;
- chunks registered before schema 19, or while the capture was off; existing chunks are never recomputed;
- orphaned or older generation files;
- chunks whose capture failed (see [Failures](#failures)).

### How they are computed

During pass 2, each chunk writer hands every PCM byte string it writes to a `BlockCommitmentBuilder` for that
chunk. The builder computes the same digests as `commit_wav_blocks` from those bytes. The worker never reopens or
rereads the file to make commitments, so a file changed or replaced after it was written cannot become the
committed content. Hashing runs while the decoder streams, with no database transaction held, and keeps less than
one block of pending bytes per open chunk. A builder never raises while the writer writes; an inconsistency is
reported only when the builder finishes. A big-endian host is refused, because the `wave` module would byte-swap
the stored samples there.

### Context (version 1)

`ChunkCommitmentContext.encode()` is the commitment context. It holds no database id: the `audio_files` and
`chunks` ids exist only after the chunk was written and committed to, so a context that contained them would
depend on its own result. The stored row binds the ids instead.

| Field | Encoding |
| --- | --- |
| Magic | the 4 bytes `ACKC` |
| Context version | `u16`, value 1 |
| Recording id | `u16` length + ASCII (`rec_` + 32 hex) |
| Lease generation | `u64` |
| Chunk index | `u32` |
| Chunk start on the original timeline, ms | `u64` |
| Chunk end on the original timeline, ms | `u64` |
| Total samples of the chunk | `u64` |
| Relative path | `u16` length + ASCII, exactly `chunks/<recording>/generation-<n>/<index:04d>.wav` |

All integers are little-endian. The total sample count is computed from the offsets and must be 1 to
1,036,800,000 (18 hours). The encoding is at most 256 bytes.

### Storage, fencing and restart

Schema 19 adds the `chunk_block_commitments` table, with one row per chunk. A row holds the chunk id, the audio
file id, a copy of every context field, the block size and the encoded commitments. Upgrading from schema 18 adds
the table empty, and no existing row changes. An older build refuses to start on a schema 19 database. To roll
back, restore a schema 18 backup, which holds no commitments.

The worker stores the rows inside the transaction that registers the chunks. That transaction first updates the
job row under the claim's lease generation, which is the existing ownership check, and then inserts the file and
chunk rows. A replaced worker therefore stores nothing. A guard trigger refuses a row unless all of the following
hold:

- the row names the live pending chunk, its live chunk file, the same offsets and the exact generation path;
- the generation is that of the job's running claim;
- the recording's audio is not purged, and the recording has no erasure.

Rows cannot be updated.

After a restart, `load_chunk_commitments(conn, chunk_id, now_ms=now_ms)` reads one row. It rebuilds the context from the live
`chunks` and `audio_files` rows and returns `None` for a chunk without commitments or whose audio has expired. It raises
`BlockCommitmentError` when anything disagrees.

### Failures

Either every new chunk of a recording gets commitments or none does. Transcription is never blocked by the
capture.

- The capture cannot start or finish, for example because of a length mismatch or a big-endian host. The chunks
  are registered without commitments, and one warning with a fixed code is logged.
- The guard trigger or the context check refuses a row. A savepoint inside the registration transaction removes
  every commitment row of the recording, and the chunks are registered without commitments.
- Any other database error rolls back the whole registration, as before this change. The attempt is retried like
  any unexpected error, and its unregistered generation directory is removed.

### Retention, erasure and backups

Commitments are digests of private audio. They are removed together with that audio:

| Event | Commitments removed |
| --- | --- |
| A chunk file is marked deleted (`audio_files.deleted_at_ms`) | that chunk's |
| The recording's audio is purged | the recording's |
| The retention run finds the recording expired, even if a file deletion failed in that run | the recording's |
| Recording-wide transcript erasure | the recording's |
| Segment erasure | only those of the erased segment's chunk |
| Segment erasure manifest reservation without a chunk index | the recording's, because it cannot be scoped |
| A `chunks` or `audio_files` row is deleted | that chunk's (foreign key cascade) |

These are logical deletions. SQLite may keep the freed pages in the database file, its WAL file and the
filesystem until they are overwritten or the database is vacuumed. Backups taken earlier still contain the rows,
just as they contain the transcript and, depending on the backup, the audio. Restoring such a backup brings the
rows back. The retention run then removes them again for expired audio, but an erasure made after the backup
removes them from the restored database only when that erasure is applied to it again. Nothing here
guarantees secure erasure from storage media or from backups. Operators who need that must handle backup
retention and media sanitization themselves (see [retention operations](retention-operations.md)).

### Limits

- Pending bytes are less than one block (at most 128,000 bytes) per open chunk, and only one chunk is open at a
  time.
- Stored data is 26 bytes plus 32 bytes per block. With the default 2-second blocks, this is 9,626 bytes for a
  10-minute chunk, and the database refuses more than 2,073,626 bytes per row.
- The context is at most 256 bytes.

## Remaining steps

Each step is a separate change with its own review.

1. Done: the probe uses `load_chunk_commitments` and `read_committed_span`, in the same read snapshot that binds
   the intent to the chunk. A chunk without commitments, including every existing recording, is refused as
   `source_unattested` rather than trusted (see [voice-reference-probe.md](voice-reference-probe.md)).
2. Only after that integration has been reviewed for isolation, read the setting from the environment. Until then
   the capture stays off in every deployment.
3. Persisting a reference vector and calibrating the extractor are separate requirements, listed in
   [voice-reference-probe.md](voice-reference-probe.md#rollout-and-remaining-requirements).

## Tests

`tests/test_wav_block_commitments.py` uses only synthetic random PCM written by `write_wav_slice`. It covers exact
samples for 1-, 2- and 4-second blocks, including spans through the shorter last block; the encoded round trip; a
same-sized canonical replacement that the plain reader accepts; a changed byte inside the span, just before and after
it, and at both ends of the overlapped blocks; a changed byte just outside them (accepted, as documented); a changed
header; reordered blocks and reordered digests; another context, another chunk and a relabelled block size; length
mismatches and truncation; malformed encodings and structures; one-pass bounded reads; and the fact that the
returned samples come from the checked bytes even if the file is overwritten right after the read.

`tests/test_chunk_block_commitments.py` uses synthetic tones and random PCM only. It covers the following:

- the builder gives the same commitments as reading the written file, for every block size and piece size, and
  never raises while writing;
- the context encoding is unambiguous and bounded, and refuses the in-memory layout, another generation or
  another chunk;
- commitments stored by the enabled worker verify after a restart, and the chunk files stay byte-identical to the
  reference chunk writer's output, as they are with the capture off;
- the default is off and cannot be set from the environment;
- the in-memory path and chunks registered before enabling are never attested;
- a same-sized substitute and another chunk's commitments fail closed;
- a stale claim stores nothing, and the guard trigger refuses rows for another chunk, file, generation, the legacy
  path, a finished claim or a deleted file;
- a refused insert rolls back every commitment row while transcription completes, and an unexpected database
  error rolls back the whole registration;
- deletion, expiry (including a failed file deletion), transcript erasure and scoped segment erasure remove the
  rows;
- a schema 18 archive upgrades with an empty table;
- no digest appears in logs, API responses or the API, CLI and MCP sources.
