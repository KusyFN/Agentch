# Restarting the streaming worker on generated audio

For a local, credential-free reproduction of #18, use the checkout with the
project dependencies, Python 3.11+ and FFmpeg. Run one measurement at a time
with assertions enabled. Nothing in these commands targets a running service.

```sh
python -m pytest -q tests/test_worker_restart_benchmark.py tests/test_streaming_checkpoint.py
for hours in 1 12 18
do
  python -m scripts.benchmark_worker_restart --hours "$hours" --scenario steady --vad-mode energy
  python -m scripts.benchmark_worker_restart --hours "$hours" --scenario steady
  python -m scripts.benchmark_worker_restart --hours "$hours" --scenario resume
  python -m scripts.benchmark_worker_restart --hours "$hours" --scenario uncertain
done
for hours in 12 18
do
  python -m scripts.benchmark_worker_restart --hours "$hours" --scenario steady --split
  python -m scripts.benchmark_worker_restart --hours "$hours" --scenario resume --split
done
```

## What ran

Every ten minutes the 16 kHz source contains a normal 88 s tone, silence, a
two-second quiet tone starting at 120 s (about −63 dBFS RMS), then silence.
The example is sparse. A continuous conversation can exceed the default 512 MiB
derived-audio budget long before 18 h. No duration, storage or chunk limit was
raised. One Matroska/FLAC upload is compared with independent hour-long uploads
with distinct identities, trusted start times and their own local offsets.
This does not assign a session or infer that two files belong together.

A fresh process uses the production worker factory, the actual FFmpeg block
source, SQLite and a local fake transcription provider in a temporary archive.
Only an allowlist of environment variables reaches the child. Worker wall time
includes process startup, decoding, writing, database operations and simulated
transcription. It excludes fixture creation, intake, post-run verification,
waiting for a lease, network latency, cloud inference and speaker matching.
Each restart advances the child clock past the expired lease. The actual system
clock is unchanged. No external request is made.

For each source we check the trusted start, measured duration and every saved
segment against its chunk. Each quiet hit requires the complete two seconds
inside a single emitted WAV, with the expected RMS in every half-second at
the original offset. We compare the count and bytes of remaining WAVs with
the committed usage rows. The total is the stored audio size, not peak disk
use. Frame rounding and retained padding can vary at file boundaries.

## Where a restart resumes

- **During WAV writing.** Exit the first process after exactly half of the
  first file's second decode. FFmpeg is reaped but worker cleanup is skipped.
  The next process finds one valid analysis checkpoint and repeats the writing
  pass from zero for that file. It never adopts partial WAVs. If the analysis
  itself was incomplete, both passes start over (covered by the checkpoint tests).
- **After commit.** Exit the second process after it commits half of that
  file's responses. The third process reads the existing chunks and calls
  the fake provider only for the unsaved remainder. No further decode of this
  file occurs. With split inputs it still processes each untouched file normally.
- **Possible charge.** In a separate run exit between the first fake response
  and its database commit. One call happened, no result was saved. On lease
  expiry the new process must hold the job for admin review with no second
  call. Do not automatically requeue an uncertain request.

## Measurements

Local macOS arm64, Python 3.12.13, FFmpeg 9.0.2. One observation per combination,
with no service workload. RSS is the operating system's high-water mark, shown
separately for the Python worker and its FFmpeg children. The maxima across
processes are not a simultaneous total or a VPS capacity recommendation.

| Hours | Files | Mode | Run | Total s | Python MiB | FFmpeg MiB | Quiet tones kept | Calls | WAV bytes |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | energy | steady | 0.963 | 44.98 | 14.03 | 0/6 | 6 | 17,040,904 |
| 1 | 1 | preserve | steady | 0.970 | 45.36 | 14.00 | 6/6 | 12 | 17,617,488 |
| 1 | 1 | preserve | resume | 1.675 | 45.33 | 14.05 | 6/6 | 12 | 17,617,488 |
| 12 | 1 | energy | steady | 11.292 | 66.75 | 14.03 | 0/72 | 72 | 204,631,648 |
| 12 | 1 | preserve | steady | 11.428 | 66.78 | 14.11 | 72/72 | 144 | 211,568,256 |
| 12 | 1 | preserve | resume | 14.900 | 66.39 | 14.05 | 72/72 | 144 | 211,568,256 |
| 12 | 12 | preserve | steady | 13.957 | 45.53 | 14.11 | 72/72 | 144 | 211,409,856 |
| 12 | 12 | preserve | resume | 15.929 | 45.47 | 14.12 | 72/72 | 144 | 211,409,856 |
| 18 | 1 | energy | steady | 24.164 | 78.72 | 14.05 | 0/108 | 108 | 306,953,872 |
| 18 | 1 | preserve | steady | 25.348 | 78.94 | 14.11 | 108/108 | 216 | 317,359,584 |
| 18 | 1 | preserve | resume | 32.045 | 78.39 | 14.11 | 108/108 | 216 | 317,359,584 |
| 18 | 18 | preserve | steady | 26.068 | 45.42 | 14.12 | 108/108 | 216 | 317,114,784 |
| 18 | 18 | preserve | resume | 26.506 | 45.53 | 14.12 | 108/108 | 216 | 317,114,784 |

The interrupted totals include three processes. The last column below counts
only chunks remaining in the interrupted file. Later files in a split run
have their own normal decoding and requests in process 3.

| Hours | Files | Process 1 s | Process 2 s | Process 3 s | Repeated writing pass | Already saved | Remaining |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.950 | 0.612 | 0.113 | 1 h | 6 | 6 |
| 12 | 1 | 8.794 | 5.964 | 0.142 | 12 h | 72 | 72 |
| 12 | 12 | 0.913 | 0.714 | 14.302 | 1 h | 6 | 6 |
| 18 | 1 | 19.105 | 12.741 | 0.199 | 18 h | 108 | 108 |
| 18 | 18 | 1.092 | 0.825 | 24.589 | 1 h | 6 | 6 |

No completed run issued a duplicate request. Each 1, 12 and 18 h uncertain run
made one request, committed none, then held the job without decoding or resending.
The final quiet interval in the single 18 h preserve run ended within a saved
chunk at offset 64,322,460 ms, despite the removed silence.

## Rollback and gaps

The self-contained test removes its own temporary directory on normal exit.
Stop invoking it to roll it back. No worker setting or database schema changes.
For a separately configured worker, reverting `AGENTCH_VAD_MODE=preserve`
to `energy` affects future preprocessing only. Already published chunks are
not transcribed again. Real quiet or distant speech, background noise,
Auday uploads, VPS storage pressure, network retries and real billing cannot
be inferred from these figures.
