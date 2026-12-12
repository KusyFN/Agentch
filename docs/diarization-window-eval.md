# Offline multi-window diarization evaluation (v0.2, not wired in)

`agentch/diarization_window_eval.py` + `scripts/diarization_window_eval.py` run one
**generated validation WAV** through the existing v0.2 building blocks end to end:

    validated WAV -> PcmBlock -> pcm_windows -> engine per window -> diarization_window_links

It changes no worker, API, MCP, schema, default or the short-recording adapter
(`agentch.diarizer_sherpa` is reused unchanged to load the native engine).

## Input rules

* **Only programmatically generated validation audio.** Do not run it on real
  conversation recordings. `scripts/generate_diarization_eval_wav.py` writes a
  deterministic tone fixture (no human voice).
* 16 kHz, mono, 16-bit uncompressed PCM WAV; regular file (symlinks rejected).
  Format, file size and declared length are checked before any model load or inference.
* At most 180 s (`--max-seconds`, ceiling 180). Window 1–180 s (default 60), overlap at most
  half a window (default 4). A truncated file fails at EOF and produces no report.
* Models only by explicit absolute paths (`--segmentation-model`, `--embedding-model`);
  nothing is downloaded and no environment variables are read for them.

## Execution

Model load and inference run in a separate child process under a wall-clock timeout
(`--timeout-seconds`, default 120, max 600; plus a CPU rlimit backstop). Child stderr is
discarded; the parent stops the child if its stdout exceeds 64 KiB. Run from an
installed Agentch checkout (for example, with the optional `diarization` extra installed).

    mkdir -p /tmp/agentch-eval
    python scripts/generate_diarization_eval_wav.py /tmp/agentch-eval/synthetic.wav
    python scripts/diarization_window_eval.py --wav /tmp/agentch-eval/synthetic.wav \
        --segmentation-model /abs/segmentation.onnx --embedding-model /abs/embedding.onnx

## Output

One JSON object containing only counts and original-timeline sample offsets: per window
`[start_sample, end_sample)` (half-open), `first_new_sample`, `is_tail`, turn and cluster
counts; per adjacent pair the overlap range, number of links, unlinked cluster counts and
a status (`linked` / `partial` / `unknown` / `no_active_overlap`). The last status
means neither side has a detected turn in the shared samples, or there is no overlap.
No file paths, cluster numbers, labels, transcript text, PCM or embeddings are printed or written. All windows share one random
same-recording scope that is never printed; nothing links across recordings.

Turn times are converted from the engine's window-relative seconds directly to samples
(`round(s * 16000)`) after the short adapter’s conservative millisecond-based validation;
only the final offset conversion is sample-based.

## Recording-local anonymous speaker timeline preview

`agentch/diarization_recording_timeline.py` gets each window's links from the unchanged
`link_adjacent_windows` once and builds a preview timeline for the run. The report adds one
`speaker_preview` object containing counters only: `covered_samples`, `segment_count`,
`candidate_count`, `linked_nodes`, `unlinked_nodes`, and sample counts for silence,
candidates and three kinds of unknown audio (`unlinked`, `overlap`, `disagreement`). Every
existing field stays as it was. Candidate IDs, cluster numbers and segments are never printed.

How it works:

* Windows must come from one scope and be consecutive. The first window must start at
  sample 0. Windows must be contiguous (no gap) and no sample can fall in three windows.
  The preview fails closed with no report on malformed geometry, mixed scopes, skipped
  windows, links to clusters that are not active, or a cluster that is linked twice.
* A chain is a run of confirmed links between directly adjacent windows. Each chain with
  two or more nodes is one anonymous candidate. A cluster with no confirmed link is
  `unknown`, even within its own window. Silence, ambiguous overlaps and missed links break
  a chain. Chains are never joined across those breaks or across recordings.
* Each sample is labelled exactly once. Window *i* covers `[first_new_i, end_i)` and
  therefore includes its overlap with the next window. If two or more clusters are active at
  once, the sample is unknown. In the overlap, both windows must agree: both silent, or one
  linked cluster each. Any other overlap sample is `disagreement`, so one window cannot
  decide the label by itself.
* Limits: at most 180 windows (the harness ceiling) and 50,000 segments. Window turn and
  cluster limits come from `diarization_window_links`. The preview uses no dense
  per-sample arrays and holds metadata for at most two windows at once. Candidate IDs exist
  only inside one preview object. No audio, embeddings or names are stored.

What the counts do not mean: `candidate_count` is not a count of people. One voice can split
into several candidates, and the conservative link rule cannot prove that two candidates
belong to different people. A candidate is not an identity either. These are counts from
synthetic data, not accuracy estimates.

Next integration step (not done here): map candidates to transcript segments or task
owners. That needs a product decision, evaluation on real recordings with consent, and an
identity and retention design. The worker, API, MCP, DB and defaults are unchanged.

## Limitations

* No quality claim. A link on synthetic tones only shows the plumbing works; it says nothing
  about real speaker separation. The synthetic Japanese spot check below is not a quality benchmark.
* The bundled tests use a fake engine (oracle over authored constant-amplitude PCM); the
  real-model test is skipped unless `AGENTCH_EVAL_SEGMENTATION_MODEL` and
  `AGENTCH_EVAL_EMBEDDING_MODEL` are set.
* The [Linux model smoke CI](diarization-model-smoke.md) also runs this harness, installed in
  the offline worker image, on an 18 s generated WAV (layout, sample accounting, and silent-overlap checks).
  It counts as Linux evidence only after a passing workflow run.
* Only directly adjacent windows are linked. The speaker timeline preview above chains those
  links inside one run, but it does not produce recording-wide speaker labels.
* The timeout bounds wall-clock time but not memory; there is no RSS limit on the child.

## Synthetic Japanese spot check

On macOS with sherpa-onnx 1.13.7 and the pinned models documented in
[the Linux model smoke test](diarization-model-smoke.md), the offline harness ran with
12-second windows and 4 seconds of shared context. Only generated Japanese speech
(two system TTS voices) and digital silence were used. No recordings were saved to
the repository, and no cloud transcription provider was called.

- About 25 s: one matched boundary, one active boundary left unknown.
- About 24 s, with silence in the first shared interval: no active overlap there,
  and one matched boundary later in the recording.
- About 125 s (five repeats of the first fixture): 16 windows. The harness emitted
  11 candidate links across 10 of 15 boundaries. The other five had either no detected
  activity in the overlap (three) or uncertain matching despite detected activity (two).
  Multiple candidate links at one boundary count as separate pairs.

Running that 125 s fixture through the preview covered all 2,007,205 samples exactly once
and returned nine disconnected candidates from the two generated voices. The count is a
measure of separate supported chains, not of distinct speakers.

These are observations from one generated fixture, not precision/recall estimates.
No recording-wide speaker labels or worker integration are produced by this harness.
