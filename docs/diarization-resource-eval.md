# Long-timeline diarization resource measurement (manual, not wired in)

[日本語](diarization-resource-eval.ja.md)

`agentch/diarization_resource_eval.py` measures what the pinned sherpa-onnx diarizer costs on a
generated long timeline that is cut into bounded, overlapping windows: wall time, peak resident
memory and the exact number of model calls. It reuses the existing building blocks unchanged:

    generated PcmBlock stream -> agentch.pcm_windows -> diarization_window_eval.diarize_window
                              -> native engine loaded by agentch.diarizer_sherpa

The module is not used by the worker, API, MCP server or schema, and it changes no default,
flag or limit.

## Input and profiles

- The input is generated in memory: harmonic tones for three pseudo-voices, short pauses of
  exact zeros and long stretches of digital silence. No recorded or downloaded voice and no user
  file is used, and nothing is written to disk.
- Only two fixed profiles exist. Windows use the `pcm_windows` defaults (60 s windows with 4 s of
  overlap). The window counts below follow from the generator and the window layout alone; the
  tests and the workflow pin them. They are not measurements.

| Profile | Timeline | Content | Windows | All-silent windows (skipped, no model call) | Expected model calls | Wall budget |
|---|---|---|---|---|---|---|
| `control-5min` | 300 s | Tones in every window | 6 | 0 | 6 | 900 s |
| `timeline-60min` | 3600 s | Six 600 s cycles of 420 s tones and 180 s silence | 65 | 14 | 51 | 3000 s |

- Each profile runs in its own fresh child process. The engine is built by the unchanged
  short-recording factory (CPU provider, one thread).

## Model calls versus skipped silence

- A window whose samples are all zero is skipped before the model. Its row has kind
  `silent_skipped`, and its call time and turn count are `null`. No inference runs for it.
- Every other window is exactly one `engine.process` call, counted by a wrapper around the real
  engine. Its row has kind `model`.
- The summary fails when the counted calls disagree with the `model` rows, when the skip count
  disagrees with the `silent_skipped` rows, or, for a fully measured profile, when either count
  differs from the generator plan (`planned_model_calls`, `planned_silent`).
- The totals keep the timeline apart from the audio that reached the model:
  - `covered_timeline_seconds` is the timeline walked by fully measured profiles, including the
    skipped silent windows. It is not inference time.
  - `model_input_seconds` is the audio handed to the model. The overlap is counted twice.
  - `counted_model_calls` and `silent_windows_skipped_without_model` are the two window counts.
- `turns_total` only shows that results came back. It is not a quality measure.

## Bounds and outcomes

- A cooperative wall-clock budget is checked before each window, and a resident-memory cap
  (`--rss-abstain-mib`, default 3584 MiB, below the 4 GiB worker limit) after each window. The
  parent kills the child at the budget plus 300 s, and a CPU-time limit backs that up.
- Hitting any bound gives an `abstained` record that states how much of the timeline was covered.
  Partial numbers are never reported as a measured profile.
- Exit codes: 0 means `pass`, 2 means `abstained`, 1 means `fail`.

## Manual CI run

The measurement runs only when someone starts the **Diarization model smoke** workflow by hand
(workflow_dispatch) and chooses `resource_profile` = `control-5min` or
`control-5min-and-timeline-60min`. The default is `none`. Pull requests never run it; they run
the existing smoke unchanged.

The measurement is one extra step at the end of the smoke job and starts only if the smoke passed.
It downloads and builds nothing. It reuses the two model files that the smoke fetched and
verified, and the exact image that the smoke container ran.

Checks before the container starts:

- The run targets main and the checked-out commit equals the dispatched commit (`GITHUB_SHA`).
- The smoke container belongs to this run's Compose project and the `worker` service, exited with
  0 and used the diarization overlay. The image ID is taken from that container, and the image
  runs as `agentch`.
- Both model files still have mode 0444 and match the pinned SHA-256 digests. The module checks
  the digests again inside the container; `--require-real-engine` refuses to start without both.

Container settings (`docker run`, checked again with `docker inspect` afterwards):

| Setting | Value |
|---|---|
| Network | `none` (only `lo` inside) |
| User | uid 10001 (non-root) |
| Root file system | Read-only; `/tmp` is a 64 MiB tmpfs without exec; `/data` is an empty read-only tmpfs, not a volume |
| Privileges | All capabilities dropped, `no-new-privileges` |
| Limits | 1 CPU, 4 GiB RAM without swap, 64 pids (the Compose worker defaults) |
| Ports | None |
| Mounts | Exactly the two model files, read-only; no Docker socket and no data volume |
| Environment | Identical to the image environment; no key, token or secret is added |
| Deadlines | `docker wait` at 1500 s (control) or 4800 s (both profiles); step 82 min; job 100 min (12 min without a resource run) |

After the container exits, the step fails if the kernel OOM killer stopped it, if the summary is
not `pass`, or if any profile's window, skip or call count differs from the expected value. The job summary
shows one row per profile: windows planned, counted model calls, silent windows skipped without a
model call, audio sent to the model, inference wall time, total wall time and peak `VmHWM`. The
cleanup step removes the container, the Compose project, its image and the model files. Nothing
is uploaded, cached or committed.

## Local run

Install Agentch with the `diarization` extra and use only the pinned models listed in
[the model smoke page](diarization-model-smoke.md):

    python -I -m agentch.diarization_resource_eval --profile control-5min \
        --segmentation-model /abs/segmentation.onnx --embedding-model /abs/embedding.onnx \
        --segmentation-sha256 <64 hex> --embedding-sha256 <64 hex> --require-real-engine

Linux readings (`VmHWM`, cgroup limits) are `null` on other systems.

## Output

One JSON object of bounded size with the overall `result`, `problems`, network interfaces, uid,
the totals above and one record per profile. Each record holds the window counts, one row per
window (`index`, `start_sample`, `end_sample`, `kind`, `call_seconds`, `turns`, `vmrss_kib`),
timings, resident memory readings, caps and the limits seen inside the process. No file path,
PCM, cluster number or label is printed.

## Not measured

- Speaker-separation accuracy. The input is synthetic tones without reference labels.
- The model cost of all-silent windows, because they never reach the model.
- Timelines longer than the profiles actually processed. Nothing is extrapolated.
- The production worker job path. This module is not wired into the worker.
- Real speech, GPU, multi-threaded inference and other CPU architectures.

## CI evidence

No run of this measurement has been recorded yet. Until a manual run passes, this page describes
the procedure, not results. Numbers from local runs are not Linux CI evidence.
