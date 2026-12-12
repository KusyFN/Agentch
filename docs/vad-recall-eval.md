# Offline VAD recall benchmark (energy VAD vs. Silero via whisper.cpp)

**Opt-in experiment.** The production pipeline is unchanged; nothing in `agentch/` imports
`agentch/vad_recall_eval.py`. The tool reads local files only, never downloads, installs or
transmits audio, and never calls a transcription provider.

Priority: **preserve normal and quiet speech first**; cutting noise is secondary.

## Invocation

```sh
python scripts/vad_recall_eval.py --manifest /abs/eval/manifest.json \
  --vad-binary /abs/whisper.cpp/build/bin/whisper-vad-speech-segments \
  --vad-model  /abs/models/ggml-silero-vX.bin \
  [--thresholds 0.30 0.40 0.50] [--pads-ms 350 500] [--merge-gap-ms 1500] \
  [--threshold-flag=-vt] [--pad-flag=-vp] [--time-unit cs] [--timeout-seconds 120]

python scripts/vad_recall_eval.py --manifest ... --energy-only   # baseline only
```

Each candidate runs `BINARY -vm MODEL -f WAV <threshold-flag> T <pad-flag> PAD_MS`. Binary and
model must be absolute existing paths. macOS/Linux are supported. stderr is discarded; stdout is capped at 1 MB and lines
`Speech segment N: start = X, end = Y` are parsed (other lines ignored).

Constraints: thresholds 0.05–0.95, pads 0–2000 ms, merge gap 0–10000 ms. Exit 2 with a JSON
error on stderr for bad input, missing tool/model, non-zero exit, timeout or output overflow.

## Manifest

Clips must be 16 kHz mono 16-bit PCM WAV (≤ 600 s), no resampling, so both detectors see
identical samples. Times are integer ms on the clip's own timeline; see the module docstring.
`speech` = every labeled utterance; `quiet` ⊆ `speech`; `noise` and `ambiguous` must not overlap
speech. `split` is `dev` (tuning) or `holdout` (separate, noisy, used only for the gate).

## Metrics (per clip, pooled, and per split)

- `speech_recall`, `utterances_fully_missed`, `utterances_under_covered` (< `--covered-fraction`, default 0.9)
- `quiet_recall`, `quiet_fully_missed`, `quiet_under_covered`
- `retained_ms` / `retained_fraction` (cost), `noise_retained_ms` / `noise_retained_fraction`
- `ambiguous_retained_ms`, `unlabeled_retained_ms` — reported only

**Common timeline.** Tool segments are converted to ms, clipped to `[0, duration]`, then
neighbours separated by a gap `< --merge-gap-ms` are merged. The default (1500 ms) equals the
energy VAD's `min_silence_ms`, so retained-audio numbers compare like for like. A segment ending
more than 1 s past the clip end aborts the run (likely wrong `--time-unit`).

**Ambiguous regions** are conservative: retaining them is never penalised as noise, and they
never count toward recall. If unsure whether something is speech, label it `speech`.

## `near_silence_only` comparator (experimental; changes nothing in production)

Alongside `energy` and the Silero `candidates`, the output has a `near_silence_only` entry with the
same per-clip / pooled / by-split metrics and an advisory `gate`. It keeps **all** audio except
contiguous near-silent runs:

- Uses the same 30 ms RMS frames as the energy VAD, in original source time (integer ms).
- A frame is near-silent when its RMS is at or below an **absolute** level,
  `--near-silence-dbfs` (default -65, allowed -90..-55). No adaptive noise floor.
- Only runs of at least `--near-silence-min-run-ms` (default 1000, allowed 1000..60000) are cut,
  and `--near-silence-guard-ms` (default 450, allowed 450..5000) is kept on every side that borders
  ordinary signal. Sub-second gaps are always kept.
- A trailing partial frame is never judged silent (its level is computed zero-padded, which would
  bias it quiet); it is kept and treated as signal, so the run before it keeps its guard.

Interpretation: this measures how much could be dropped by removing only (near) digital silence.
In steady ambient sound (room tone, HVAC, traffic) it is expected to save little or nothing; that is
a valid result. Its high recall is **not** evidence of speech quality or of any VAD's quality.
Conversely, a VAD (energy or Silero) reporting no speech for a stretch does **not** mean that stretch
is silent: quiet speech, noise and music can all be audible while a VAD outputs zero regions. Only
the absolute-level check above treats audio as silence.

## Proposed promotion gate (advisory; reported as `gate`, changes nothing)

A Silero candidate is eligible for a later runtime proposal only if, on the **holdout** split:

1. zero fully missed labeled utterances,
2. zero fully missed quiet intervals,
3. pooled speech recall ≥ `--min-holdout-recall` (default 0.98), and
4. pooled speech recall ≥ the energy VAD baseline on the same holdout.

Only then compare `retained_fraction` / `noise_retained_fraction`. Among passing candidates,
prefer lower thresholds / larger pads when in doubt.

## Caveats

- Synthetic or small hand-labeled clips are **not proof of real-world quality**; a gate pass is
  a prerequisite for further review, not a promotion decision.
- Flags (`-vt`, `-vp`) and the printed time unit (assumed centiseconds) must be confirmed
  against the actual whisper.cpp build; upstream whisper.cpp may name the pad option
  `-vsp`/`--vad-speech-pad-ms`. Both are configurable (`--pad-flag`, `--time-unit`).
- The tool's own min-speech / min-silence defaults apply and are not controlled here unless
  passed via a custom build; results are specific to that binary and model version.
- Label boundaries are at ms precision; ±tens of ms label error affects `under_covered` counts.
