# Checking short voice suggestions on generated Japanese speech

Run this experiment on an isolated host, outside the worker. No recording, server,
credentials or reference database are required. It reads two local, pinned public
models and uses the macOS speech synthesizer to write temporary signals. It never
plays a recording or emits an embedding. Do not replace the fixtures with real voices.

## Replay

Use Python 3.11+ with `pip install -e '.[diarization]'`, FFmpeg on PATH and the
Japanese Kyoko, Flo, Eddy, Reed and Sandy voices available to `/usr/bin/say`.
Check model licenses first. Follow the [model smoke workflow](../.github/workflows/diarization-model-smoke.yml)
to obtain the local segmentation and embedding files and verify their SHA-256
digests. The script refuses a missing voice or unexpected file digest.

```sh
export AGENTCH_EVAL_SEGMENTATION_MODEL=/absolute/path/to/segmentation.onnx
export AGENTCH_EVAL_EMBEDDING_MODEL=/absolute/path/to/embedding.onnx
python -m scripts.evaluate_speaker_screen
python -m pytest -q tests/test_voice_screen.py tests/test_voice_match_preview.py
```

The script prints counts only. Synthesizer versions, installed voices and platforms
can change the counts. Do not tune a production threshold on these examples.

## Design

Each of four voices has two separate synthetic source clips at rate 170.
A fifth has no examples. Probe phrases differ from both enrollment phrases.
The first four and the next six run as separate sets at rates 155, 165, 175, 185
in rotation. Each phrase yields 15 trials.

- Two voices are distinct in this fixture. Two are close rivals. Score each
  against the entire gallery. A correct candidate, an incorrect ID and a missed
  candidate (abstention) are separate outcomes. Close rivals should be withheld
  even though this counts as a miss for a known voice.
- The unregistered voice, four equal-energy white-noise mixes and six equal-energy
  two-speaker mixes should all be unknown. Each mix of two voices uses different
  phrases. These are stress cases, not estimates of real noise or overlap rates.
- Repeat the two close trials with the **true** reference person removed. Do not
  add those trials to the sample size. They test an unregistered lookalike when a
  nearby competitor is missing.

The baseline assumes clean speech, as in a manually selected pilot span. The
screened run adds 3–15 s audio checks, at least 3 s of active frames and detected
speech, a clipping and relative noise-floor check, and exactly one local cluster
with sufficient coverage and no detected overlap. Uniform speech can be rejected.
A detector can miss real overlap. The gate never trims audio or changes transcript
timestamps.

The strict run adds a check after the normal two-recording support, similarity
and margin tests. For the winning person, average the pairwise cosine similarities
between their normalized recording directions. The average must meet the normal
similarity floor and the query must agree with the examples at least this well.
One recording still gets one vote, even with several clips. This can only
withdraw a suggestion. It cannot promote a runner-up. These rules are provisional.

## Local results

Apple silicon, Python 3.12, FFmpeg 9.0.2 and sherpa-onnx 1.13.7.
Each cell is **initial four phrases / additional six phrases**. The two sets
share voices and references and were inspected during development. The first
five rows total 60 / 90 probes. A false ID includes any candidate when the
desired result is unknown.

| Measure | Trials | Baseline | Screened | Strict |
| --- | ---: | ---: | ---: | ---: |
| Distinct voice, missed | 8 / 12 | 0 / 0 | 0 / 0 | 7 / 10 |
| Close voice, missed | 8 / 12 | 8 / 12 | 8 / 12 | 8 / 12 |
| Unregistered, false ID | 4 / 6 | 0 / 0 | 0 / 0 | 0 / 0 |
| Noise, false ID | 16 / 24 | 0 / 0 | 0 / 0 | 0 / 0 |
| Overlap, false ID | 24 / 36 | 10 / 14 | 0 / 0 | 0 / 0 |
| Same close voice without own references, false ID | 8 / 12 | 8 / 12 | 8 / 10 | 0 / 0 |

None of the three modes proposed the wrong ID for a known clean voice in this
fixture. Strict mode returned only 3 correct candidates for 40 known clean
utterances. The cost of abstention is substantial. Zero observed false IDs in
this small experiment is not a production error bound.

## Changing the number of confirmed examples

With the same model files and four additional Japanese system voices (Grandma,
Grandpa, Rocko and Shelley), run the following from the repository root.

```sh
python -m scripts.evaluate_reference_coverage
python -m pytest -q tests/test_reference_coverage.py
```

Each of the four enrolled voices starts with the original two phrases. Add one
new phrase at a time, at varied speeds, up to the pilot limit of five. All four
conditions use the same six new probe sentences and the same strict matcher.
Each condition covers 114 trials (24 clean, 30 unregistered, 24 noisy and 36
overlapping). The last row reuses the same 24 clean queries,
each time removing all examples of the true speaker. It counts as a separate
check, without increasing the number of independent queries.

| Measure | Trials | 2 examples | 3 examples | 4 examples | 5 examples |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distinct voice, correct candidate | 12 | 2 | 6 | 8 | 7 |
| Distinct voice, missed | 12 | 10 | 6 | 4 | 5 |
| Close voice, missed | 12 | 12 | 12 | 12 | 12 |
| Known clean voice, wrong person | 24 | 0 | 0 | 0 | 0 |
| Five unregistered voices, false ID | 30 | 0 | 0 | 0 | 0 |
| Noise, false ID | 24 | 0 | 0 | 0 | 0 |
| Overlap, false ID | 36 | 0 | 0 | 0 | 0 |
| True speaker removed, false ID | 24 | 0 | 0 | 0 | 0 |

Four examples helped on these phrases. Five did not improve on four. The added
examples also changed the sentences, speech rates and agreement among examples,
so the trial cannot isolate a sample-count effect or establish a recommended
minimum. The [long review replay](japanese-review-benchmark.md) uses the same
enrollment phrases with a different set of queries and the real local pilot.
Keep human confirmation and consent for every new source. A candidate must
never become an example on its own.

## Limits and rollback

The evaluation assumes valid human links for generated voices. No person, wearable,
live agent or production host participated. Repeated sentences, shared synthesizer
families and related mixes are **not** independent speakers. This is not evidence
of accuracy on Japanese conversations or a secure identity check. A match is
only a prompt for human review. Never auto-link or let a proposal create a task.
Stop invoking the evaluation to roll it back. No schema, service setting, reference
profile or notification is created. Remove only your own temporary model copies.
