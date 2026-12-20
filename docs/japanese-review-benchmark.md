# Long Japanese speaker review on synthetic data

This is a separate workload from the [tone and restart benchmark](worker-restart-benchmark.md).
It runs real local speaker models after fake transcription and checks the replay
boundary of a **review client**. It does not add speaker matching to the worker.

## Reproduce locally

Use the [same public model digests and installed Japanese voices](speaker-screen.md).
Install the `dev`, `voice-references` and `diarization` extras. The macOS test
uses a disposable pytest archive, random local test keys and an independent
revocation witness. No service, credentials, real voice or network are needed.
Use a fresh temporary directory, one run at a time. Allow space for the input,
staged recording, retained WAVs and pytest's temporary copies.

```sh
export AGENTCH_EVAL_SEGMENTATION_MODEL=/absolute/path/to/segmentation.onnx
export AGENTCH_EVAL_EMBEDDING_MODEL=/absolute/path/to/embedding.onnx
for hours in 1 12 18
do
  AGENTCH_EVAL_SPEAKER_CLI=1 AGENTCH_EVAL_LONG_REVIEW_HOURS="$hours" \
    python -m pytest -s -q tests/test_voice_review_models.py -k restarting_local
done
```

The `generated_review` line reports counts, time, memory and the final offset.
Two example recordings are enrolled by default. To compare the allowed counts
on the same one-hour speech, use the following after setting both model paths.

```sh
for count in 2 3 4 5
do
  AGENTCH_EVAL_SPEAKER_CLI=1 AGENTCH_EVAL_LONG_REVIEW_HOURS=1 \
    AGENTCH_EVAL_REVIEW_REFERENCES="$count" \
    python -m pytest -s -q tests/test_voice_review_models.py -k restarting_local
done
```

Every example uses a separate generated recording, simulated confirmation and
intent. The test verifies the number of encrypted references before and after
review. No probe can add a reference. The pilot limits each person to five.
The long test never uses the operator's archive or pilot files. Stop running the
test to roll back. Keep any leftover pytest directory private and remove only
your own disposable test data.

## How to interpret it

- The ten-minute fixture places one Japanese synthetic utterance five seconds
  into each minute. It repeats the same ten lines to cover the entire timeline.
  The first four use the enrolled voice reading different phrases from its
  examples. The next four are unenrolled voices. The ninth mixes two
  voices and the last attenuates the enrolled voice to −58 dBFS RMS.
- The real streaming worker uses the preserve mode, captures WAV commitments
  and sends only retained intervals to a local fake provider. A check requires
  one surviving segment per minute on the original clock, including the quiet
  one. It does not measure character errors or intelligibility.
- Two fresh client processes run the read-only operator review. Each loads the
  two local models once, then opens and validates the archive and consent state
  per page. Page size is eight. The first process exits after computing page
  three, with only pages one and two committed to the simulated caller. The
  second receives only the last committed cursor as resume state. It must
  recompute exactly the same eight segment intervals, then finish in order.
  Every final interval is compared with the archive. This client-side
  checkpoint simulation does not persist suggestions in Agentch.
- The Python worker, its FFmpeg children and the review processes each have
  separate peak RSS readings. They are not summed. Time includes opening
  worker or review processes and loading models, and excludes generating and
  uploading the fixture, enrollment and time spent offline. The script warms
  models across pages within each process. Invoking the CLI afresh for every
  page will have additional model load time.

## Local observations

Mac arm64, Python 3.12.13, FFmpeg 9.0.2, sherpa-onnx 1.13.7. The following tables
show one measured run per duration with two reference recordings.

| Hours | Delivered | Retained seconds | Worker s | Worker peak MiB | FFmpeg peak MiB | Review s before + after restart | Review peak MiB before / after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 60 | 445.5 | 1.405 | 46.31 | 14.05 | 4.568 + 7.273 | 359.23 / 368.02 |
| 12 | 720 | 5346 | 14.562 | 73.12 | 13.92 | 3.817 + 115.282 | 372.98 / 375.19 |
| 18 | 1080 | 8019 | 17.234 | 88.48 | 13.92 | 3.331 + 170.47 | 371.98 / 360.58 |

| Hours | Clean candidates | Missed clean / clean | Wrong proposals / other or mixed | Proposed / quiet | Unknown overall | Recomputed | Duplicate deliveries |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6 | 18 / 24 | 0 / 30 | 0 / 6 | 54 | 8 | 0 |
| 12 | 72 | 216 / 288 | 0 / 360 | 0 / 72 | 648 | 8 | 0 |
| 18 | 108 | 324 / 432 | 0 / 540 | 0 / 108 | 972 | 8 | 0 |

Every quiet line yielded a segment but no identity suggestion. The worker made
one fake request per delivered segment. The restart interrupted review only.
No transcript or confirmation changed during the replay. In the 18 h run the
last window ended 64752.27 s after the recording began.

## Additional examples on the same timeline

On a second series of one-hour replays we changed only the set of confirmed
examples. The first two phrases stayed fixed. We added one new clip at a time
in the order used by the [short experiment](speaker-screen.md#changing-the-number-of-confirmed-examples).
Each trial had 60 windows, 24 of them clean and from the enrolled voice.

| Examples | Correct | Missed | Wrong / other or mixed | Suggested / quiet | Recomputed | Duplicate deliveries |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 6 | 18 | 0 / 30 | 0 / 6 | 8 | 0 |
| 3 | 0 | 24 | 0 / 30 | 0 / 6 | 8 | 0 |
| 4 | 6 | 18 | 0 / 30 | 0 / 6 | 8 | 0 |
| 5 | 6 | 18 | 0 / 30 | 0 / 6 | 8 | 0 |

The extra reference phrases did not improve this one-hour fixture. All three
extra examples came from the same synthetic voice. More examples can change
the average agreement among references as well as the match to the query.

Run the first loop with `AGENTCH_EVAL_REVIEW_REFERENCES=4` to repeat the
four-example condition for all durations. The following measurements used
the same Mac and versions as above. Some offline tests ran concurrently on
the host. The timing differences between runs do not measure a speedup.

| Hours | Worker s | Worker peak MiB | FFmpeg peak MiB | Review s before + after restart | Review peak MiB before / after | Missed clean | Wrong / other or mixed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.887 | 46.05 | 13.92 | 2.928 + 4.927 | 371.92 / 373.95 | 18 / 24 | 0 / 30 |
| 12 | 9.861 | 73.66 | 13.88 | 3.088 + 79.309 | 364.92 / 375.78 | 216 / 288 | 0 / 360 |
| 18 | 15.937 | 88.33 | 13.89 | 3.061 + 132.670 | 373.53 / 373.86 | 324 / 432 | 0 / 540 |

The four-example runs delivered 60, 720 and 1,080 windows in order. Each run
recomputed eight and delivered zero duplicates. All quiet windows survived at
their original positions without an identity suggestion.

These repeated lines are a load test. They do not estimate false-positive or
false-negative rates on independent recordings. A missed match remains unknown,
even if a human could recognize that voice. Check the [short-utterance
experiment](speaker-screen.md) for the separate open-set comparison. No result
here establishes real-world identification, self attribution, live notifications,
VPS resource use or costs.
