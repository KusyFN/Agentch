# Synthetic end-to-end operator pilot run (Issue #66, synthetic data only)

[日本語](voice-pilot-e2e.ja.md)

[`tests/voice_pilot_e2e_support.py`](../tests/voice_pilot_e2e_support.py) runs one complete isolated operator pilot in one
process. It connects the [file check](voice-pilot-file-check.md) and the [synthetic intake](voice-pilot-intake.md)
to the existing [operator pilot](voice-reference-pilot.md) steps and adds no new pipeline. It accepts no file
argument and has no command line.

## Entry point

```sh
python -m pytest tests/test_voice_pilot_e2e.py
```

The test is the only entry point, because the run needs an injected embedding backend and the only one available
offline is the test-only stand-in (`SyntheticVoiceBackend`). The production extractor is never called, and no model
file exists to load.

## What one run does

1. Creates a new `0700` directory below the given parent with `tempfile.mkdtemp`. The run owns this directory and
   keeps its device and inode in memory.
2. Writes the intake's three generated WAVs (`synthetic_wav`) as `inputs/reference_1.wav`, `inputs/reference_2.wav`
   and `inputs/query.wav` (mode `0600`).
3. Checks them with `snapshot_roles`. The checks are the same as in `voice-pilot-file-check check`, and the exact
   bytes that passed stay in memory. No path is opened again after the check.
4. Passes those bytes to `prepare` of the intake, which uploads them through the real intake route and the real ffmpeg
   worker with WAV writer commitments into `scratch/`. `prepare` accepts only bytes that are equal to its own
   generated WAV for that role (`recordings_not_synthetic` otherwise), so no other audio can enter.
5. Calls the functions behind `agentch voice-reference-pilot` with settings built for `scratch/archive` only:
   `init --create-key`, one `authorize-retention` for the placeholder person, `enroll` for both granted references,
   and `candidate` for the holdout query. The query recording has no link and no intent before and after. The
   suggestion is review-only (`requires_human_confirmation: true`). Then `revoke-consent` runs, and `candidate` must
   return `no_match`. The CLI dispatcher is not used, because it reads `Settings.from_env()`.
6. Removes the owned directory, also after a refusal or an exception. The run deletes the directory only if it is the
   same directory (same device and inode), holds only `inputs` and `scratch` at the top, and no entry on a different filesystem below
   it. Otherwise the directory stays, and the result has `disposed: false`.

The result is a `PilotRunResult` with `ok`, `stage` (`file_check`, `intake`, `pilot` or `complete`), a fixed `code`,
the duration of each role, the number of enrolled references, the two suggestion codes, `holdout_untouched` and
`disposed`. It never holds a path, a file name, an id, a person name, a hash, a key or audio.

## Tests

The tests refuse every IPv4 and IPv6 connect, bind and listen, and every name lookup. They set production-looking
variables (`AGENTCH_DATA_DIR`, `AGENTCH_FFMPEG_PATH`, `AGENTCH_TRANSCRIPTION_PROVIDER`, `OPENAI_API_KEY`,
`AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED=0` and others) to values that would break the run if anything read them. They
check the following:

- The full run completes. The uploaded objects are the checked bytes, even after the input files are overwritten
  following the check. The archive holds exactly that content, writer commitments, succeeded jobs, revoked tokens and
  two intents. After the run, nothing is left beside the parent.
- The result contains no path, id, name or hash.
- Duplicate content between two references, or between a reference and the query, is refused at `file_check`
  (`duplicate_content`). The intake is never reached, and the directory is disposed of.
- Failures before archive registration are disposed of: a scratch root that overlaps `AGENTCH_DATA_DIR`
  (`scratch_overlaps_archive`), and checked audio that is not the generated audio (`recordings_not_synthetic`).
- A worker failure after registration (`smoke_failed`) and an unexpected exception are disposed of too, and the
  exception propagates.
- Disposal refuses a directory with an unexpected entry, another directory at the same path, and a symbolic link at
  the path.

The tests have not been run in the pilot image, on a VPS or with any real recording.

## Next steps before a real local-only run

Each of the following needs its own explicit approval. The run above does not grant any of them.

1. **Explicit consent from the speaker (required before anything else).** The speaker must give written consent
   outside Agentch for capture, for retention of the reference until a set end date, and for review-only
   suggestions. The consent must include how to withdraw it, and it must be tied to the consent id. Here
   `subject_consented=True` and `confirm_consent: true` stand for a placeholder person only.
2. **Approval to read operator files.** An approved inbox path and an approved copy step are needed so that the file
   check can receive real files. The run still refuses any audio that it did not generate itself.
3. **Approval to fetch and pin a local embedding model.** The model file and its SHA-256 must be chosen and fetched in
   a separate approved step. Nothing here downloads a model.
4. **Human review of slots and spans.** For real audio, a person must confirm the slot of each segment and choose each
   reference span and query span, instead of the single-slot stand-in diarizer and the automatic span.
5. **Separate restore domains and a disposal record.** The witness and the key must live outside the scratch root, and
   the disposal must be recorded, including a check of host snapshots and backups.

## Limits

- Python, SQLite and ffmpeg may still use the system temporary directory internally.
- `shutil.rmtree` is used on a directory that only this process writes to. On a platform where
  `shutil.rmtree.avoids_symlink_attacks` is false, a concurrent writer inside that directory could still redirect
  the deletion. The run does not support such a writer.
- The stand-in backend and the single-slot diarizer show the plumbing only. They say nothing about recognition
  quality.
