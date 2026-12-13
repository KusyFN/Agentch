# Offline synthetic pilot intake (Issue #66, scratch archive only)

[日本語](voice-pilot-intake.ja.md)

[`scripts/voice_pilot_intake_smoke.py`](../scripts/voice_pilot_intake_smoke.py) prepares a disposable archive that the
[operator pilot](voice-reference-pilot.md) can use. It is the first step toward a later real-voice measurement
([checklist](voice-recognition-measurement-checklist.md)). It accepts **generated WAV files only**. It does not fetch
or load a model, run any pilot step or measure recognition quality.

## What `prepare` does

```sh
python -m scripts.voice_pilot_intake_smoke prepare --scratch-root /private/tmp/agentch-intake-1 --synthetic-only
```

- The scratch root must not exist yet. The command refuses an existing directory, file, archive or symbolic link and
  never reuses one. The path must be absolute, normalized and free of symbolic links, and its parent must exist. The
  root is created with mode `0700`.
- `--synthetic-only` is required. It states that only generated audio is used and that nothing is measured.
- The archive settings are built only for `<root>/archive`. No environment variable is used as a default, so there is
  no fallback to `AGENTCH_DATA_DIR`, a production path or a provider key. `AGENTCH_DATA_DIR` is read only to refuse a
  root that overlaps it.
- Three generated WAV files (sine tones over faint noise) are uploaded through the existing intake route of the app,
  which runs in process behind `TestClient`. This opens no socket and no listener. The real worker processes them with
  ffmpeg decoding, streaming chunks and WAV writer commitments. Two parts are replaced: the offline
  `FakeTranscriptionProvider` produces the text, and a synthetic diarizer puts every segment in slot `A`.
- The archive grants are separate from everything else. One placeholder person is linked to slot `A` of the two
  reference recordings, and one voice reference intent is granted for each recording. The query recording is neither
  linked nor granted.
- The throwaway ingest and admin tokens are revoked before the command ends. They are never printed or stored.
- The command writes a pilot config (`config/pilot.json`, mode `0600`) whose store, witness and key directories are
  separate from each other and from the archive. `--embedding-model-path` and `--embedding-model-sha256` are optional.
  They are only written into the config; the intake never opens or fetches the model.
- A manifest (`voice-pilot-intake.json`, mode `0600`) records the ids, spans and the layout. It is written first with
  `"status": "preparing"` and rewritten with `"status": "prepared"` at the end, so a root that failed halfway is
  recognizable.

| Path below the root | Holds |
| --- | --- |
| `archive/` | the synthetic archive (`AGENTCH_DATA_DIR` for the pilot steps) |
| `store-domain/store/` | the reference store, created by `init` |
| `witness-domain/witness/` | the revocation witness, created by `init` |
| `key-domain/key/pilot.key` | the key, created by `init --create-key` |
| `config/pilot.json` | the pilot config |

Exit codes: 0 means done, 2 means refused (nothing created), and 1 means a smoke check failed (the half-prepared root
is left in place). Any other error, such as a missing ffmpeg, also leaves the root in place.

## The pilot steps that follow, each run on its own

With `AGENTCH_DATA_DIR=<root>/archive` and `AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED=1`, the operator runs the
existing commands of the [pilot guide](voice-reference-pilot.md) with the ids from the manifest: `init --create-key`,
`authorize-retention`, one `enroll` per reference, and `candidate` for the query span. `candidate` stays review-only:
it writes nothing and always answers `requires_human_confirmation: true` and `calibrated: false`. `enroll` and
`candidate` need an `embedding_model` in the config. With the synthetic archive, a real model's answer says nothing
about recognition quality.

## Disposal (manual, by the operator)

The script deletes nothing and has no cleanup command. An automatic recursive delete would have to trust a manifest
that anyone with write access can edit, and whatever else has appeared below the root since `prepare`. The operator
removes the scratch root by hand after these checks:

1. Run `revoke-consent` first if the run should also exercise a consent revocation. Removing the directory is a
   disposal, not a revocation.
2. Confirm that the path is the root you created for this run: `voice-pilot-intake.json` in it names exactly this
   path as `scratch_root`, and no other process (such as the pilot or a running worker) is using it.
3. List the root (`ls -la <root>`) and compare it with the table above. Expect only `voice-pilot-intake.json`,
   `archive/`, `store-domain/`, `witness-domain/`, `key-domain/` and `config/`. If anything else is there, stop and
   find out where it came from before deleting anything.
4. Make sure that nothing below the root is a mount point or a symbolic link to somewhere else (for example with
   `find <root> -xdev -type l` and `mount`). Do not delete through a mount or a link.
5. Dispose of the verified scratch directory with your usual file-management procedure.

The script does not check any of these steps. The tests only check that the script leaves a root in place, including
after a failure.

## Tests

[`tests/test_voice_pilot_intake_smoke.py`](../tests/test_voice_pilot_intake_smoke.py) runs `prepare` while every
IPv4 and IPv6 connect, bind and listen is refused, and checks that nothing is written beside the scratch root. It then
runs `init`, `authorize-retention`, two `enroll` steps, `candidate` and `revoke-consent` with the test-only stand-in
embedding backend. It checks the exact modes `0700` of the root and its five top-level directories, `0600` of the
manifest, the config and the key created by `init`, and the root mode `0700` under the umasks `000`, `022` and `077`.
It also checks the refusals for existing paths, unsafe paths, overlap with `AGENTCH_DATA_DIR`, a missing
`--synthetic-only` flag and invalid embedding model flags. Finally it checks that a `cleanup` command does not exist,
that a directory with a matching manifest and unexpected contents is left untouched, and that a failed `prepare`
leaves its half-prepared root with `"status": "preparing"`.

## Gaps before real audio (not allowed yet)

The intake has no option for a real WAV file. These parts are missing before real clips can be imported safely:

1. **Direct, separate WAV transfer.** No step copies exactly one operator-provided file per reference or query into
   the scratch root from an approved inbox, records its SHA-256, accepts only one strict format, or keeps the
   reference and query files of separate sessions apart. The read-only [file check](voice-pilot-file-check.md) now
   covers the strict format and the duplicate checks across roles; copying, recording a hash and retention are
   still missing. The [synthetic end-to-end run](voice-pilot-e2e.md) passes the checked bytes in memory into this
   intake, but only for its own generated WAVs.
2. **Reviewed segment and span assignment.** Here a synthetic diarizer puts all speech in slot `A`, and the span is
   chosen automatically at the start of the segment. Real audio needs a person to review the slot of each segment and
   to choose each reference and query span, with a record of that review.
3. **Explicit consent.** The grants use `confirm_consent: true` for a placeholder, and `--subject-consented` is the
   operator's statement. Real speakers need written consent recorded outside Agentch and tied to each consent id,
   including withdrawal.
4. **Separate witness and key directories.** The intake keeps the store, witness and key under one scratch root so
   that one manual disposal removes them. A real pilot must keep the witness in its own restore domain and the key
   out of the store's backup, on separate roots.
5. **Retention and removal.** Disposal is a manual directory removal only. Nothing records a deletion log, revokes
   consent first, checks snapshots or backups of the host, or shortens audio retention.

## Limits

- The intake writes only below the scratch root. Python, SQLite and ffmpeg may still use the system temporary
  directory internally; the test checks only that nothing appears beside the scratch root.
- ffmpeg must be installed. The intake was not run inside the pilot image or on a VPS.
- The pilot's own [known gaps](voice-reference-pilot.md#known-gaps) apply unchanged.
