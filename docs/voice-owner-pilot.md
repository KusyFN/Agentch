# One-shot local owner voice pilot on a Mac (Issue #66, limited calibration trial)

[日本語](voice-owner-pilot.ja.md)

[`scripts/voice_owner_pilot.py`](../scripts/voice_owner_pilot.py) compares three WAV recordings of the owner's own
voice once, on the owner's Mac, and prints three similarity values. It keeps nothing: no audio, feature vector, score,
transcript, name, path or hash is written, and no file is created, copied, renamed or deleted. It reuses the
[file check](voice-pilot-file-check.md) for reading the files and the existing ERes2Net extraction
([span embedding](voice-span-embedding.md)) for the features. It adds no service, no setting and no enrollment, and it
does not change the `agentch voice-reference-pilot` commands.

The tests use generated files and a stand-in embedding backend only. The command has not been run with a real
recording or with the native model. Running it on real recordings needs the owner's explicit approval first.

## What the result means

- The output is three cosine similarities between ERes2Net features, rounded to two decimals:
  `reference_pair` (reference 1 vs reference 2), `query_vs_reference_1` and `query_vs_reference_2`.
- The values are descriptive only. No threshold is calibrated, no decision is made (`decision: none`), and no
  false-accept rate is measured (`false_accept_rate: not_measured`). A high value does not show that the speaker is
  the owner, and three recordings of one person cannot show how often another person would score as high.
- The command does not identify anyone and does not enroll anything.

## Before the run (owner)

1. Create a dedicated folder that only you can access, on the Mac's local disk, outside iCloud Drive, Desktop,
   Documents and any sync client folder. For example: `mkdir -m 700 ~/agentch-owner-pilot`.
   Time Machine and other backups can still copy this folder. Exclude it from backups, or delete the files before
   the next backup runs.
2. Record three separate solo takes of your own voice (no other speaker, no music) and save them in the folder as
   canonical WAV files: 16 kHz, mono, 16-bit PCM, 3 to 120 s, without metadata chunks (see the
   [file check](voice-pilot-file-check.md)). The first two are references, the third is the blind holdout query.
   Only the first 15 s of each file is compared.
3. Have the reviewed ERes2Net model file
   (`3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`, SHA-256
   `f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498`, see
   [diarization-model-smoke.md](diarization-model-smoke.md)) already on the Mac, and `agentch[diarization]` installed.
   The command downloads nothing.
4. Print the identities of the three files. This step calls only `lstat` and does not open the files:

   ```sh
   python -m scripts.voice_owner_pilot bind \
     --reference /Users/me/agentch-owner-pilot/a.wav --reference /Users/me/agentch-owner-pilot/b.wav \
     --query /Users/me/agentch-owner-pilot/c.wav
   ```

5. Write the consent file `consent.json` into the same folder (mode `0600`). Use the `files` object from step 4 and a
   validity window of at most 15 minutes in UTC:

   ```json
   {
     "format": "agentch.voice-owner-pilot-consent.v1",
     "purpose": "owner_solo_pairwise_similarity_once",
     "subject": "owner_self",
     "retention": "none",
     "attests_solo_separate_capture": true,
     "issued_at": "2026-12-13T10:00:00Z",
     "expires_at": "2026-12-13T10:10:00Z",
     "model_sha256": "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498",
     "files": {"reference_1": {"device": 0, "inode": 0, "size": 0, "mtime_ns": 0},
               "reference_2": {"device": 0, "inode": 0, "size": 0, "mtime_ns": 0},
               "query": {"device": 0, "inode": 0, "size": 0, "mtime_ns": 0}}
   }
   ```

   With `attests_solo_separate_capture: true`, the owner states that the three files are separate solo recordings
   of their own voice. The command cannot verify this statement.

## The run

```sh
python -m scripts.voice_owner_pilot run --consent /Users/me/agentch-owner-pilot/consent.json \
  --reference /Users/me/agentch-owner-pilot/a.wav --reference /Users/me/agentch-owner-pilot/b.wav \
  --query /Users/me/agentch-owner-pilot/c.wav \
  --model /Users/me/models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx \
  --model-sha256 f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498
```

Paths must be absolute and contain no symbolic link. The steps run in this order, and the first failure ends the run:

1. **Model pin.** A digest other than the pinned one is refused before anything is opened (`model_not_pinned`).
2. **Consent, before any audio is read.** The consent file must exist (`consent_missing`), be a regular file that
   you own and that group and others cannot write (`consent_not_private`), and hold exactly the fields above
   (`consent_invalid`). The fixed values and the model digest must match (`consent_out_of_scope`). The window must be
   at most 15 minutes (`consent_window_invalid`) and contain the current time (`consent_not_yet_valid`,
   `consent_expired`). The file is held open with an exclusive lock, so a concurrent run with the same consent is
   refused (`consent_in_use`).
3. **Folder and bindings (metadata only).** The three WAVs must be in the consent file's folder (`folder_mismatch`).
   The folder must be yours with mode `0700` (`folder_not_private`) and must not be in a known synced location
   (`folder_synced`). The `lstat` of each WAV must equal its binding (`binding_mismatch`).
4. **Model load.** The model is hashed, compared with the digest and loaded on CPU from that path
   (`model_refused` on failure).
5. **Exact snapshot.** The consent is checked again. Then `snapshot_roles` of the file check reads each WAV once with
   all of its checks (format, length, no metadata, no change during the read, no shared file or content). Its codes
   are reported as they are, for example `duplicate_content` or `trailing_bytes`. Afterwards each path must still
   match its binding.
6. **Features in memory.** The consent is checked again before each of the three embeddings. Each feature comes from
   the snapshot bytes in memory; no path is opened again. Silent audio is refused (`embedding_refused`).
7. **Output.** The consent is checked a last time, and the result is printed only if it is still valid.

"Revoked" (`consent_revoked`) means that the consent file was removed, replaced or edited after it was read. To
revoke during a run, delete or edit the consent file. The run then stops at the next check and prints no
similarity. A consent that expires during the run stops it the same way (`consent_expired`).

## Output

Exit code 0 prints one JSON object, for example:

```json
{"calibration": "not_calibrated", "code": "similarity_reported", "decision": "none",
 "durations_ms": {"consent_and_bindings": 2, "embedding": 410, "file_check": 3, "model_load": 820},
 "false_accept_rate": "not_measured",
 "files": {"query": {"duration_ms": 9000, "embedded_ms": 9000},
           "reference_1": {"duration_ms": 12000, "embedded_ms": 12000},
           "reference_2": {"duration_ms": 20000, "embedded_ms": 15000}},
 "format": "agentch.voice-owner-pilot.v1", "measure": "cosine_similarity_eres2net_leading_span", "ok": true,
 "retained": "nothing_written",
 "similarity": {"query_vs_reference_1": 0.71, "query_vs_reference_2": 0.68, "reference_pair": 0.74},
 "speaker_identity": "not_verified"}
```

The numbers above are placeholders, not measured values. Exit code 2 prints
`{"ok": false, "code": ..., "stage": ..., "role": ...}`, and standard error gets one short message. Neither output
contains a path, a file name, a hash or a feature value. An unexpected file system error is reported as `io_error`
without its message, because that message would name a path.

## After the run (owner)

The command deletes nothing. Delete the three WAVs and the consent file yourself, for example by removing the
folder. If you write down the printed values, they are your own note. Agentch does not keep them.

## Limits

- Python drops its references to the audio and the vectors before exit, but memory is not securely erased. The
  operating system can still have the data in swap or in a crash report.
- "Single run" relies on the 15-minute window, the file bindings and the lock against a concurrent run. A second run
  inside the window is not refused, because remembering a used consent would need a file. Delete the consent file
  after the run.
- The synced-location check is a list of known folders and names. It cannot detect every sync or backup tool.
- The span quality (one speaker, no overlap, no noise) is the owner's statement. Nothing in the command checks it.
- The file system may update the access time of the files that were read.

## Tests

```sh
python -m pytest tests/test_voice_owner_pilot.py
```

The tests use generated WAVs, a stand-in backend injected through `backend_factory` and no model file. They refuse
every IPv4 and IPv6 socket and every name lookup. They cover the passing run and its output, a long file, `bind`
without opening files, a missing, invalid, expired, not yet valid or out-of-scope consent, a consent writable by
others, a concurrent run, an unpinned model, a file outside the folder, a folder accessible to others, synced
folders, a file changed before or during the run, a symbolic link, generated duplicate content, corrupt files,
revocation during the model load and during the embeddings, expiry before the output, a model refusal, silent
audio and an unexpected file system error.

A native check on a Mac with the pinned model and generated files is a separate, later step with its own approval.
