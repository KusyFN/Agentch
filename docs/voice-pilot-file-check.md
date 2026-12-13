# Read-only file check for a future solo voice measurement (Issue #66)

[日本語](voice-pilot-file-check.ja.md)

[`scripts/voice_pilot_file_check.py`](../scripts/voice_pilot_file_check.py) is the step after the
[synthetic intake](voice-pilot-intake.md). Before a later, separately approved measurement
([checklist](voice-recognition-measurement-checklist.md)) does anything with them, the operator gives it three WAV
files: two references and one blind query. The command checks each file by its bytes and checks that the three roles
share neither a file nor its content. It only reads. It does not import, copy, convert, enroll, match, transcribe or
send anything. The tests use generated files only; no real recording has been checked with it.

## Usage

```sh
python -m scripts.voice_pilot_file_check check \
  --reference /private/tmp/inbox/ref-a.wav --reference /private/tmp/inbox/ref-b.wav \
  --query /private/tmp/inbox/query.wav --operator-attests-separate-capture
```

Exit 0 means all three files passed. Exit 2 means refused; the output names the first failing check and its role.

## What is checked

- **Roles.** Exactly two `--reference` and one `--query` are required (`role_count_invalid`).
- **Paths.** Each path must be absolute and normalized (`path_invalid`) and must contain no symbolic link, neither as
  the file nor as a parent directory (`path_symlink`). On macOS, write `/private/tmp/...` rather than `/tmp/...`.
- **File type.** The path must name a regular file (`file_missing`, `file_not_regular`). FIFOs, devices, sockets and
  directories are refused before they are opened. The file is opened read-only with `O_NOFOLLOW` and `O_NONBLOCK`,
  and the opened file must be the same one that was checked.
- **Byte layout.** Only the canonical 44-byte header is accepted: `RIFF`, `WAVE`, a 16-byte PCM `fmt ` chunk (format
  tag 1, mono, 16 000 Hz, 32 000 bytes per second, block align 2, 16 bits), and then one `data` chunk that ends
  exactly at the end of the file. The RIFF length must equal the file size minus 8.
  - `not_riff_wave`: the file is not RIFF/WAVE (RF64 included).
  - `format_unsupported`: another rate, channel count, sample width, float or `WAVE_FORMAT_EXTENSIBLE`.
  - `layout_not_canonical`: a chunk such as `LIST` before `data`, an extended `fmt ` chunk, or a partial sample.
  - `trailing_bytes`: any chunk or byte after the audio, or a RIFF length that does not match. Chunks such as `LIST`,
    `INFO`, `id3 `, `bext` and `iXML` can carry names, dates, devices or locations, so none is accepted anywhere.
- **Duration.** Each file must last from 3 s to 120 s. The size is checked before reading
  (`file_size_out_of_bounds`) and the header again after reading (`duration_out_of_bounds`). At most 3 840 045 bytes
  are read per file.
- **Changes during the read.** Size, modification time, change time, device and inode must be the same before and
  after the read, the read must reach end of file exactly at that size, and the path must still name the same file
  afterwards (`file_changed`). An unreadable file is refused with `file_unreadable`.
- **Duplicates across roles.** The same file in two roles, including a hard link, is refused (`duplicate_file`). Equal
  content in two roles is refused (`duplicate_content`). The content comparison uses a SHA-256 that is kept in memory
  and never printed or stored.
- **Operator attestation.** `--operator-attests-separate-capture` is required (`attestation_required`). With it, the
  operator states that the three files come from separate sessions of one consenting speaker.

## Output

The command prints one JSON object. On success:

```json
{"code": "files_checked", "files": {"query": {"duration_ms": 3500}, "reference_1": {"duration_ms": 4000},
 "reference_2": {"duration_ms": 5000}}, "format": "agentch.voice-pilot-file-check.v1",
 "not_performed": ["normalization", "copy_or_retention", "enrollment", "matching", "transcription", "sharing"],
 "ok": true, "separate_capture": "operator_attested_not_verified", "speaker_identity": "not_verified"}
```

On refusal: `{"code": "<fixed code>", "ok": false, "role": "reference_1" | "reference_2" | "query" | null}`. Neither
the output nor the message on standard error contains a path, a file name, audio, a hash, a speaker name or
recognized text.

## What stays separate

This command only checks files. Each of the following is a separate later step with its own approval:

- normalization or conversion (the command never resamples or rewrites a file; a file in another format is refused);
- copying the files into a scratch root, and retention or disposal of them;
- enrollment with `voice-reference-pilot enroll`, and matching with `candidate`;
- transcription, and sharing of files or results.

## Limitations

- **Separate capture and identity are not verified.** Byte checks only show that the files differ. Two different
  files can still be the same session (trimmed, re-encoded or with one changed sample), and any file can hold another
  person's voice. That the files were captured separately, from the consenting speaker, stays the operator's
  attestation. The output says so in `separate_capture` and `speaker_identity`.
- **Content is not inspected.** The command does not check for silence, clipping, several speakers, speech in the
  query or the length of usable speech. Metadata is refused only as extra RIFF chunks; nothing hidden in the audio
  samples themselves can be detected.
- **The check is a snapshot.** It does not lock the files. A file can change after the command has finished, so a
  later step must check its own input again. Change detection relies on file system timestamps and on the size; a
  rewrite with equal size and restored modification time is still caught by the change time, which ordinary users
  cannot set.
- **Read-only, but not invisible.** The command opens the files read-only and writes nothing. The file system may
  still update an access time.
- **Tests use generated data only.** [`tests/test_voice_pilot_file_check.py`](../tests/test_voice_pilot_file_check.py)
  fabricates every WAV from a deterministic byte pattern while all IPv4 and IPv6 sockets are refused. The script
  has not been run on a real recording, in the pilot image or on a VPS.
