# Voice reference pilot image (Issue #66, optional Docker target)

[日本語](voice-reference-pilot-image.ja.md)

The Dockerfile has an optional target, `voice-reference-pilot`, that packages the local operator CLI
[`agentch voice-reference-pilot`](voice-reference-pilot.md) together with its two optional extras. Use it when the host
that holds a synthetic or canary archive has Docker but no Python environment with the extras installed. This page
covers packaging and offline use only. The pilot's steps, refusals and exit codes are described in the
[pilot guide](voice-reference-pilot.md).

## What changes and what does not

- The default build is unchanged. `docker build .` and the base `docker-compose.yml` still build the plain `runtime`
  stage, which has neither sherpa-onnx nor cryptography; the diarization overlay still builds only its `diarization`
  target for the worker. No Compose file, service or other stage refers to the new target, so
  the API, worker and retention services keep their images, settings and ports.
- The target is built only on request, with `docker build --target voice-reference-pilot`. It starts from the existing
  `diarization` stage, so it reuses the pinned, wheel-only `sherpa-onnx==1.13.7`, and adds the `voice-references` extra
  (`cryptography>=46.0.0`) from `pyproject.toml`. The build checks both versions from package metadata, imports the
  pilot module and runs `pip check`. It does not run a pilot step, load the sherpa-onnx native module, or fetch any
  model or key.
- The image runs as uid 10001 (`agentch`). Without arguments it prints the CLI help and exits; it does not start the
  HTTP API. It inherits `EXPOSE 8080` and `VOLUME /data` from the base image as metadata only. Never publish a port
  for it (no `-p` and no `-P`), and always mount `/data` yourself so that Docker creates no anonymous volume.
- The image contains no model, key, config or archive. You provide each of them as a separate bind mount.

## Mounts

Use one host directory per row. No directory may lie inside another, and none may be a symbolic link. Host
directories must be owned by uid 10001 with mode `0700`, except the model directory (read-only, `0755` is enough). The
paths on this page are placeholders under `/srv/example-*`; replace them with your own.

| Container path | Holds | Access | Backup and restore |
| --- | --- | --- | --- |
| `/data` | a synthetic or canary archive (`agentch.sqlite3`) | read-write (SQLite needs its lock and WAL files) | the archive's own backups |
| `/voice/store` | `voice-reference-store.sqlite3` | read-write | may be backed up with the archive |
| `/voice/witness` | `voice-reference-revocation-witness.sqlite3` | read-write | a separate restore domain: never restore it from a backup and never over a newer copy |
| `/voice/key` | the 32-byte key file | read-write only for `init --create-key`, read-only afterwards | never in the same backup as the store |
| `/voice/model` | the embedding `.onnx` file | read-only | your own copy, checked by SHA-256 |
| `/voice/config/pilot.json` | the pilot config (one file) | read-only | with your operator notes |

Point `/data` only at a synthetic or canary archive, for example the
[writer commitment canary](wav-block-commitments.md). Never mount the production data volume. The pilot never
creates or migrates an archive, and `init` only reads its schema version. The archive is mounted writable only
because SQLite needs its lock and WAL files; `enroll` takes the archive lock while it writes to the store.

## Build and prepare

```sh
docker build --target voice-reference-pilot --tag agentch-voice-reference-pilot:local .
ARCHIVE_DIR=/srv/example-agentch-canary/data
STORE_DIR=/srv/example-voice-store/store
WITNESS_DIR=/srv/example-voice-witness/witness
KEY_DIR=/srv/example-voice-key/key
MODEL_DIR=/srv/example-voice-model/model
CONFIG_FILE=/srv/example-voice-config/pilot.json
sudo install -d -o 10001 -g 10001 -m 0700 "$STORE_DIR" "$WITNESS_DIR" "$KEY_DIR"
sudo install -d -o 10001 -g 10001 -m 0755 "$MODEL_DIR"
```

The archive directory must already exist and be owned by uid 10001, as it is when the canary worker created it.
Copy your embedding model into `$MODEL_DIR` with mode `0444` and record its SHA-256. Agentch never downloads it.

Write the config with the container paths below. `archive_data_dir` must be `/data`, the image's
`AGENTCH_DATA_DIR`. Get `store_id` from `new-id store` (next section).

```json
{
  "format": "agentch.voice-reference-pilot.v1",
  "enabled": true,
  "archive_data_dir": "/data",
  "store_id": "vrs_<32 hex digits from new-id>",
  "store_dir": "/voice/store",
  "witness_dir": "/voice/witness",
  "key_file": "/voice/key/pilot.key",
  "key_id": "pilot-key-1",
  "embedding_model": {"path": "/voice/model/speaker.onnx", "sha256": "<64 hex digits>"}
}
```

Install it as a single file owned by uid 10001 with mode `0600`, for example
`sudo install -o 10001 -g 10001 -m 0600 pilot.json "$CONFIG_FILE"`.

## Run

Every step runs in a new, offline container with the same restrictions. This shell function holds them. The pilot is
switched off unless `VRP_ENABLED=1`, and the key directory is read-only unless `VRP_KEY_WRITABLE=1`:

```sh
vrp() {
  key_ro=",readonly"
  [ "${VRP_KEY_WRITABLE:-0}" = 1 ] && key_ro=""
  docker run --rm --pull never --network none --user 10001:10001 --read-only \
    --cap-drop ALL --security-opt no-new-privileges:true --pids-limit 64 --memory 512m \
    --tmpfs /tmp:rw,noexec,nosuid,nodev,size=16m \
    --env AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED="${VRP_ENABLED:-0}" \
    --mount "type=bind,source=$ARCHIVE_DIR,target=/data" \
    --mount "type=bind,source=$STORE_DIR,target=/voice/store" \
    --mount "type=bind,source=$WITNESS_DIR,target=/voice/witness" \
    --mount "type=bind,source=$KEY_DIR,target=/voice/key$key_ro" \
    --mount "type=bind,source=$MODEL_DIR,target=/voice/model,readonly" \
    --mount "type=bind,source=$CONFIG_FILE,target=/voice/config/pilot.json,readonly" \
    agentch-voice-reference-pilot:local agentch voice-reference-pilot "$@"
}
vrp new-id store
VRP_ENABLED=1 VRP_KEY_WRITABLE=1 vrp init --config /voice/config/pilot.json --create-key
vrp replay --config /voice/config/pilot.json
```

The remaining steps (`authorize-retention`, `enroll`, `candidate`, `chunk-hint-candidate`, `revoke-consent`) take the
same arguments as in the [pilot guide](voice-reference-pilot.md); prefix them with `VRP_ENABLED=1 vrp` where the guide
needs the switch on. `revoke-consent` and `replay` work with the switch off. Each step prints one JSON object with ids
and fixed codes only, never the key, a vector, a path or a name. The key stays in `$KEY_DIR`; do not copy it into a
repository, an issue, CI settings or a log.

The containers publish no port, add no admin route and have no network interface except loopback. They run nothing in
the background: each exits after one step. Nothing here assigns names or processes media automatically.

## CI smoke

[`voice-reference-pilot-image-smoke.yml`](../.github/workflows/voice-reference-pilot-image-smoke.yml) runs on Linux
x86_64 for pull requests that touch the Dockerfile, `pyproject.toml` or the pilot code, and by hand. It builds only
this target and then, with network `none`, uid 10001, a read-only root, no capabilities and no published port:

1. prints the CLI help (the default command);
2. imports sherpa-onnx and the pilot module and round-trips one AES-GCM message with a random in-memory key;
3. creates a fresh empty archive of the current schema under the runner's temporary directory;
4. checks that `init` refuses while `AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED` is off and writes nothing;
5. runs `init --create-key`, a second `init` (refused, key mounted read-only) and `replay`, each with separate archive,
   store, witness, key, model and config mounts;
6. checks the key's size and mode, that the store and the witness are in their own directories, that the archive file
   is byte-for-byte unchanged, and that no log contains the key;
7. builds a CI-only test layer from this image ([`ci/voice-chunk-hint-e2e/Dockerfile`](../ci/voice-chunk-hint-e2e/Dockerfile):
   pytest plus a copy of `tests/`, in a temporary build context) and runs
   [`tests/test_voice_chunk_hint_pilot.py`](../tests/test_voice_chunk_hint_pilot.py) in it with no bind mount at all;
   the only writable place is a 512 MiB `/tmp` tmpfs, and memory is limited to 1 GiB.

The containers of steps 4 and 5 are inspected for network `none`, no port binding, uid 10001, a read-only root, dropped capabilities,
`no-new-privileges`, exactly the six mounts above and no added environment beyond the switch. The step 7 container is
inspected for the same restrictions, no host bind or volume, with only `/tmp` and read-only `/data` tmpfs mounts, and every collected test must pass (a skip
fails the step). The test layer is tagged locally, never pushed, and deleted with the pilot image at the end. The
default `runtime` stage and the Compose files are checked statically, not built.

Step 7 runs the existing synthetic acceptance tests of the chunk-hint query on Linux x86_64:

- Each person has two source recordings, each with a granted intent and an enrolled reference.
- The query uses a third recording that no reference came from. Its two chunks put the speakers in swapped order.
- Queries under the wrong chunk or ordinal, and spans across a speaker turn, are refused.
- Results stay review-only: they carry `requires_human_confirmation: true` and `calibrated: false`, and no archive
  row changes.
- Segment erasure and whole-transcript erasure are checked.
- After consent revocation, the revoked person is no longer proposed.

Its inputs are synthetic: two sine tones
stand in for voices, the OpenAI adapter runs on `httpx.MockTransport` with a fake key and an `.invalid` host, and a
test-only backend maps each tone to a fixed direction with a deterministic hash jitter instead of a model. It shows
that the packaged code works offline on Linux. It does not measure voice recognition accuracy. For that, see the
[recognition measurement checklist](voice-recognition-measurement-checklist.md).

## Limits

- The smoke does not download or load an embedding model. The model mount holds generated placeholder bytes that
  `init` never opens. `enroll` and the candidate steps run in a container only in step 7, with the test-only stand-in
  backend; no real model is exercised in a container.
- No real recording, real archive or long-running deployment is used. The smoke covers x86_64 only; other
  architectures depend on the availability of sherpa-onnx and cryptography wheels.
- `cryptography` has only a lower bound, so a rebuild may install a newer compatible release. The build prints the
  installed versions.
- The pilot's own known gaps apply unchanged; see the [pilot guide](voice-reference-pilot.md#known-gaps).
