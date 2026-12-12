# Real-model diarization smoke (Linux x86_64, Docker)

`scripts/diarization_model_smoke.py` checks the opt-in sherpa-onnx diarizer with real public model
files inside the worker image from the Dockerfile `diarization` target, started through
`docker-compose.yml` + `docker-compose.diarization.yml`. `.github/workflows/diarization-model-smoke.yml`
runs it on a GitHub-hosted `ubuntu-24.04` runner for `pull_request` changes to the files the smoke
depends on, and when started by hand with `workflow_dispatch`.

## What it checks

- The worker container uses `network_mode: none` (only `lo` inside), publishes no port, runs as
  uid 10001 and has `no-new-privileges`. The model files and the script are bind-mounted
  read-only, and `/data` is this run's own project volume. The workflow prints this from `docker inspect`.
- The mounted models match the pinned SHA-256 digests.
- The production factory `agentch.runtime.build_worker` builds the real `sherpa_onnx`
  engine: pinned `sherpa-onnx==1.13.7`, with its native module mapped into the process.
- Analysing an all-zero (silent) 3 s input directly gives `unknown`.
- A generated 6 s WAV (silence, then 4 s of harmonic voiced-like tone, then silence) is uploaded
  through the real API (TestClient, real ingest token). The real worker job processes it with the
  **fake** transcription provider. The job must call the native engine exactly once and end with
  `diarization_status = completed`, so a silent fallback to `not_attempted` or `failed` fails the
  smoke. It also checks that segment offsets are valid and that speakers stay anonymous: label
  A–Z or unknown, no display name, an opaque id, and `relation_to_owner = unknown`.
- Multi-window stage ([harness docs](diarization-window-eval.md)): an 18 s generated WAV (1 s
  silence, 9 s tone, 5.5 s digital silence, 2.5 s tone) is written into this run's disposable
  `/data` directory and deleted afterwards. The **installed** `agentch.diarization_window_eval`
  runs it in its isolated child (`python -I`, 90 s wall-clock limit, same mounted models) with
  8 s windows and 2 s overlap. Asserted: 3 real engine calls; half-open windows
  `[0,128000)`, `[96000,224000)`, `[192000,288000)` in original samples, the last a partial
  tail; overlap ranges `[96000,128000)` and `[192000,224000)`; and the second overlap, inside
  the engineered silence, is `no_active_overlap` with zero links. The workflow fails if the
  `window_eval` summary is missing. Statuses of the active overlap, turn and link counts are
  reported only. Cluster identity, speech labels and separation quality are not asserted.
  `tests/test_diarization_model_smoke_static.py` drives the same validator with a fake
  activity engine and checks that broken reports (linked silence, a single call, a shifted
  boundary, no tail, short stream, child failure) are rejected.

## What it does not claim

- It says nothing about how well speakers are separated. A tone is not speech. Whether the tone
  segment comes out labeled or unknown is reported, not asserted. The only controlled A/B
  separation evidence is still the earlier manual run on macOS with synthetic Japanese TTS.
- The mixed-speaker/unknown boundary is not exercised with real models. It is deterministic
  in `align_turns_to_spans` and is covered by `tests/test_offline_diarization.py`.
- It shows nothing about production hosts, other architectures, long recordings or resource use.
  A separate, manual-only step of the same workflow measures resource use over generated long
  timelines; see [the resource measurement page](diarization-resource-eval.md).

## Model files and licenses

The models are fetched only on the CI host, never during `docker build` or inference. The
download uses HTTPS only, with limits on time and size. Each file is checked against a pinned
digest before use and deleted when the job ends. Model files are never committed, cached or
uploaded as artifacts. Agentch's Apache-2.0 license does **not** cover them.

| File | Official source | SHA-256 |
|---|---|---|
| `sherpa-onnx-pyannote-segmentation-3-0.tar.bz2` (archive) | <https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2> | `24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488` |
| member `sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | (extracted alone with `tar -xOf`) | `220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079` |
| `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` | <https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx> | `f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498` |

- The segmentation model is derived from pyannote `segmentation-3.0`, which is MIT-licensed
  according to its [model card](https://huggingface.co/pyannote/segmentation-3.0).
- The speaker-embedding model comes from 3D-Speaker, whose source code is Apache-2.0. Check
  the [model card](https://www.modelscope.cn/models/iic/speech_eres2net_base_sv_zh-cn_3dspeaker_16k/summary) and terms for those weights before use.
- Agentch does not redistribute either file.

## Running it locally with your own model files (Linux x86_64)

This is not run on production and does not change the production Compose files. Put the two
verified `.onnx` files somewhere **outside** the repository, readable by uid 10001
(`chmod 0444`). Agentch never downloads them. Then, from the repository root:

```sh
(
set -eu
tmp=$(mktemp -d)
project="agentch-diar-smoke-$(basename "$tmp" | tr '[:upper:].' '[:lower:]-')"
export AGENTCH_TRANSCRIPTION_PROVIDER=fake OPENAI_API_KEY= OPENAI_API_KEY_FILE=
export AGENTCH_DIARIZER_SEGMENTATION_MODEL_HOST_FILE=/abs/path/segmentation.onnx
export AGENTCH_DIARIZER_EMBEDDING_MODEL_HOST_FILE=/abs/path/embedding.onnx
: > "$tmp/empty.env"
compose() {
  docker compose -p "$project" --env-file "$tmp/empty.env" \
    -f docker-compose.yml -f docker-compose.diarization.yml -f "$tmp/override.yml" "$@"
}
cleanup() {
  compose down --volumes --rmi local || true
  rm -f "$tmp/override.yml" "$tmp/empty.env"
  rmdir "$tmp"
}
cat > "$tmp/override.yml" <<EOF
services:
  worker:
    network_mode: none
    restart: "no"
    ports: !reset []
    command: ["python", "-I", "/smoke/diarization_model_smoke.py", "--require-no-network",
              "--segmentation-sha256", "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
              "--embedding-sha256", "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498"]
    volumes:
      - type: bind
        source: "$PWD/scripts/diarization_model_smoke.py"
        target: /smoke/diarization_model_smoke.py
        read_only: true
        bind: {create_host_path: false}
EOF
trap cleanup EXIT
compose build worker
compose up --no-deps --exit-code-from worker worker
)
```

The last line printed by the worker is a JSON summary. `"result": "pass"` and exit code 0 mean
every check passed.

## CI evidence

See the [workflow runs](https://github.com/KusyFN/Agentch/actions/workflows/diarization-model-smoke.yml).
A passing run records the checkout and PR head, network and mount inspection, native library
version, verified model digests and the JSON summary. Only a passed run is container evidence;
passing the Python tests alone does not establish Linux compatibility.
