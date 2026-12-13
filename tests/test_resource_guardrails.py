"""Resource-isolation guardrails: ffmpeg thread limits, real-ffmpeg regressions on synthetic
audio, and static checks of the Compose files. All audio is a generated tone; nothing here
runs Docker, touches the network or uses credentials."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agentch.audio import (
    FFMPEG_FORMAT_WHITELIST,
    FFMPEG_PROTOCOL_WHITELIST,
    FFMPEG_THREADS,
    TARGET_SAMPLE_RATE,
    AudioDecodeError,
    AudioTooLongError,
    FfmpegDecoder,
)
from conftest import LOUD, SILENCE, synth_samples, wav_bytes

ROOT = Path(__file__).resolve().parent.parent
FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not installed")


# --- decoder command -------------------------------------------------------------------


def test_decoder_command_limits_threads_and_keeps_allowlists(tmp_path: Path) -> None:
    command = FfmpegDecoder("ffmpeg", 10, max_duration_seconds=60).command(tmp_path / "x.m4a")
    input_index = command.index("-i")

    assert FFMPEG_THREADS == 1
    assert command[command.index("-filter_threads") + 1] == "1"
    assert command[command.index("-filter_complex_threads") + 1] == "1"
    thread_positions = [i for i, arg in enumerate(command) if arg == "-threads"]
    assert len(thread_positions) == 2
    assert all(command[i + 1] == "1" for i in thread_positions)
    assert thread_positions[0] < input_index < thread_positions[1]  # decoder and encoder threads
    # Global and input options must precede -i to apply.
    assert command.index("-filter_threads") < input_index
    assert command.index("-protocol_whitelist") < input_index
    assert command[command.index("-protocol_whitelist") + 1] == FFMPEG_PROTOCOL_WHITELIST == "file"
    assert command[command.index("-format_whitelist") + 1] == FFMPEG_FORMAT_WHITELIST
    assert command[input_index + 1] == f"file:{tmp_path / 'x.m4a'}"
    assert command[command.index("-t") + 1] == "61"
    assert command[-1] == "pipe:1"


# --- real ffmpeg on generated, nonpersonal audio --------------------------------------


def _tone_wav(path: Path, seconds: int) -> Path:
    path.write_bytes(wav_bytes(synth_samples([(500, SILENCE), (seconds * 1000 - 500, LOUD)])))
    return path


def _transcode(source: Path, target: Path, *codec_args: str) -> Path:
    assert FFMPEG is not None
    subprocess.run(
        [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), *codec_args, str(target)],
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
    )
    return target


@needs_ffmpeg
@pytest.mark.parametrize(
    ("suffix", "codec_args"),
    [
        (".wav", ()),
        (".flac", ("-c:a", "flac")),
        (".m4a", ("-c:a", "aac", "-b:a", "64k")),
    ],
)
def test_real_ffmpeg_decodes_allowed_synthetic_formats(tmp_path: Path, suffix: str, codec_args: tuple[str, ...]) -> None:
    source = _tone_wav(tmp_path / "tone-src.wav", seconds=2)
    path = source if suffix == ".wav" else _transcode(source, tmp_path / f"tone{suffix}", *codec_args)

    pcm = FfmpegDecoder(FFMPEG, 60, max_duration_seconds=3).decode(path)

    assert pcm.sample_rate == TARGET_SAMPLE_RATE
    # AAC adds encoder priming/padding; allow 100 ms either way.
    assert abs(pcm.duration_ms - 2000) <= 100


@needs_ffmpeg
@pytest.mark.parametrize(("suffix", "codec_args"), [(".wav", ()), (".m4a", ("-c:a", "aac", "-b:a", "64k"))])
def test_real_ffmpeg_rejects_audio_over_duration_limit(
    tmp_path: Path, suffix: str, codec_args: tuple[str, ...]
) -> None:
    source = _tone_wav(tmp_path / "long-src.wav", seconds=5)
    path = source if suffix == ".wav" else _transcode(source, tmp_path / f"long{suffix}", *codec_args)

    with pytest.raises(AudioTooLongError):
        FfmpegDecoder(FFMPEG, 60, max_duration_seconds=2).decode(path)


@needs_ffmpeg
def test_real_ffmpeg_output_is_bounded_by_duration_cap(tmp_path: Path) -> None:
    """-t max+1 bounds the PCM held in memory regardless of the input's length."""
    path = _tone_wav(tmp_path / "long.wav", seconds=6)
    decoder = FfmpegDecoder(FFMPEG, 60, max_duration_seconds=2)

    completed = subprocess.run(
        decoder.command(path), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        timeout=60, check=True,
    )

    assert len(completed.stdout) <= 3 * TARGET_SAMPLE_RATE * 2 + 64


@needs_ffmpeg
def test_real_ffmpeg_refuses_container_outside_allowlist(tmp_path: Path) -> None:
    # Sun AU is a plain audio container that is deliberately not in the demuxer allowlist.
    assert "au" not in FFMPEG_FORMAT_WHITELIST.split(",")
    path = _transcode(_tone_wav(tmp_path / "src.wav", seconds=1), tmp_path / "tone.au")

    with pytest.raises(AudioDecodeError):
        FfmpegDecoder(FFMPEG, 60, max_duration_seconds=10).decode(path)


@needs_ffmpeg
@pytest.mark.parametrize(
    "payload",
    [b"", b"this is plain text, not audio\n" * 4, None],
    ids=["empty", "text", "truncated-wav-header"],
)
def test_real_ffmpeg_rejects_invalid_basic_media(tmp_path: Path, payload: bytes | None) -> None:
    if payload is None:
        payload = wav_bytes(synth_samples([(1000, LOUD)]))[:20]
    path = tmp_path / "invalid.wav"
    path.write_bytes(payload)

    with pytest.raises(AudioDecodeError):
        FfmpegDecoder(FFMPEG, 60, max_duration_seconds=10).decode(path)


# --- Compose / image configuration (static; Docker is not invoked) --------------------


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _service_block(compose: str, name: str) -> str:
    lines = compose.splitlines()
    start = lines.index(f"  {name}:")
    block = []
    for line in lines[start + 1 :]:
        if line and not line.startswith("   "):
            break
        if not line.lstrip().startswith("#"):
            block.append(line)
    return "\n".join(block)


@pytest.mark.parametrize("service", ["api", "worker"])
def test_compose_services_have_cpu_memory_pids_and_log_limits(service: str) -> None:
    block = _service_block(_read("docker-compose.yml"), service)

    for key in ("cpus:", "mem_limit:", "memswap_limit:", "pids_limit:", "logging: *bounded-logs", "no-new-privileges"):
        assert key in block, f"{service} is missing {key}"
    assert "agentch-data:/data" in block
    assert "tmpfs" not in block  # /data must persist; see docs/operations.md


def test_compose_logs_are_bounded_json_files() -> None:
    compose = _read("docker-compose.yml")

    assert "driver: json-file" in compose
    assert 'max-size: "10m"' in compose
    assert 'max-file: "3"' in compose


def test_compose_api_healthcheck_uses_existing_route_and_no_new_ports(harness) -> None:
    compose = _read("docker-compose.yml")
    api = _service_block(compose, "api")

    assert "healthcheck:" in api and "http://127.0.0.1:8080/healthz" in api
    assert compose.count("ports:") == 1
    assert '"127.0.0.1:8080:8080"' in compose
    assert "healthcheck:" not in _service_block(compose, "worker")
    assert harness.client.get("/healthz").status_code == 200


def test_base_compose_declares_no_secret_and_api_gets_no_key() -> None:
    compose = _read("docker-compose.yml")

    assert "\nsecrets:" not in compose
    assert "OPENAI_API_KEY_FILE" not in compose
    assert "OPENAI" not in _service_block(compose, "api")
    assert "OPENAI_API_KEY: ${OPENAI_API_KEY:-}" in _service_block(compose, "worker")  # env mode preserved


def test_secret_override_mounts_key_file_into_worker_only() -> None:
    override = _read("docker-compose.secrets.yml")
    services = override.split("\nservices:\n", 1)[1].split("\nsecrets:\n", 1)[0]

    assert "  worker:" in services
    assert "  api:" not in services
    assert "OPENAI_API_KEY_FILE: /run/secrets/openai_api_key" in services
    assert 'OPENAI_API_KEY: ""' in services
    assert "file: ${AGENTCH_OPENAI_API_KEY_SECRET_FILE:?" in override
    assert "sk-" not in override


def test_image_pins_numeric_thread_pools() -> None:
    dockerfile = _read("Dockerfile")

    for variable in ("OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1"):
        assert variable in dockerfile


def test_dockerfile_default_target_is_plain_base_and_extra_is_opt_in() -> None:
    dockerfile = _read("Dockerfile")
    stages = [line for line in dockerfile.splitlines() if line.startswith("FROM ")]

    assert stages == ["FROM python:3.12-slim AS base", "FROM base AS diarization",
                      "FROM diarization AS voice-reference-pilot", "FROM base AS runtime"]
    base, rest = dockerfile.split("FROM base AS diarization", 1)
    diarization, rest = rest.split("FROM diarization AS voice-reference-pilot", 1)
    _pilot, runtime = rest.split("FROM base AS runtime", 1)  # checked in test_voice_reference_pilot_image_static.py
    base_stage = base.split("FROM python:3.12-slim AS base", 1)[1]
    assert "sherpa" not in base_stage and "diarization" not in base_stage
    assert '".[diarization]"' in diarization and "--only-binary=:all:" in diarization
    instructions = [line for line in diarization.splitlines() if line.strip() and not line.startswith("#")]
    assert instructions[-1] == "USER agentch"  # back to uid 10001
    assert not [line for line in runtime.splitlines() if line.strip() and not line.startswith("#")]
    assert {"*.onnx", "**/*.onnx"} <= set(_read(".dockerignore").splitlines())
    for forbidden in ("curl", "wget", "huggingface", "http://", "https://", "build-essential", "gcc"):
        assert forbidden not in dockerfile, forbidden


def test_wav_block_commitment_overlay_only_sets_the_worker_flag_and_base_stays_off() -> None:
    flag = "AGENTCH_WAV_BLOCK_COMMITMENTS_ENABLED"
    overlay = _read("docker-compose.wav-block-commitments.yml")
    body = overlay.split("\nservices:\n", 1)[1]
    settings_lines = [line.strip() for line in body.splitlines() if line.strip() and not line.lstrip().startswith("#")]

    # The base stack never passes the flag, so a stray .env or shell value cannot switch it on.
    for name in ("docker-compose.yml", "docker-compose.diarization.yml", "docker-compose.auday-async.yml",
                 "docker-compose.secrets.yml"):
        assert flag not in _read(name), name
    # The overlay touches only the worker's environment, with exactly one variable.
    assert settings_lines == ["worker:", "environment:", f'{flag}: "true"']
    assert "\nsecrets:" not in overlay and "\nvolumes:" not in overlay
    assert f"# {flag}=false" in _read(".env.example")  # documented, commented out


def test_diarization_overlay_is_worker_only_with_read_only_single_file_mounts() -> None:
    compose = _read("docker-compose.yml")
    overlay = _read("docker-compose.diarization.yml")
    body = overlay.split("\nservices:\n", 1)[1]

    assert "AGENTCH_DIARIZER" not in compose and "target:" not in compose  # base unchanged
    assert [line for line in body.splitlines() if line.startswith("  ") and not line.startswith("   ")] == ["  worker:"]
    for key in ("ports:", "secrets:", "OPENAI", "cpus:", "mem_limit:", "pids_limit:", "user:", "network_mode:"):
        assert key not in body, key
    assert "target: diarization" in body
    assert body.count("type: bind") == 2 and body.count("read_only: true") == 2
    assert body.count("create_host_path: false") == 2
    assert "source: ${AGENTCH_DIARIZER_SEGMENTATION_MODEL_HOST_FILE:?" in body
    assert "source: ${AGENTCH_DIARIZER_EMBEDDING_MODEL_HOST_FILE:?" in body
    assert "target: /models/diarization/segmentation.onnx" in body
    assert "target: /models/diarization/embedding.onnx" in body
    assert "AGENTCH_DIARIZER_SEGMENTATION_MODEL: /models/diarization/segmentation.onnx" in body
    assert "AGENTCH_DIARIZER_EMBEDDING_MODEL: /models/diarization/embedding.onnx" in body
    assert "AGENTCH_DIARIZER_MAX_AUDIO_SECONDS: ${AGENTCH_DIARIZER_MAX_AUDIO_SECONDS:-300}" in body
    assert "http" not in body
