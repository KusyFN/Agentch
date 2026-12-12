"""Static checks for the real-model diarization smoke (workflow + script). No Docker, network or model."""

from __future__ import annotations

import importlib.util
import io
import re
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "diarization-model-smoke.yml"
SCRIPT = ROOT / "scripts" / "diarization_model_smoke.py"

SEG_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
EMB_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
    "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
)
DIGESTS = {
    "SEG_ARCHIVE_SHA256": "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
    "SEG_MODEL_SHA256": "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    "EMB_MODEL_SHA256": "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498",
}


def load_script():
    spec = importlib.util.spec_from_file_location("diarization_model_smoke", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_workflow_triggers_and_permissions() -> None:
    text = WORKFLOW.read_text()
    assert "pull_request_target" not in text
    assert re.search(r"^  workflow_dispatch:", text, re.M)
    assert re.search(r"^permissions:\n  contents: read\n", text, re.M)
    assert "persist-credentials: false" in text
    assert re.search(r"timeout-minutes: (\d+)", text) and int(re.search(r"timeout-minutes: (\d+)", text)[1]) <= 12
    for path in ("scripts/diarization_model_smoke.py", ".github/workflows/diarization-model-smoke.yml", "Dockerfile",
                 "docker-compose.diarization.yml", "agentch/diarizer_sherpa.py"):
        assert f"      - {path}\n" in text, path
    assert "secrets." not in text and "GITHUB_TOKEN" not in text


def test_workflow_assets_are_pinned_and_never_persisted() -> None:
    text = WORKFLOW.read_text()
    assert f"SEG_URL: {SEG_URL}\n" in text and f"EMB_URL: {EMB_URL}\n" in text
    for name, digest in DIGESTS.items():
        assert f"{name}: {digest}\n" in text, name
    assert "SEG_MEMBER: sherpa-onnx-pyannote-segmentation-3-0/model.onnx\n" in text
    assert 'tar -xOf "$dl/segmentation.tar.bz2" "$SEG_MEMBER"' in text
    assert "--proto '=https' --proto-redir '=https'" in text and "--max-filesize" in text and "--max-time" in text
    # Checksum before extraction, extraction before the member checksum.
    assert text.index("$SEG_ARCHIVE_SHA256  ") < text.index("tar -xOf") < text.index("$SEG_MODEL_SHA256  $models")
    for forbidden in ("actions/cache", "upload-artifact", "| sh\n", "| bash", "pip download", "huggingface"):
        assert forbidden not in text, forbidden
    assert "network_mode: none" in text and 'restart: "no"' in text


def test_script_signals_are_synthetic_and_deterministic() -> None:
    smoke = load_script()
    first, second = smoke.tone_recording_pcm(), smoke.tone_recording_pcm()
    assert first.dtype == np.int16 and np.array_equal(first, second)
    lead, voiced, tail = smoke.TONE_LAYOUT_MS
    assert len(first) == smoke.SAMPLE_RATE * (lead + voiced + tail) // 1000
    lead_n = smoke.SAMPLE_RATE * lead // 1000
    voiced_n = smoke.SAMPLE_RATE * voiced // 1000
    assert not first[:lead_n].any() and not first[lead_n + voiced_n:].any()
    assert np.abs(first[lead_n:lead_n + voiced_n]).max() > 8000
    with wave.open(io.BytesIO(smoke.wav_bytes(first)), "rb") as wav_file:
        assert (wav_file.getnchannels(), wav_file.getsampwidth(), wav_file.getframerate()) == (1, 2, 16000)


def test_script_counting_engine_delegates() -> None:
    smoke = load_script()

    class Turn:
        def __init__(self, start: float, end: float, speaker: int) -> None:
            self.start, self.end, self.speaker = start, end, speaker

    class Result(list):
        def sort_by_start_time(self):  # noqa: ANN201
            return sorted(self, key=lambda t: t.start)

    class Engine:
        sample_rate = 16000

        def process(self, audio):  # noqa: ANN001, ANN201
            return Result([Turn(1.0, 2.0, 0), Turn(0.0, 0.5, 1)])

    counter = smoke.CountingEngine(Engine())
    result = counter.process(np.zeros(4, dtype=np.float32))
    assert counter.calls == 1 and counter.sample_rate == 16000
    assert counter.raw_turns == [[(0.0, 0.5, 1), (1.0, 2.0, 0)]]
    assert len(result) == 2


def test_script_refuses_without_sherpa_env(monkeypatch) -> None:  # noqa: ANN001
    smoke = load_script()
    monkeypatch.delenv("AGENTCH_DIARIZER", raising=False)
    monkeypatch.setattr(smoke.os, "getuid", lambda: 10001)
    monkeypatch.setattr(smoke, "network_interfaces", lambda: ["lo"])
    assert smoke.main([]) == 1
