"""Static checks for the real-model diarization smoke (workflow + script). No Docker, network or model."""

from __future__ import annotations

import importlib.util
import io
import json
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
    # The longer deadline is available only to a manually selected resource profile.
    assert (
        "    timeout-minutes: ${{ (github.event_name == 'workflow_dispatch' && "
        "inputs.resource_profile != 'none') && 100 || 12 }}\n"
    ) in text
    assert "        if: github.event_name == 'workflow_dispatch' && env.RESOURCE_PROFILE != 'none'\n" in text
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


class _ActivityEngine:
    """Fake engine: one cluster-0 turn per run of 100 ms frames that hold any non-zero sample."""

    def __init__(self) -> None:
        self.calls = 0

    def process(self, audio):  # noqa: ANN001, ANN201
        self.calls += 1

        class Turn:
            def __init__(self, start: float, end: float) -> None:
                self.start, self.end, self.speaker = start, end, 0

        class Result(list):
            def sort_by_start_time(self):  # noqa: ANN201
                return self

        frame = 1600
        active = [bool(np.any(audio[i:i + frame])) for i in range(0, len(audio), frame)]
        turns, start = Result(), None
        for i, on in enumerate([*active, False]):
            if on and start is None:
                start = i
            elif not on and start is not None:
                turns.append(Turn(start * frame / 16000, min(i * frame, len(audio)) / 16000))
                start = None
        return turns


def _fake_report(smoke):  # noqa: ANN001, ANN202
    from agentch.diarization_window_eval import evaluate_windows
    from agentch.pcm_windows import PcmWindowConfig
    from agentch.streaming_pcm import PcmBlock

    pcm = smoke.window_eval_pcm()
    blocks = [PcmBlock(start_sample=i, samples=pcm[i:i + 16000]) for i in range(0, len(pcm), 16000)]
    config = PcmWindowConfig(
        window_samples=smoke.WINDOW_EVAL_WINDOW_SECONDS * 16000,
        overlap_samples=smoke.WINDOW_EVAL_OVERLAP_SECONDS * 16000,
        max_source_samples=smoke.WINDOW_EVAL_MAX_SECONDS * 16000,
        max_block_samples=16000,
        max_windows=180,
    )
    engine = _ActivityEngine()
    report = evaluate_windows(blocks, engine, config, expected_total_samples=len(pcm)).to_json_dict()
    report["result"] = "ok"
    return json.loads(json.dumps(report)), engine.calls


def test_window_eval_fixture_layout() -> None:
    smoke = load_script()
    pcm = smoke.window_eval_pcm()
    assert pcm.dtype == np.int16 and np.array_equal(pcm, smoke.window_eval_pcm())
    assert len(pcm) == smoke.WINDOW_EVAL_TOTAL_SAMPLES == 18 * 16000
    # The second overlap (12-14 s) sits inside exact digital silence with >= 1.5 s margin.
    assert not pcm[10 * 16000:int(15.5 * 16000)].any()
    assert np.abs(pcm[6 * 16000:8 * 16000]).max() > 8000  # first overlap is inside tone A
    assert np.abs(pcm[16 * 16000:]).max() > 8000  # final partial window holds tone B


def test_window_eval_validator_accepts_harness_output_with_fake_engine() -> None:
    smoke = load_script()
    report, calls = _fake_report(smoke)
    summary = smoke.validate_window_report(report)
    assert calls == summary["engine_calls"] == 3
    assert summary["silent_overlap"] == {"status": "no_active_overlap", "linked_pairs": 0}
    assert summary["adjacency_statuses"][0] != "no_active_overlap"  # fake sees tone in overlap 1


def test_window_eval_validator_rejects_regressions() -> None:
    import copy

    import pytest

    smoke = load_script()
    good, _ = _fake_report(smoke)

    def broken(mutate):  # noqa: ANN001, ANN202
        report = copy.deepcopy(good)
        mutate(report)
        return report

    def link_silence(r):  # noqa: ANN001, ANN202
        r["adjacencies"][1].update(status="linked", linked_pairs=1)

    def single_call(r):  # noqa: ANN001, ANN202
        r.update(engine_calls=1, windows=r["windows"][:1], adjacencies=[])

    def closed_interval(r):  # noqa: ANN001, ANN202
        r["windows"][1]["first_new_sample"] += 1

    def no_tail(r):  # noqa: ANN001, ANN202
        r["windows"][2]["is_tail"] = False

    def short_stream(r):  # noqa: ANN001, ANN202
        r["total_samples"] -= 1

    cases = [link_silence, single_call, closed_interval, no_tail, short_stream,
             lambda r: r.update(result="fail", reason="timeout"), lambda r: r.pop("adjacencies")]
    for mutate in cases:
        with pytest.raises(smoke.SmokeFailure):
            smoke.validate_window_report(broken(mutate))


def test_workflow_gates_window_eval() -> None:
    text = WORKFLOW.read_text()
    for path in ("agentch/diarization_window_eval.py", "agentch/diarization_window_links.py",
                 "agentch/pcm_windows.py"):
        assert f"      - {path}\n" in text, path
    assert 'w = s["window_eval"]' in text and '"no_active_overlap"' in text
    assert "timeout 210s docker wait" in text


def test_script_refuses_without_sherpa_env(monkeypatch) -> None:  # noqa: ANN001
    smoke = load_script()
    monkeypatch.delenv("AGENTCH_DIARIZER", raising=False)
    monkeypatch.setattr(smoke.os, "getuid", lambda: 10001)
    monkeypatch.setattr(smoke, "network_interfaces", lambda: ["lo"])
    assert smoke.main([]) == 1
