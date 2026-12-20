"""Offline tests for the multi-window diarization evaluation harness (agentch/diarization_window_eval.py).

Fixtures are authored synthetic timelines rendered as constant-amplitude int16 PCM (amplitude
encodes the authored "voice"; 0 is explicit silence). The fake engine is an oracle that reads
the PCM it is actually given, so window offsets are proven by content, not by bookkeeping.
No model, network, credentials, transcript text or real recordings. Passing says nothing
about real diarization quality.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentch.diarization import DiarizationError
from agentch.diarization_window_eval import (
    MAX_EVAL_SAMPLES,
    EvalInputError,
    ValidatedWav,
    diarize_window,
    evaluate_wav,
    evaluate_windows,
    run_child,
    run_isolated,
)
from agentch.pcm_windows import PcmWindow, PcmWindowConfig, PcmWindowError, window_count
from agentch.streaming_pcm import PcmBlock

SR = 16_000
CFG = PcmWindowConfig(
    window_samples=60 * SR, overlap_samples=4 * SR, max_source_samples=MAX_EVAL_SAMPLES,
    max_block_samples=SR, max_windows=180,
)
REPO = Path(__file__).resolve().parents[1]
CHILD_ENV = {**os.environ, "PYTHONPATH": str(REPO)}


# --- fixtures --------------------------------------------------------------------------------


def render(seconds: int, turns: list[tuple[float, float, int]]) -> np.ndarray:
    """Authored timeline -> int16 PCM. Voice v is the constant amplitude 1000 * (v + 1)."""
    pcm = np.zeros(seconds * SR, dtype=np.int16)
    for start, end, voice in turns:
        pcm[round(start * SR) : round(end * SR)] = 1000 * (voice + 1)
    return pcm


def blocks(pcm: np.ndarray, size: int = 7_919) -> list[PcmBlock]:  # irregular, prime block size
    return [PcmBlock(i, pcm[i : i + size].copy()) for i in range(0, len(pcm), size)]


def write_wav(path: Path, pcm: np.ndarray, *, rate: int = SR, channels: int = 1) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(np.repeat(pcm, channels).astype("<i2").tobytes())
    return path


class OracleEngine:
    """sherpa-onnx-shaped fake. Reports constant nonzero runs as turns (window-relative seconds).

    Cluster numbers are window-local and deliberately permuted on odd calls. ``mode="ambiguous"``
    adds a second cluster active across the whole window on odd calls (contested evidence).
    """

    def __init__(self, mode: str = "clear", fail_on_call: int | None = None) -> None:
        self.mode = mode
        self.fail_on_call = fail_on_call
        self.calls = 0
        self.lengths: list[int] = []
        self.first_values: list[float] = []

    def process(self, audio: np.ndarray) -> SimpleNamespace:
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise RuntimeError("/secret/model/path exploded")
        assert audio.dtype == np.float32 and audio.ndim == 1
        self.lengths.append(len(audio))
        self.first_values.append(float(audio[0]))
        ints = np.round(audio * 32768).astype(np.int32)
        turns = []
        edges = np.flatnonzero(np.diff(ints)) + 1
        for start, end in zip(np.r_[0, edges], np.r_[edges, len(ints)]):
            value = int(ints[start])
            if value:
                voice = value // 1000 - 1
                cluster = (9 - voice) if self.calls % 2 == 0 else voice
                turns.append((start / SR, end / SR, cluster))
        if self.mode == "ambiguous" and self.calls % 2 == 0:
            turns.append((0.0, len(ints) / SR, 20))
        return SimpleNamespace(sort_by_start_time=lambda: [SimpleNamespace(start=s, end=e, speaker=k) for s, e, k in turns])


CLEAR_TIMELINE = [(50, 62, 0), (64, 110, 1), (110, 120, 0), (125, 150, 1)]


# --- scenarios -------------------------------------------------------------------------------


def test_clear_oracle_links_both_adjacencies_with_half_open_offsets():
    engine = OracleEngine()
    report = evaluate_windows(blocks(render(150, CLEAR_TIMELINE)), engine, CFG, expected_total_samples=150 * SR)
    spans = [(w.start_sample, w.end_sample, w.first_new_sample, w.is_tail) for w in report.windows]
    assert spans == [(0, 60 * SR, 0, False), (56 * SR, 116 * SR, 60 * SR, False), (112 * SR, 150 * SR, 116 * SR, True)]
    assert engine.calls == report.engine_calls == window_count(150 * SR, 60 * SR, 4 * SR) == 3
    assert engine.lengths == [60 * SR, 60 * SR, 38 * SR]
    # Content proves the engine got the right PCM: window 2 starts inside voice 0 (110-120 s).
    assert engine.first_values[2] == pytest.approx(1000 / 32768)
    assert [(a.overlap_start_sample, a.overlap_end_sample) for a in report.adjacencies] == [
        (56 * SR, 60 * SR), (112 * SR, 116 * SR)
    ]
    assert [(a.status, a.linked_pairs, a.unlinked_left_clusters, a.unlinked_right_clusters) for a in report.adjacencies] == [
        ("linked", 1, 0, 0), ("linked", 1, 0, 0)
    ]
    assert report.total_samples == 150 * SR


def test_ambiguous_oracle_leaves_adjacency_unknown():
    report = evaluate_windows(blocks(render(150, CLEAR_TIMELINE)), OracleEngine("ambiguous"), CFG)
    assert [a.status for a in report.adjacencies] == ["unknown", "unknown"]
    assert all(a.linked_pairs == 0 and a.unlinked_left_clusters >= 1 for a in report.adjacencies)


def test_explicit_silence_yields_no_turns_and_unknown_adjacency():
    report = evaluate_windows(blocks(np.zeros(150 * SR, dtype=np.int16)), OracleEngine(), CFG)
    assert all(w.turn_count == 0 and w.cluster_count == 0 for w in report.windows)
    assert [(a.status, a.linked_pairs, a.unlinked_left_clusters) for a in report.adjacencies] == [("no_active_overlap", 0, 0)] * 2


def test_speaker_change_inside_overlap_is_not_forced():
    # Voice 0 then voice 1 switch mid-overlap: two sequential links (permuted numbers), still exact.
    report = evaluate_windows(blocks(render(116, [(55, 58, 0), (58, 61, 1)])), OracleEngine(), CFG)
    assert [(a.status, a.linked_pairs) for a in report.adjacencies] == [("linked", 2)]


def test_exact_multiple_emits_no_extra_window():
    engine = OracleEngine()
    report = evaluate_windows(blocks(render(116, CLEAR_TIMELINE[:2])), engine, CFG)
    assert engine.calls == len(report.windows) == 2
    assert report.windows[-1].end_sample == 116 * SR and not report.windows[-1].is_tail


def test_single_short_window_has_no_adjacency():
    report = evaluate_windows(blocks(render(10, [(1, 9, 0)])), OracleEngine(), CFG)
    assert len(report.windows) == 1 and report.adjacencies == ()
    assert report.windows[0].is_tail


def test_seconds_convert_directly_to_samples():
    samples = np.frombuffer(np.full(SR, 500, dtype=np.int16).tobytes(), dtype=np.int16)
    window = PcmWindow(3, 1_000_003, 1_000_003 + SR, 1_000_003, samples, False)
    engine = SimpleNamespace(process=lambda a: SimpleNamespace(
        sort_by_start_time=lambda: [SimpleNamespace(start=1 / SR, end=0.5 + 3 / SR, speaker=4)]
    ))
    result = diarize_window(engine, window, "s")
    (turn,) = result.turns
    assert (turn.start_sample, turn.end_sample, turn.cluster) == (1_000_004, 1_000_003 + SR // 2 + 3, 4)


def test_turn_end_slightly_past_window_is_clamped():
    samples = np.frombuffer(np.ones(SR, dtype=np.int16).tobytes(), dtype=np.int16)
    window = PcmWindow(0, 0, SR, 0, samples, True)
    engine = SimpleNamespace(process=lambda a: SimpleNamespace(
        sort_by_start_time=lambda: [SimpleNamespace(start=0.5, end=1.3, speaker=0)]
    ))
    assert diarize_window(engine, window, "s").turns[0].end_sample == SR


# --- failure: nothing is returned ------------------------------------------------------------


def test_engine_failure_midstream_returns_nothing_and_hides_message():
    engine = OracleEngine(fail_on_call=2)
    with pytest.raises(DiarizationError) as info:
        evaluate_windows(blocks(render(150, CLEAR_TIMELINE)), engine, CFG)
    assert "secret" not in str(info.value) and "RuntimeError" in str(info.value)
    assert engine.calls == 2


def test_source_failure_midstream_returns_nothing():
    pcm = render(150, CLEAR_TIMELINE)

    def source():
        yield from blocks(pcm[: 70 * SR])
        raise OSError("decoder died")

    engine = OracleEngine()
    with pytest.raises(OSError):
        evaluate_windows(source(), engine, CFG)
    assert engine.calls == 1  # window 0 was provisional; no report exists


def test_gap_in_stream_is_rejected():
    parts = blocks(render(20, []))
    del parts[3]
    with pytest.raises(PcmWindowError):
        evaluate_windows(parts, OracleEngine(), CFG)


@pytest.mark.parametrize(
    "turns",
    [
        [(0.0, 0.1, k) for k in range(27)],  # > 26 clusters
        [(0.0, 0.1, 0)] * 2001,  # > turn cap
        [(0.5, 0.2, 0)],  # negative span
        [(70.0, 71.0, 0)],  # outside the window
        [(0.0, float("nan"), 0)],
        [(0.0, 1.0, True)],
    ],
)
def test_malformed_engine_output_rejects_whole_run(turns):
    engine = SimpleNamespace(process=lambda a: SimpleNamespace(
        sort_by_start_time=lambda: [SimpleNamespace(start=s, end=e, speaker=k) for s, e, k in turns]
    ))
    with pytest.raises(DiarizationError):
        evaluate_windows(blocks(render(30, [])), engine, CFG)


def test_config_above_eval_caps_is_rejected():
    big = PcmWindowConfig(window_samples=60 * SR, overlap_samples=0, max_source_samples=MAX_EVAL_SAMPLES + 1)
    with pytest.raises(EvalInputError):
        evaluate_windows([], OracleEngine(), big)


def test_stream_beyond_source_cap_is_rejected():
    small = PcmWindowConfig(window_samples=10 * SR, overlap_samples=SR, max_source_samples=20 * SR, max_windows=10)
    with pytest.raises(PcmWindowError):
        evaluate_windows(blocks(render(21, [])), OracleEngine(), small)


# --- WAV input -------------------------------------------------------------------------------


def test_wav_end_to_end_matches_block_path(tmp_path):
    pcm = render(150, CLEAR_TIMELINE)
    report = evaluate_wav(write_wav(tmp_path / "fixture.wav", pcm), OracleEngine(), CFG)
    assert report == evaluate_windows(blocks(pcm), OracleEngine(), CFG)


@pytest.mark.parametrize(
    "kwargs, message",
    [({"rate": 8000}, "16000 Hz"), ({"channels": 2}, "mono")],
)
def test_wav_format_rejected_before_inference(tmp_path, kwargs, message):
    path = write_wav(tmp_path / "bad.wav", render(5, []), **kwargs)
    engine = OracleEngine()
    with pytest.raises(EvalInputError, match=message):
        evaluate_wav(path, engine, CFG)
    assert engine.calls == 0


def test_wav_longer_than_cap_rejected_before_inference(tmp_path):
    path = write_wav(tmp_path / "long.wav", render(21, []))
    small = PcmWindowConfig(window_samples=10 * SR, overlap_samples=SR, max_source_samples=20 * SR, max_windows=10)
    engine = OracleEngine()
    with pytest.raises(EvalInputError, match="longer than the sample cap"):
        evaluate_wav(path, engine, small)
    assert engine.calls == 0


def test_truncated_wav_fails_at_eof_without_report(tmp_path):
    path = write_wav(tmp_path / "trunc.wav", render(130, CLEAR_TIMELINE))
    with path.open("r+b") as handle:
        handle.truncate(path.stat().st_size - 20 * SR * 2)
    engine = OracleEngine()
    with pytest.raises(EvalInputError, match="truncated"):
        evaluate_wav(path, engine, CFG)
    # Data ends at 110 s: window 0 ran, window [56 s, 116 s) never completed, nothing was returned.
    assert engine.calls == 1


def test_symlink_directory_and_garbage_rejected(tmp_path):
    real = write_wav(tmp_path / "real.wav", render(2, []))
    link = tmp_path / "link.wav"
    link.symlink_to(real)
    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"not a wav" * 10)
    for path in (link, tmp_path, garbage, tmp_path / "missing.wav"):
        with pytest.raises(EvalInputError) as info:
            with ValidatedWav(path):
                pass
        assert str(tmp_path) not in str(info.value)


def test_oversized_file_rejected_by_size(tmp_path):
    path = tmp_path / "big.wav"
    path.write_bytes(b"\0" * (10 * SR * 2 + 70 * 1024))
    with pytest.raises(EvalInputError, match="larger"):
        with ValidatedWav(path, max_samples=10 * SR):
            pass


# --- CLI -------------------------------------------------------------------------------------


def cli_args(tmp_path: Path, wav: Path, **overrides) -> SimpleNamespace:
    values = dict(
        wav=wav, segmentation_model=tmp_path / "seg.onnx", embedding_model=tmp_path / "emb.onnx",
        cluster_threshold=0.5, max_seconds=180, window_seconds=60, overlap_seconds=4, timeout_seconds=30,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_child_output_is_bounded_and_has_no_paths_or_labels(tmp_path):
    wav = write_wav(tmp_path / "fixture-private-name.wav", render(150, CLEAR_TIMELINE))
    result = run_child(cli_args(tmp_path, wav), engine_factory=lambda args: OracleEngine())
    text = json.dumps(result)
    assert result["result"] == "ok" and result["engine_calls"] == 3
    assert str(tmp_path) not in text and "fixture-private-name" not in text
    assert all(f'"{key}"' not in text for key in ("cluster", "speaker", "scope", "candidate", "label"))
    assert "candidate-" not in text
    assert len(text) < 8192


def test_child_validates_wav_before_loading_models(tmp_path):
    wav = write_wav(tmp_path / "x.wav", render(5, []), rate=8000)
    loaded = []
    result = run_child(cli_args(tmp_path, wav), engine_factory=lambda args: loaded.append(1))
    assert result["result"] == "fail" and loaded == []


def test_child_rejects_bad_overlap(tmp_path):
    wav = write_wav(tmp_path / "x.wav", render(5, []))
    result = run_child(cli_args(tmp_path, wav, window_seconds=6, overlap_seconds=4), engine_factory=lambda a: OracleEngine())
    assert result["result"] == "fail" and "half" in result["reason"]


def test_isolated_child_timeout_is_enforced():
    result = run_isolated([], 1, command=[sys.executable, "-c", "import time; time.sleep(30)"])
    assert result == {"result": "fail", "reason": "timeout after 1s (model load + inference)"}


def test_isolated_child_garbage_and_oversized_output_rejected():
    assert run_isolated([], 10, command=[sys.executable, "-c", "print('nope')"])["result"] == "fail"
    big = f"print('x' * {70 * 1024})"
    assert "size cap" in run_isolated([], 10, command=[sys.executable, "-c", big])["reason"]


def test_isolated_child_byte_cap_terminates_a_still_running_writer():
    command = [sys.executable, "-c", "import os,time; os.write(1,b'x'*70000); time.sleep(30)"]
    assert run_isolated([], 5, command=command)["reason"] == "child output exceeded the size cap"


def test_cli_does_not_accept_an_unbounded_child_mode():
    from agentch.diarization_window_eval import build_parser

    required = ["--wav", "x.wav", "--segmentation-model", "/a.onnx", "--embedding-model", "/b.onnx"]
    for flag in ("--child", "--chi"):
        with pytest.raises(SystemExit):
            build_parser().parse_args([*required, flag])


def test_isolated_child_bad_status_type_fails_without_output():
    command = [sys.executable, "-c", 'import json; print(json.dumps(dict(result=[])))']
    assert run_isolated([], 5, command=command)["reason"] == "child returned an unexpected result"


def test_cli_rejects_length_over_ceiling(tmp_path):
    from agentch.diarization_window_eval import main

    with pytest.raises(SystemExit):
        main(["--wav", "x.wav", "--segmentation-model", "/a.onnx", "--embedding-model", "/b.onnx", "--max-seconds", "181"])


def test_real_cli_child_with_missing_models_fails_without_paths(tmp_path):
    wav = write_wav(tmp_path / "x.wav", render(5, [(1, 4, 0)]))
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "diarization_window_eval.py"), "--wav", str(wav),
         "--segmentation-model", str(tmp_path / "missing-seg.onnx"),
         "--embedding-model", str(tmp_path / "missing-emb.onnx"), "--timeout-seconds", "60"],
        capture_output=True, timeout=90, check=False, cwd=REPO, env=CHILD_ENV,
    )
    out = json.loads(proc.stdout)
    assert proc.returncode == 1 and out["result"] == "fail" and "ConfigError" in out["reason"]
    assert str(tmp_path) not in proc.stdout.decode()


# --- optional real-model run (skipped unless explicit model paths are given) ------------------


@pytest.mark.skipif(
    not (os.environ.get("AGENTCH_EVAL_SEGMENTATION_MODEL") and os.environ.get("AGENTCH_EVAL_EMBEDDING_MODEL")),
    reason="real sherpa-onnx models not provided",
)
def test_real_models_on_generated_tones(tmp_path):
    wav = tmp_path / "synthetic.wav"
    subprocess.run([sys.executable, str(REPO / "scripts" / "generate_diarization_eval_wav.py"), str(wav)], check=True)
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "diarization_window_eval.py"), "--wav", str(wav),
         "--segmentation-model", os.environ["AGENTCH_EVAL_SEGMENTATION_MODEL"],
         "--embedding-model", os.environ["AGENTCH_EVAL_EMBEDDING_MODEL"], "--timeout-seconds", "300"],
        capture_output=True, timeout=330, check=False, cwd=REPO, env=CHILD_ENV,
    )
    out = json.loads(proc.stdout)
    # Plumbing only: link status is reported, not asserted.
    assert out["result"] == "ok", out
    assert out["engine_calls"] == len(out["windows"]) == 3
