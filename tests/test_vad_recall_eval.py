"""Offline tests for the VAD recall benchmark (agentch/vad_recall_eval.py).

No model, no network, no real recordings: WAVs are synthetic constant-amplitude PCM, and the
Silero side is a fake runner or a fake executable that prints the whisper.cpp output contract.
Passing says nothing about real-world VAD quality.
"""

from __future__ import annotations

import json
import os
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from agentch.vad_recall_eval import (
    Clip,
    EvalInputError,
    ToolRunError,
    ToolUnavailableError,
    WhisperVadRunner,
    clip_to,
    evaluate,
    intersection_ms,
    load_manifest,
    main,
    merge_gaps,
    normalize,
    parse_segments,
    promotion_gate,
    read_wav,
    score_clip,
    subtract,
    total_ms,
    validate_candidates,
)

posix_only = pytest.mark.skipif(os.name != "posix", reason="fake executable uses a shebang")


def write_wav(path: Path, ms: int, loud: list[tuple[int, int]] = (), rate: int = 16_000, channels: int = 1) -> Path:
    samples = np.zeros(ms * rate // 1000 * channels, dtype=np.int16)
    for s, e in loud:
        samples[s * rate // 1000 * channels: e * rate // 1000 * channels] = 8000
    with wave.open(str(path), "wb") as h:
        h.setnchannels(channels)
        h.setsampwidth(2)
        h.setframerate(rate)
        h.writeframes(samples.tobytes())
    return path


def manifest(tmp_path: Path, clips: list[dict]) -> Path:
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"clips": clips}))
    return p


# ------------------------------------------------------------ interval math


def test_normalize_merges_overlaps_and_touching_and_drops_empty():
    assert normalize([(5, 10), (0, 3), (3, 4), (8, 12), (7, 7)]) == [(0, 4), (5, 12)]


def test_clip_to_source_timeline():
    assert clip_to([(-50, 100), (900, 1200), (1500, 1600)], 1000) == [(0, 100), (900, 1000)]


def test_merge_gaps_is_strictly_below_gap():
    assert merge_gaps([(0, 100), (199, 300)], 100) == [(0, 300)]
    assert merge_gaps([(0, 100), (200, 300)], 100) == [(0, 100), (200, 300)]
    assert merge_gaps([(0, 100), (200, 300)], 0) == [(0, 100), (200, 300)]


def test_intersection_subtract_total():
    assert intersection_ms([(0, 100), (200, 300)], [(50, 250)]) == 100
    assert subtract([(0, 100)], [(10, 20), (90, 200)]) == [(0, 10), (20, 90)]
    assert total_ms([(0, 10), (5, 20)]) == 20


# ------------------------------------------------------------ scoring


def _clip(**kw) -> Clip:
    base = dict(clip_id="c", wav=Path("x"), split="holdout", speech=[(100, 200), (500, 600)],
                quiet=[(500, 600)], noise=[(300, 400)], ambiguous=[(700, 800)])
    base.update(kw)
    return Clip(**base)


def test_score_counts_missed_quiet_noise_and_ambiguous():
    m = score_clip(_clip(), 1000, [(100, 200), (350, 450), (700, 750)], 0.9)
    assert m["speech_retained_ms"] == 100 and m["speech_ms"] == 200
    assert m["utterances_fully_missed"] == 1 and m["quiet_fully_missed"] == 1
    assert m["noise_retained_ms"] == 50
    assert m["ambiguous_retained_ms"] == 50  # reported, never counted as noise
    assert m["unlabeled_retained_ms"] == 50  # 400..450
    assert m["retained_ms"] == 250


def test_under_covered_uses_fraction():
    m = score_clip(_clip(), 1000, [(100, 185), (500, 600)], 0.9)
    assert m["utterances_fully_missed"] == 0 and m["utterances_under_covered"] == 1


def test_gate_fails_on_any_fully_missed_holdout_utterance():
    hold = {"utterances": 2, "utterances_fully_missed": 1, "quiet_fully_missed": 0, "speech_recall": 0.99}
    assert promotion_gate(hold, None, 0.98)["passed"] is False
    hold.update(utterances_fully_missed=0)
    assert promotion_gate(hold, {"speech_recall": 0.995}, 0.98)["passed"] is False
    assert promotion_gate(hold, {"speech_recall": 0.95}, 0.98)["passed"] is True
    assert promotion_gate(None, None, 0.98)["passed"] is False


# ------------------------------------------------------------ parameter constraints


@pytest.mark.parametrize("t", [0.0, 0.01, 0.99, 1.0, float("nan")])
def test_threshold_out_of_range_rejected(t):
    with pytest.raises(EvalInputError):
        validate_candidates([t], [400], 1500)


@pytest.mark.parametrize("p", [-1, 2001])
def test_pad_out_of_range_rejected(p):
    with pytest.raises(EvalInputError):
        validate_candidates([0.4], [p], 1500)


def test_default_like_values_accepted():
    validate_candidates([0.3, 0.4, 0.5], [350, 500], 1500)


# ------------------------------------------------------------ WAV + manifest


def test_read_wav_duration_and_format(tmp_path):
    assert read_wav(write_wav(tmp_path / "a.wav", 1234)).duration_ms == 1234
    with pytest.raises(EvalInputError):
        read_wav(write_wav(tmp_path / "b.wav", 100, rate=8000))
    with pytest.raises(EvalInputError):
        read_wav(write_wav(tmp_path / "c.wav", 100, channels=2))
    with pytest.raises(EvalInputError):
        read_wav(write_wav(tmp_path / "d.wav", 2000), max_seconds=1)


def test_manifest_rejects_labels_past_wav_end(tmp_path):
    write_wav(tmp_path / "a.wav", 1000)
    with pytest.raises(EvalInputError, match="outside"):
        load_manifest(manifest(tmp_path, [{"id": "a", "wav": "a.wav", "speech": [[0, 1001]]}]))


def test_manifest_rejects_quiet_outside_speech_and_overlapping_noise(tmp_path):
    write_wav(tmp_path / "a.wav", 1000)
    with pytest.raises(EvalInputError, match="quiet"):
        load_manifest(manifest(tmp_path, [{"id": "a", "wav": "a.wav", "speech": [[0, 100]], "quiet": [[50, 150]]}]))
    with pytest.raises(EvalInputError, match="overlap"):
        load_manifest(manifest(tmp_path, [{"id": "a", "wav": "a.wav", "speech": [[0, 100]], "noise": [[90, 200]]}]))


# ------------------------------------------------------------ tool contract


def test_parse_segments_centiseconds_and_ignores_noise_lines():
    out = "whisper_vad_init: loading\nSpeech segment 0: start = 29.00, end = 221.50\nDone\n"
    assert parse_segments(out, "cs", 3000) == [(290, 2215)]
    assert parse_segments("Speech segment 1: start = 0.29, end = 2.21", "s", 3000) == [(290, 2210)]


def test_parse_segments_rejects_unit_mismatch_and_reversed():
    with pytest.raises(ToolRunError, match="time-unit"):
        parse_segments("Speech segment 0: start = 0, end = 900", "s", 3000)
    with pytest.raises(ToolRunError):
        parse_segments("Speech segment 0: start = 50, end = 10", "cs", 3000)


def test_missing_tool_and_model(tmp_path):
    model = tmp_path / "m.bin"
    model.write_bytes(b"x")
    with pytest.raises(ToolUnavailableError, match="executable not found"):
        WhisperVadRunner(tmp_path / "nope", model).check()
    with pytest.raises(ToolUnavailableError, match="absolute"):
        WhisperVadRunner(Path("rel"), model).check()
    exe = tmp_path / "exe"
    exe.write_text("")
    exe.chmod(0o755)
    with pytest.raises(ToolUnavailableError, match="model not found"):
        WhisperVadRunner(exe, tmp_path / "missing.bin").check()


def test_command_uses_configured_flags(tmp_path):
    r = WhisperVadRunner(Path("/bin/x"), Path("/m.bin"), pad_flag="-vsp")
    assert r.command(Path("/a.wav"), 0.3, 350) == ["/bin/x", "-vm", "/m.bin", "-f", "/a.wav", "-vt", "0.30", "-vsp", "350"]


def _fake_exe(tmp_path: Path, body: str) -> Path:
    exe = tmp_path / "fake-vad"
    exe.write_text(f"#!{sys.executable}\nimport sys\n{body}\n")
    exe.chmod(0o755)
    return exe


@posix_only
def test_fake_executable_end_to_end_contract(tmp_path):
    exe = _fake_exe(tmp_path, "print('Speech segment 0: start = 10.00, end = 50.00')\n"
                              "assert sys.argv[sys.argv.index('-vt') + 1] == '0.40'")
    model = tmp_path / "m.bin"
    model.write_bytes(b"x")
    runner = WhisperVadRunner(exe, model)
    runner.check()
    assert runner(tmp_path / "a.wav", 0.4, 400, 1000) == [(100, 500)]


@posix_only
def test_fake_executable_nonzero_exit_and_output_cap(tmp_path):
    model = tmp_path / "m.bin"
    model.write_bytes(b"x")
    with pytest.raises(ToolRunError, match="status 3"):
        WhisperVadRunner(_fake_exe(tmp_path, "sys.exit(3)"), model)(tmp_path / "a.wav", 0.4, 400, 1000)
    big = _fake_exe(tmp_path, "sys.stdout.write('x' * 2_000_000)")
    with pytest.raises(ToolRunError, match="byte limit"):
        WhisperVadRunner(big, model)(tmp_path / "a.wav", 0.4, 400, 1000)


# ------------------------------------------------------------ evaluate with fake runner


def test_evaluate_with_fake_runner(tmp_path):
    write_wav(tmp_path / "h.wav", 4000, loud=[(500, 1500)])
    clips, durs = load_manifest(manifest(tmp_path, [
        {"id": "h", "wav": "h.wav", "split": "holdout", "speech": [[500, 1500], [3000, 3400]],
         "quiet": [[3000, 3400]], "noise": [[2000, 2500]]},
    ]))
    calls = []

    def fake(wav, t, pad, dur):
        calls.append((t, pad))
        return [(500 - pad, 1500 + pad), (3000, 3400 + 5000)] if t < 0.45 else [(500, 1500)]

    res = evaluate(clips, durs, fake, thresholds=[0.3, 0.5], pads_ms=[350], merge_gap_ms=0)
    assert calls == [(0.3, 350), (0.5, 350)]
    low, high = res["candidates"]
    assert low["pooled"]["speech_recall"] == 1.0
    assert low["pooled"]["retained_ms"] == 1700 + 1000  # second segment clipped at 4000
    assert high["pooled"]["quiet_fully_missed"] == 1 and high["gate"]["passed"] is False
    assert res["energy"]["per_clip"]["h"]["speech_ms"] == 1400


def test_cli_missing_tool_exits_2(tmp_path, capsys):
    write_wav(tmp_path / "a.wav", 1000)
    m = manifest(tmp_path, [{"id": "a", "wav": "a.wav", "speech": [[0, 500]]}])
    assert main(["--manifest", str(m)]) == 2
    assert "ToolUnavailableError" in capsys.readouterr().err
    assert main(["--manifest", str(m), "--energy-only"]) == 0


@posix_only
def test_fake_executable_deadline_applies_while_waiting_for_stdout(tmp_path):
    model = tmp_path / "m.bin"
    model.write_bytes(b"x")
    hanging = _fake_exe(tmp_path, "import time; time.sleep(5)")
    with pytest.raises(ToolRunError, match="timed out"):
        WhisperVadRunner(hanging, model, timeout_seconds=0.15)(tmp_path / "a.wav", 0.4, 400, 1000)
