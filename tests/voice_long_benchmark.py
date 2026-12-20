"""Subprocess helpers for the opt-in synthetic Japanese review benchmark. Never read real recordings."""

from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import wave

import numpy as np

from agentch.config import Settings
from agentch.timeutil import from_ms

PAGE_SIZE = 8
INTERRUPTED = 75


def generate_timeline(root: Path, hours: int) -> Path:
    """Ten bounded utterances per cycle. No whole recording in memory or on disk as PCM."""
    from scripts.evaluate_speaker_screen import _PROBES, _mix, _render

    if hours not in (1, 12, 18):
        raise ValueError("use the fixed one-hour or all-day trials")
    voices = [("Kyoko", i) for i in range(4)] + [("Flo", 1), ("Sandy", 2), ("Eddy", 0), ("Reed", 3)]
    lines = [_render(root, voice, _PROBES[i], 155 + 10 * i) for voice, i in voices]
    overlap = _mix(lines[0], lines[4])
    quiet = lines[1].astype(np.float64)
    # -58 dBFS RMS, below the embedding screen's active-frame threshold. VAD should still retain it.
    quiet = np.rint(quiet * ((32768 * 10 ** (-58 / 20)) / np.sqrt(np.mean(quiet ** 2)))).astype(np.int16)
    wav = root / "cycle.wav"
    with wave.open(str(wav), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        for samples in [*lines, overlap, quiet]:
            output.writeframes(bytes(5 * 16000 * 2))
            output.writeframes(samples.astype("<i2").tobytes())
            output.writeframes(bytes((55 * 16000 - len(samples)) * 2))
    ffmpeg = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1"]
    flac = root / "cycle.flac"
    result = root / "japanese.mka"
    subprocess.run([*ffmpeg, "-i", str(wav), "-c:a", "flac", str(flac)], check=True, timeout=120)
    subprocess.run([*ffmpeg, "-stream_loop", str(6 * hours - 1), "-i", str(flac), "-c:a", "copy", str(result)],
                   check=True, timeout=180)
    return result


def _peak(who: int) -> float:
    return round(resource.getrusage(who).ru_maxrss / (1024 ** 2 if sys.platform == "darwin" else 1024), 2)


def _observe() -> None:
    """Only the pytest parent supplies a synthetic context and the isolated archive path."""
    request = json.load(sys.stdin)
    settings = Settings.from_env()
    now = from_ms(request["clock_ms"])
    target = request["recording_id"]
    if settings.transcription_provider != "fake" or settings.data_dir.resolve().parent != Path.cwd().resolve():
        raise ValueError("expected the disposable test archive")
    stage = request["stage"]
    if stage == "transcribe":
        from agentch.runtime import build_worker

        worker = build_worker(settings, {})
        worker._clock = lambda: now
        try:
            if not worker.run_once() or worker.run_once():
                raise AssertionError("expected one generated recording")
            calls = worker._provider.calls
            if not calls or any(call.recording_id != target for call in calls):
                raise AssertionError("worker ran on another fixture")
        finally:
            worker.close()
        print(json.dumps({"calls": len(calls), "peak_mib": _peak(resource.RUSAGE_SELF),
                          "ffmpeg_mib": _peak(resource.RUSAGE_CHILDREN)}))
        return

    from agentch.voice_reference_pilot import (
        PilotDependencies, build_review_models, load_pilot_config, review_recording,
    )

    config = load_pilot_config(Path("pilot-config.json").resolve(), settings)
    if stage not in {"interrupt", "resume"} or config.embedding_model is None:
        raise ValueError("unexpected test stage")
    # This benchmark keeps the two local model sessions warm for a single process.
    # Each page still rereads the key, witness, archive and eligibility of every reference.
    models = build_review_models(settings, config.embedding_model)
    deps = PilotDependencies(clock=lambda: now, review_factory=lambda settings, model: models)
    cursor = request["cursor"]
    completed = []
    while True:
        result = review_recording(config, settings, deps, recording_id=target, limit=PAGE_SIZE, cursor=cursor)
        if not result["ok"]:
            raise RuntimeError(f"local review refused: {result['code']}")
        assert result["recording_id"] == target and result["recording_start"]
        assert result["requires_human_confirmation"] is True and result["calibrated"] is False
        for item in result["windows"]:
            expected = request["fixture_person"] if item["state"] == "candidate" else None
            assert item["candidate_person_id"] == expected
        rows = [
            (w["segment_id"], w["start_ms"], w["end_ms"], w["state"])
            for w in result["windows"]
        ]
        if stage == "interrupt" and len(completed) == 2 * PAGE_SIZE:
            # Record the third page's bounds for the test oracle only. The next process gets
            # the last committed cursor and no cached suggestions or source material.
            print(json.dumps({"committed": completed, "cursor": cursor, "lost": [w[:3] for w in rows],
                              "peak_mib": _peak(resource.RUSAGE_SELF)}), flush=True)
            os._exit(INTERRUPTED)
        completed.extend(rows)
        cursor = result["next_cursor"]
        if cursor is None:
            break
    if stage != "resume":
        raise AssertionError("no interruption")
    print(json.dumps({"committed": completed, "peak_mib": _peak(resource.RUSAGE_SELF)}))


def measure(pilot, recording_id: str, stage: str, cursor: str | None = None) -> dict:
    from agentch.timeutil import to_ms

    env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
    tests = Path(__file__).resolve().parent
    env.update(PYTHONPATH=os.pathsep.join((str(tests.parent), str(tests))), OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", AGENTCH_DATA_DIR=str(pilot.root / "data"),
               AGENTCH_TRANSCRIPTION_PROVIDER="fake", AGENTCH_VAD_MODE="preserve",
               AGENTCH_WAV_BLOCK_COMMITMENTS_ENABLED="1", AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED="1")
    if stage != "transcribe":
        for name in ("AGENTCH_DIARIZER", "AGENTCH_DIARIZER_SEGMENTATION_MODEL", "AGENTCH_DIARIZER_EMBEDDING_MODEL"):
            env[name] = os.environ[name]
    request = {"clock_ms": to_ms(pilot.harness.clock()), "recording_id": recording_id, "cursor": cursor,
               "fixture_person": pilot.person["person_id"], "stage": stage}
    started = time.monotonic()
    child = subprocess.run(
        [sys.executable, "-c", "from voice_long_benchmark import _observe; _observe()"],
        input=json.dumps(request), text=True, stdout=subprocess.PIPE, env=env, cwd=pilot.root, timeout=5400,
    )
    seconds = round(time.monotonic() - started, 3)
    if child.returncode != (INTERRUPTED if stage == "interrupt" else 0):
        raise RuntimeError(f"benchmark process failed: {stage}, status {child.returncode}")
    return {**json.loads(child.stdout), "seconds": seconds}
