"""Real-model smoke for the opt-in sherpa-onnx diarizer (Linux container, offline).

Runs INSIDE the worker image built from the Dockerfile `diarization` target, started through
docker-compose.yml + docker-compose.diarization.yml with the two operator-provided model files
bind-mounted read-only. It never downloads anything and needs no network.

What it checks (and only this):

1. Environment: non-root uid; optionally that the only network interface is loopback
   (--require-no-network, for a container started with network_mode: none); optionally the
   SHA-256 of the two mounted model files (--segmentation-sha256 / --embedding-sha256).
2. The production worker factory (agentch.runtime.build_worker) builds the real sherpa-onnx
   diarizer from the mounted models: the pinned Python distribution and a native library mapping are present, and
   the engine is a sherpa_onnx object, not a stand-in.
3. Direct analysis of an all-zero (silent) recording returns unknown (None) for its span.
4. One programmatically generated voiced-tone WAV (harmonic pulse train with a syllable-like
   envelope; no downloaded or recorded human voice) is uploaded through the real API
   (FastAPI TestClient, real ingest token) and processed by the real worker job with the fake
   transcription provider. The job must call the native engine exactly once and finish with
   diarization_status 'completed' (never silently 'not_attempted' or 'failed'). Segment
   offsets must be valid and every speaker view anonymous (label A-Z or unknown, no
   display name, opaque speaker id, relation unknown).

5. Multi-window harness: an 18 s generated WAV (tone, engineered digital silence around the
   second window overlap, tone in the final partial window) is written into this run's
   disposable data directory and evaluated by the installed agentch.diarization_window_eval
   in its isolated child process (8 s windows, 2 s overlap, same mounted models). Asserted:
   more than one real engine call, the exact original-sample half-open window layout with a
   final partial tail, exact overlap ranges, and that the silent overlap is
   no_active_overlap with zero links. Statuses/turn counts elsewhere are reported only.

What it does NOT claim: a synthetic tone says nothing about speaker-separation quality. Whether
the tone segment ends up labeled or unknown is reported, not asserted. Mixed/unknown boundary
alignment is covered deterministically by the unit tests (align_turns_to_spans), not here.

Output is a JSON summary on stdout (no tokens, no host paths). Exit 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
SEGMENTATION_TARGET = "/models/diarization/segmentation.onnx"
EMBEDDING_TARGET = "/models/diarization/embedding.onnx"
SPEAKER_ID_RE = re.compile(r"^spk_[0-9a-f]{32}$")
MAX_JOB_ITERATIONS = 10
# Leading silence, voiced tone, trailing silence (ms). Short so the whole run stays fast.
TONE_LAYOUT_MS = (1000, 4000, 1000)

# Multi-window stage. Windows [0,8) [6,14) [12,18) s: overlap 1 (6-8 s) lies inside tone A,
# overlap 2 (12-14 s) lies inside digital silence (10-15.5 s) with >= 1.5 s margin on both
# sides; the final window is a 6 s partial tail ending at the source end.
WINDOW_EVAL_LAYOUT_MS = (("silence", 1000), ("tone", 9000), ("silence", 5500), ("tone", 2500))
WINDOW_EVAL_WINDOW_SECONDS = 8
WINDOW_EVAL_OVERLAP_SECONDS = 2
WINDOW_EVAL_MAX_SECONDS = 20
WINDOW_EVAL_CHILD_TIMEOUT_SECONDS = 90
WINDOW_EVAL_TOTAL_SAMPLES = SAMPLE_RATE * sum(ms for _, ms in WINDOW_EVAL_LAYOUT_MS) // 1000
# (index, start_sample, end_sample, first_new_sample, is_tail), original 16 kHz timeline.
WINDOW_EVAL_EXPECTED_WINDOWS = (
    (0, 0, 128_000, 0, False),
    (1, 96_000, 224_000, 128_000, False),
    (2, 192_000, 288_000, 224_000, True),
)
WINDOW_EVAL_EXPECTED_OVERLAPS = ((0, 1, 96_000, 128_000), (1, 2, 192_000, 224_000))
WINDOW_EVAL_SILENT_ADJACENCY = 1
WINDOW_EVAL_STATUSES = {"linked", "partial", "unknown", "no_active_overlap"}


class SmokeFailure(Exception):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)


def voiced_tone(duration_ms: int, *, f0: float = 130.0, seed: int = 7) -> np.ndarray:
    """Float samples of a deterministic voiced-like tone: harmonics 1..20 (1/k roll-off) of a
    slightly vibrato'd f0 under a smooth 8 Hz amplitude envelope, plus faint noise. Not a human voice."""
    count = SAMPLE_RATE * duration_ms // 1000
    t = np.arange(count) / SAMPLE_RATE
    phase = 2 * np.pi * np.cumsum(f0 * (1.0 + 0.02 * np.sin(2 * np.pi * 5.0 * t))) / SAMPLE_RATE
    signal = sum(np.sin(k * phase) / k for k in range(1, 21))
    envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t - np.pi / 2) ** 2
    signal = signal * envelope
    signal = 0.3 * signal / np.max(np.abs(signal))
    rng = np.random.default_rng(seed)
    return signal + rng.normal(0.0, 0.0003, count)


def tone_recording_pcm() -> np.ndarray:
    """int16 PCM: silence, voiced tone, silence (TONE_LAYOUT_MS)."""
    lead, voiced, tail = TONE_LAYOUT_MS
    pieces = [
        np.zeros(SAMPLE_RATE * lead // 1000),
        voiced_tone(voiced),
        np.zeros(SAMPLE_RATE * tail // 1000),
    ]
    signal = np.concatenate(pieces)
    return np.clip(np.round(signal * 32767), -32768, 32767).astype(np.int16)


def window_eval_pcm() -> np.ndarray:
    """int16 PCM for the multi-window stage (WINDOW_EVAL_LAYOUT_MS); silence is exact zeros."""
    pieces = []
    for number, (kind, ms) in enumerate(WINDOW_EVAL_LAYOUT_MS):
        if kind == "silence":
            pieces.append(np.zeros(SAMPLE_RATE * ms // 1000))
        else:
            pieces.append(voiced_tone(ms, f0=130.0 + 80.0 * (number // 2), seed=7 + number))
    signal = np.concatenate(pieces)
    return np.clip(np.round(signal * 32767), -32768, 32767).astype(np.int16)


def validate_window_report(report: object) -> dict:
    """Checks the harness JSON for the multi-window stage; returns a compact summary.

    Only structure that the harness guarantees for this input is asserted (layout, overlap
    ranges, engine calls, the engineered silent overlap). Cluster matches are reported only.
    """
    check(isinstance(report, dict), "window eval returned no object")
    check(report.get("result") == "ok", f"window eval failed: {report.get('reason', 'no reason')}")
    check(report.get("sample_rate") == SAMPLE_RATE, "window eval sample rate")
    check(report.get("total_samples") == WINDOW_EVAL_TOTAL_SAMPLES, "window eval did not consume exactly the WAV")
    check(report.get("window_samples") == WINDOW_EVAL_WINDOW_SECONDS * SAMPLE_RATE, "window eval window size")
    check(report.get("overlap_samples") == WINDOW_EVAL_OVERLAP_SECONDS * SAMPLE_RATE, "window eval overlap size")
    preview = report.get("speaker_preview")
    check(isinstance(preview, dict), "recording-local preview missing")
    preview_counts = [preview.get(key) for key in (
        "candidate_samples", "silence_samples", "unknown_unlinked_samples",
        "unknown_overlap_samples", "unknown_disagreement_samples",
    )]
    check(all(type(n) is int and n >= 0 for n in preview_counts), "invalid preview counts")
    check(
        sum(preview_counts) == preview.get("covered_samples") == WINDOW_EVAL_TOTAL_SAMPLES,
        "recording-local preview does not cover the source exactly once",
    )
    windows, adjacencies = report.get("windows"), report.get("adjacencies")
    check(isinstance(windows, list) and isinstance(adjacencies, list), "window eval lists missing")
    calls = report.get("engine_calls")
    check(isinstance(calls, int) and calls > 1 and calls == len(windows), f"engine_calls {calls} for {len(windows)} windows")
    layout = tuple(
        (w.get("index"), w.get("start_sample"), w.get("end_sample"), w.get("first_new_sample"), w.get("is_tail"))
        for w in windows
    )
    check(layout == WINDOW_EVAL_EXPECTED_WINDOWS, f"unexpected window layout {layout}")
    # Half-open [start, end): each window overlaps its predecessor, new samples start exactly at
    # the previous end, and the tail ends exactly at the source end.
    for prev, cur in zip(layout, layout[1:]):
        check(cur[1] < prev[2] == cur[3] < cur[2], "windows are not half-open and contiguous")
    check(layout[-1][2] == WINDOW_EVAL_TOTAL_SAMPLES and layout[-1][4], "final partial window missing")
    ranges = tuple(
        (a.get("left_index"), a.get("right_index"), a.get("overlap_start_sample"), a.get("overlap_end_sample"))
        for a in adjacencies
    )
    check(ranges == WINDOW_EVAL_EXPECTED_OVERLAPS, f"unexpected overlap ranges {ranges}")
    statuses = [a.get("status") for a in adjacencies]
    check(all(s in WINDOW_EVAL_STATUSES for s in statuses), f"unknown adjacency status {statuses}")
    silent = adjacencies[WINDOW_EVAL_SILENT_ADJACENCY]
    check(
        silent.get("status") == "no_active_overlap" and silent.get("linked_pairs") == 0
        and silent.get("unlinked_left_clusters") == 0 and silent.get("unlinked_right_clusters") == 0,
        f"engineered silent overlap was not empty: {silent}",
    )
    check(statuses.count("no_active_overlap") >= 1, "no no_active_overlap adjacency")
    return {
        "result": "pass",
        "mode": "isolated_child",
        "engine_calls": calls,
        "total_samples": report["total_samples"],
        "preview_covered_samples": preview["covered_samples"],
        "windows": [list(w) for w in layout],
        "turn_counts": [w.get("turn_count") for w in windows],  # reported only
        "adjacency_statuses": statuses,  # only the silent one is asserted
        "linked_pairs": [a.get("linked_pairs") for a in adjacencies],
        "silent_overlap": {"status": silent["status"], "linked_pairs": silent["linked_pairs"]},
    }


def run_window_eval(work_dir: Path) -> dict:
    """Writes the generated WAV into the disposable dir and runs the installed harness in its child."""
    from agentch import diarization_window_eval as harness

    module_path = Path(harness.__file__).resolve()
    check("site-packages" in module_path.parts, "window eval harness is not the installed package")
    wav_path = work_dir / "window-eval.wav"
    child_argv = [
        "--wav", str(wav_path),
        "--segmentation-model", SEGMENTATION_TARGET,
        "--embedding-model", EMBEDDING_TARGET,
        "--max-seconds", str(WINDOW_EVAL_MAX_SECONDS),
        "--window-seconds", str(WINDOW_EVAL_WINDOW_SECONDS),
        "--overlap-seconds", str(WINDOW_EVAL_OVERLAP_SECONDS),
        "--timeout-seconds", str(WINDOW_EVAL_CHILD_TIMEOUT_SECONDS),
    ]
    # Same child entry as the harness CLI, plus -I so neither cwd nor PYTHON* env can shadow it.
    command = [sys.executable, "-I", "-c",
               "from agentch.diarization_window_eval import child_main; raise SystemExit(child_main())"]
    try:
        wav_path.write_bytes(wav_bytes(window_eval_pcm()))
        report = harness.run_isolated(child_argv, WINDOW_EVAL_CHILD_TIMEOUT_SECONDS, command=command)
    finally:
        wav_path.unlink(missing_ok=True)
    return validate_window_report(report)


def wav_bytes(samples: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(samples.astype("<i2").tobytes())
    return buffer.getvalue()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def network_interfaces() -> list[str]:
    lines = Path("/proc/net/dev").read_text().splitlines()[2:]
    return sorted(line.split(":", 1)[0].strip() for line in lines if ":" in line)


def loaded_native_libraries() -> list[str]:
    """Basenames of mapped shared objects whose name mentions sherpa or onnxruntime."""
    names = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = line.split()[-1] if len(line.split()) >= 6 else ""
        base = os.path.basename(path)
        if ".so" in base and ("sherpa" in base or "onnxruntime" in base):
            names.add(base)
    return sorted(names)


class CountingEngine:
    """Delegates to the real native engine and records each call's raw turns (for evidence only)."""

    def __init__(self, real: object) -> None:
        self._real = real
        self.calls = 0
        self.raw_turns: list[list[tuple[float, float, int]]] = []

    def process(self, audio: np.ndarray):  # noqa: ANN201 - native result type
        self.calls += 1
        result = self._real.process(audio)
        self.raw_turns.append(
            [(float(t.start), float(t.end), int(t.speaker)) for t in result.sort_by_start_time()]
        )
        return result

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self._real, name)


def run(args: argparse.Namespace) -> dict:
    summary: dict = {}
    uid = os.getuid()
    summary["uid"] = uid
    check(uid != 0, "the smoke must not run as root")
    interfaces = network_interfaces()
    summary["network_interfaces"] = interfaces
    if args.require_no_network:
        check(interfaces == ["lo"], f"expected only loopback, found {interfaces}")

    check(os.environ.get("AGENTCH_DIARIZER") == "sherpa-onnx", "AGENTCH_DIARIZER must be sherpa-onnx")
    check(os.environ.get("AGENTCH_TRANSCRIPTION_PROVIDER") == "fake", "only the fake provider is allowed")
    check(not os.environ.get("OPENAI_API_KEY") and not os.environ.get("OPENAI_API_KEY_FILE"), "an OpenAI key is set")

    for label, target, expected in (
        ("segmentation", SEGMENTATION_TARGET, args.segmentation_sha256),
        ("embedding", EMBEDDING_TARGET, args.embedding_sha256),
    ):
        path = Path(os.environ[f"AGENTCH_DIARIZER_{label.upper()}_MODEL"])
        check(str(path) == target, f"{label} model is not at the overlay's fixed path")
        check(not os.access(path, os.W_OK), f"{label} model is writable inside the container")
        if expected:
            actual = sha256_file(path)
            check(actual == expected.lower(), f"{label} model digest mismatch")
            summary[f"{label}_sha256"] = actual

    # Imported here so the pure helpers above can be tested without the optional extra.
    from fastapi.testclient import TestClient

    from agentch.api import create_app
    from agentch.audio import PcmAudio
    from agentch.auth import create_token
    from agentch.config import Settings
    from agentch.db import connect
    from agentch.diarization import SegmentSpan
    from agentch.diarizer_sherpa import SHERPA_ONNX_PINNED_VERSION, SherpaOnnxDiarizer
    from agentch.runtime import build_worker
    from agentch.timeutil import to_ms, utc_now

    data_root = Path(os.environ.get("AGENTCH_DATA_DIR", "/data"))
    data_dir = Path(tempfile.mkdtemp(prefix="diarization-smoke-", dir=data_root))
    env = dict(os.environ, AGENTCH_DATA_DIR=str(data_dir))
    settings = Settings.from_env(env)

    worker = build_worker(settings, env)  # production factory: real decoder, real diarizer
    try:
        diarizer = worker._diarizer  # noqa: SLF001 - smoke inspects the wiring on purpose
        check(isinstance(diarizer, SherpaOnnxDiarizer), "worker has no sherpa-onnx diarizer")
        real_engine = diarizer._engine  # noqa: SLF001
        engine_type = f"{type(real_engine).__module__}.{type(real_engine).__name__}"
        summary["engine_type"] = engine_type
        check(engine_type.startswith("sherpa_onnx"), f"engine is not a sherpa_onnx object: {engine_type}")
        import importlib.metadata

        summary["sherpa_onnx_version"] = importlib.metadata.version("sherpa-onnx")
        check(summary["sherpa_onnx_version"] == SHERPA_ONNX_PINNED_VERSION, "unexpected sherpa-onnx version")
        libraries = loaded_native_libraries()
        summary["native_libraries"] = libraries
        check(any("sherpa" in lib for lib in libraries), "no sherpa-onnx native library is mapped")
        # onnxruntime may be linked into the sherpa-onnx module or shipped beside it: reported only.
        counter = CountingEngine(real_engine)
        diarizer._engine = counter  # noqa: SLF001

        # 3. Direct silence analysis: unknown, whatever the raw output.
        silent = PcmAudio(np.zeros(SAMPLE_RATE * 3, dtype=np.int16), SAMPLE_RATE)
        silent_keys = list(diarizer.assign(silent, [SegmentSpan(1, 0, 3000)]))
        check(counter.calls == 1, "native engine was not called for the silent input")
        summary["silence"] = {"assignment": silent_keys, "raw_turns": len(counter.raw_turns[-1])}
        check(silent_keys == [None], f"silent input was not unknown: {silent_keys}")

        # 4. Real API upload + real worker job.
        app = create_app(settings)
        conn = connect(settings.db_path)
        try:
            now = to_ms(utc_now())
            ingest = create_token(conn, name="diarization-smoke-ingest", scope="ingest", now_ms=now)[1]
            read = create_token(conn, name="diarization-smoke-read", scope="read", now_ms=now)[1]
        finally:
            conn.close()
        calls_before_job = counter.calls
        with TestClient(app) as client:
            response = client.post(
                "/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {ingest}"},
                data={"model": "whisper-1", "source": "manual"},
                files={"file": ("synthetic-tone.wav", wav_bytes(tone_recording_pcm()), "audio/wav")},
            )
            check(response.status_code == 202, f"upload returned {response.status_code}")
            recording_id = response.json()["agentch"]["recording_id"]
            for _ in range(MAX_JOB_ITERATIONS):
                if not worker.run_once():
                    break
            auth = {"Authorization": f"Bearer {read}"}
            recording = client.get(f"/v1/recordings/{recording_id}", headers=auth).json()
            segments = client.get(f"/v1/recordings/{recording_id}/segments", headers=auth).json()["segments"]

        job_calls = counter.calls - calls_before_job
        summary["job"] = {
            "status": recording["status"],
            "diarization_status": recording["diarization_status"],
            "native_calls": job_calls,
            "raw_turns": counter.raw_turns[-1] if job_calls else None,
            "duration_ms": recording["duration_ms"],
            "transcription_provider": recording["transcription"]["provider"],
        }
        check(recording["status"] == "transcribed", f"recording status {recording['status']}")
        check(recording["transcription"]["provider"] == "fake", "not transcribed by the fake provider")
        check(job_calls == 1, f"worker job called the native engine {job_calls} times, want 1")
        check(
            recording["diarization_status"] == "completed",
            f"diarization_status {recording['diarization_status']}, want completed",
        )
        duration_ms = recording["duration_ms"]
        check(isinstance(duration_ms, int) and duration_ms > 0, "recording has no measured duration")
        check(segments, "the job produced no segments")
        views = []
        for seg in segments:
            citation, speaker = seg["citation"], seg["speaker"]
            start, end = citation["start_ms"], citation["end_ms"]
            check(isinstance(start, int) and isinstance(end, int), "segment offsets are not integers")
            check(0 <= start < end <= duration_ms, f"invalid segment offsets {start}-{end} (duration {duration_ms})")
            check(speaker["display_name"] is None, "a display name was inferred")
            check(speaker["relation_to_owner"] == "unknown", "a relation to the owner was inferred")
            if speaker["label"] is None:
                check(speaker["status"] == "unknown" and speaker["speaker_id"] is None, "malformed unknown speaker")
            else:
                check(re.fullmatch(r"[A-Z]", speaker["label"]) is not None, "speaker label is not anonymous")
                check(speaker["status"] == "labeled", "labeled speaker has the wrong status")
                check(SPEAKER_ID_RE.fullmatch(speaker["speaker_id"] or "") is not None, "speaker id is not opaque")
            views.append({"start_ms": start, "end_ms": end, "speaker_label": speaker["label"]})
        summary["job"]["segments"] = views
    finally:
        worker.close()

    # 5. Drop references to the short-smoke engine before loading it again in the child.
    del worker, diarizer, real_engine, counter
    summary["window_eval"] = run_window_eval(data_dir)
    summary["result"] = "pass"
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--require-no-network", action="store_true", help="fail unless only loopback exists")
    parser.add_argument("--segmentation-sha256", default="", help="expected digest of the mounted segmentation model")
    parser.add_argument("--embedding-sha256", default="", help="expected digest of the mounted embedding model")
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except SmokeFailure as exc:
        print(json.dumps({"result": "fail", "reason": str(exc)}), flush=True)
        return 1
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
