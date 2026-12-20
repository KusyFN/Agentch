"""Offline restart and memory measurements on generated 1, 12 or 18 hour timelines.

Run as python -m scripts.benchmark_worker_restart --hours 12 --scenario resume.
Each stage runs in a new process. The only provider is the local fake. The clocks
advance past abandoned leases between processes without changing the system clock.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import closing
from datetime import timedelta
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any
import wave

import numpy as np

from agentch.auth import create_token
from agentch.config import Settings
from agentch.db import connect, init_db
from agentch.intake import IntakeRequest, register_upload, stage_upload
from agentch.jobs import INFLIGHT_UNCERTAIN_REASON
from agentch.providers import ChunkContext, FakeTranscriptionProvider
from agentch.runtime import build_worker
from agentch.storage import AudioStore
from agentch.streaming_pcm import PcmBlock
from agentch.timeutil import iso_from_ms, to_ms, utc_now

_PERIOD_MS = 600_000
_QUIET_START_MS = 120_000
_QUIET_END_MS = 122_000
_STOP = 75
_STAGES = {
    "steady": ("finish",),
    "resume": ("mid_write", "after_commit", "finish"),
    "uncertain": ("after_response", "finish"),
}


def _environment(root: Path) -> dict[str, str]:
    env = {k: os.environ[k] for k in ("PATH", "LC_ALL", "LANG") if k in os.environ}
    env.update(
        AGENTCH_DATA_DIR=str(root / "data"),
        AGENTCH_TRANSCRIPTION_PROVIDER="fake",
        AGENTCH_VAD_MODE="preserve",
        AGENTCH_TIMEZONE="Asia/Tokyo",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
    )
    return env


def _stage_inputs(root: Path, env: dict[str, str], *, count: int, periods: int) -> int:
    """88 s of tone, silence, 2 s near -63 dBFS, then more silence in each 10 min period."""
    ffmpeg = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1"]
    signal = (r"aevalsrc=if(lt(t\,88)\,0.15*sin(2*PI*440*t)\,"
              r"if(between(t\,120\,122)\,0.001*sin(2*PI*220*t)\,0)):s=16000:d=600")
    pulse = root / "pulse.flac"
    subprocess.run([*ffmpeg, "-f", "lavfi", "-i", signal, "-c:a", "flac", str(pulse)],
                   env=env, check=True, timeout=120)
    settings = Settings.from_env(env)
    init_db(settings.db_path)
    store = AudioStore(settings.audio_dir)
    store.ensure_layout()
    now = to_ms(utc_now())
    start = now - count * periods * _PERIOD_MS
    encoded = 0
    with closing(connect(settings.db_path)) as conn:
        token, _ = create_token(conn, name="generated fixture", scope="ingest", now_ms=now)
        for part in range(count):
            path = root / f"part-{part}.mka"
            # Give each simulated upload a distinct identity even if the waveform repeats.
            subprocess.run([*ffmpeg, "-stream_loop", str(periods - 1), "-i", str(pulse),
                            "-metadata", f"title=generated-part-{part}", "-c:a", "copy", str(path)],
                           env=env, check=True, timeout=180)
            encoded += path.stat().st_size
            with path.open("rb") as audio:
                staged = stage_upload(audio, store, settings.max_upload_bytes)
            when = iso_from_ms(start + part * periods * _PERIOD_MS)
            register_upload(conn, store, settings, staged, IntakeRequest("manual", token, None, when, path.name, None),
                            now + part)
            path.unlink()
        assert conn.execute("SELECT count(*) FROM recordings").fetchone()[0] == count
    return encoded


def _peak_mib(who: int) -> float:
    units = 1024 ** 2 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(who).ru_maxrss / units, 2)


def _worker(stage: str, periods: int, attempt: int) -> None:
    """Child only. Instrument the real streaming paths at the three failure boundaries."""
    settings = Settings.from_env()
    if (settings.transcription_provider != "fake" or stage not in {s for steps in _STAGES.values() for s in steps}
            or not settings.data_dir.parent.name.startswith("agentch-resume-")):
        raise RuntimeError("benchmark requires an isolated fake worker")
    worker = build_worker(settings, {})
    now = utc_now() + timedelta(seconds=1 + attempt * (settings.job_lease_seconds + 1))
    worker._clock = lambda: now
    source = worker._block_source
    provider = worker._provider
    if source is None or not isinstance(provider, FakeTranscriptionProvider):
        raise RuntimeError("unexpected benchmark wiring")
    decoded: list[int] = []

    def report() -> None:
        print(json.dumps({
            "stage": stage,
            "decoded_ms": decoded,
            "worker_peak_mib": _peak_mib(resource.RUSAGE_SELF),
            "decoder_peak_mib": _peak_mib(resource.RUSAGE_CHILDREN),
            "requests": [(c.recording_id, c.chunk_index) for c in provider.calls],
        }), flush=True)

    # Only the benchmark child is terminated. Skip all worker finally blocks so partial
    # WAVs, a committed checkpoint or the in-flight request marker survive a real restart.
    def stop() -> None:
        report()
        os._exit(_STOP)

    original_open = source.open

    def observed_open(path: Path):
        stream = original_open(path)
        blocks = stream.blocks
        decoded.append(0)

        def observed_blocks() -> Iterator[PcmBlock]:
            for block in blocks():
                decoded[-1] = block.end_sample * 1000 // block.sample_rate
                yield block
                if stage == "mid_write" and len(decoded) == 2 and decoded[-1] >= periods * _PERIOD_MS // 2:
                    stream.close()  # reap ffmpeg before abandoning the Python writer
                    stop()

        stream.blocks = observed_blocks
        return stream

    source.open = observed_open
    original_transcribe = worker._transcribe_chunk

    def after_commit(job, chunk) -> None:
        original_transcribe(job, chunk)
        if stage == "after_commit" and len(provider.calls) == periods:
            stop()

    worker._transcribe_chunk = after_commit
    if stage == "after_response":
        transcribe = provider.transcribe

        def before_commit(path: Path, context: ChunkContext, language: str | None):
            transcribe(path, context, language)
            stop()

        provider.transcribe = before_commit
    try:
        while worker.run_once():
            pass
    finally:
        worker.close()
    if stage != "finish":
        raise RuntimeError("worker failed to reach the intended stop")
    report()


def _stage(stage: str, attempt: int, periods: int, env: dict[str, str]) -> dict[str, Any]:
    start = time.monotonic()
    child = subprocess.run(
        [sys.executable, "-c", "from scripts.benchmark_worker_restart import _worker;"
         f"_worker({stage!r},{periods},{attempt})"], env=env, text=True, stdout=subprocess.PIPE, timeout=3600,
    )
    elapsed = time.monotonic() - start
    if child.returncode != (0 if stage == "finish" else _STOP):
        raise RuntimeError(f"unexpected worker exit during {stage}: {child.returncode}")
    metrics = json.loads(child.stdout)
    metrics["seconds"] = round(elapsed, 3)
    settings = Settings.from_env(env)
    with closing(connect(settings.db_path)) as db:
        checkpoints = db.execute("SELECT COUNT(*) FROM streaming_analysis_checkpoints").fetchone()[0]
        saved = db.execute("SELECT count(*) FROM usage_events").fetchone()[0]
        inflight = db.execute("SELECT count(*) FROM jobs WHERE inflight_chunk_id IS NOT NULL").fetchone()[0]
    assert checkpoints == int(stage == "mid_write")
    if stage == "after_commit":
        assert saved == periods and not inflight
    if stage == "after_response":
        assert saved == 0 and inflight == 1
    metrics["saved_calls"] = saved
    metrics["checkpoints"] = checkpoints
    return metrics


def _quiet_tone(store: AudioStore, relative_path: str, offset_ms: int) -> bool:
    """Look inside each emitted WAV: matching timestamps around a silent replacement do not count."""
    with wave.open(str(store.resolve(relative_path)), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
        audio.setpos(offset_ms * 16)
        samples = np.frombuffer(audio.readframes(32000), dtype="<i2")
    # 0.001 peak as int16 is about 33. Each half-second must contain the expected quiet signal.
    if samples.size != 32000:
        return False
    rms = np.sqrt(np.mean(samples.astype(np.float64).reshape(4, -1) ** 2, axis=1))
    return bool(np.all((rms >= 20) & (rms <= 26)))


def _verify(settings: Settings, parts: int, periods: int, scenario: str) -> dict[str, Any]:
    """Validate every saved request and source interval, including both ends of quiet speech."""
    with closing(connect(settings.db_path)) as db:
        states = db.execute("SELECT status, last_error FROM jobs").fetchall()
        if scenario == "uncertain":
            assert len(states) == 1 and tuple(states[0]) == ("failed", INFLIGHT_UNCERTAIN_REASON)
            assert not db.execute("SELECT 1 FROM usage_events").fetchone()
            return {"state": "held_for_review", "saved_calls": 0}
        assert len(states) == parts and all(row["status"] == "succeeded" for row in states)
        recordings = db.execute("SELECT id, duration_ms, speech_ms, occurred_at_ms, recorded_at_trusted "
                                "FROM recordings ORDER BY occurred_at_ms").fetchall()
        saved, sent, unique = db.execute("SELECT COUNT(*), SUM(audio_ms), COUNT(DISTINCT chunk_id) FROM usage_events "
                                         "WHERE provider='fake' AND outcome='success'").fetchone()
        assert saved == unique
        store = AudioStore(settings.audio_dir)
        hits = 0
        offset = 0
        for index, row in enumerate(recordings):
            assert row["recorded_at_trusted"] and row["duration_ms"] == periods * _PERIOD_MS
            offset = row["occurred_at_ms"] - recordings[0]["occurred_at_ms"]
            assert offset == index * periods * _PERIOD_MS
            spans = db.execute(
                """SELECT s.start_ms, s.end_ms, c.start_ms, c.end_ms, f.relative_path FROM segments s
                   JOIN chunks c ON c.id = s.chunk_id JOIN audio_files f ON f.id = c.audio_file_id
                   WHERE s.recording_id = ? ORDER BY s.start_ms""", (row["id"],),
            ).fetchall()
            for start, end, chunk_start, chunk_end, _ in spans:
                assert (start, end) == (chunk_start, chunk_end)
            for period in range(periods):
                base = period * _PERIOD_MS
                assert any(s[0] <= base and s[1] >= base + 88_000 for s in spans)
                hits += int(any(
                    s[0] <= base + _QUIET_START_MS and s[1] >= base + _QUIET_END_MS
                    and _quiet_tone(store, s[4], base + _QUIET_START_MS - s[0]) for s in spans
                ))
        if settings.vad.mode == "preserve":
            assert hits == periods * parts
        assert sent == sum(row["speech_ms"] for row in recordings)
        last = offset + spans[-1][1]
    files = list((settings.audio_dir / "chunks").rglob("*.wav"))
    derived = sum(path.stat().st_size for path in files)
    assert len(files) == saved and derived == sent * 32 + 44 * saved
    return {
        "state": "completed", "saved_calls": saved, "kept_ms": sent,
        "quiet_hits": hits, "quiet_total": periods * parts, "derived_wav_bytes": derived,
        "last_original_offset_ms": last,
    }


def run(*, hours: int, split: bool, scenario: str, vad_mode: str = "preserve") -> dict[str, Any]:
    if not __debug__:
        raise RuntimeError("run with assertions enabled to verify the benchmark")
    if (type(hours) is not int or hours not in (1, 12, 18) or scenario not in _STAGES
            or (split and scenario == "uncertain") or vad_mode not in {"energy", "preserve"}
            or (vad_mode == "energy" and scenario != "steady")):
        raise ValueError("invalid benchmark combination")
    parts = hours if split else 1
    periods = 6 * hours // parts
    with TemporaryDirectory(prefix="agentch-resume-") as directory:
        root = Path(directory)
        env = _environment(root)
        env["AGENTCH_VAD_MODE"] = vad_mode
        encoded = _stage_inputs(root, env, count=parts, periods=periods)
        stages = [_stage(stage, attempt, periods, env) for attempt, stage in enumerate(_STAGES[scenario])]
        calls = []
        for item in stages:
            requests = item.pop("requests")
            calls.extend(tuple(request) for request in requests)
            item.update(calls=len(requests), first_chunk_index=requests[0][1] if requests else None)
        verified = _verify(Settings.from_env(env), parts, periods, scenario)
        duplicates = len(calls) - len(set(calls))
        assert duplicates == 0
        assert len(calls) == (1 if scenario == "uncertain" else verified["saved_calls"])
        if vad_mode == "preserve" and scenario != "uncertain":
            assert len(calls) == hours * 12
        if scenario == "resume":
            length = periods * _PERIOD_MS
            assert stages[0]["decoded_ms"] == [length, length // 2]
            assert stages[1]["decoded_ms"] == [length]
            assert stages[2]["decoded_ms"] == [length] * (2 * (parts - 1))
            assert stages[2]["first_chunk_index"] == periods
        return {
            "scenario": scenario, "vad_mode": vad_mode, "source_ms": hours * 3_600_000, "parts": parts,
            "encoded_input_bytes": encoded, "fake_calls": len(calls), "duplicate_calls": duplicates,
            "worker_peak_mib": max(s["worker_peak_mib"] for s in stages),
            "decoder_peak_mib": max(s["decoder_peak_mib"] for s in stages),
            "worker_seconds": round(sum(s["seconds"] for s in stages), 3),
            **verified, "stages": stages,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, choices=(1, 12, 18), default=1)
    parser.add_argument("--split", action="store_true", help="upload independent one-hour parts")
    parser.add_argument("--scenario", choices=tuple(_STAGES), default="resume")
    parser.add_argument("--vad-mode", choices=("preserve", "energy"), default="preserve",
                        help="energy is available for the uninterrupted control only")
    args = parser.parse_args()
    print(json.dumps(run(hours=args.hours, split=args.split, scenario=args.scenario, vad_mode=args.vad_mode), indent=2))
