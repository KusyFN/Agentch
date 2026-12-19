"""Offline 1, 12 or 18 h production-worker benchmark with generated tones only.

Run from the repository root: python -m scripts.benchmark_all_day --hours 18.
Requires ffmpeg and the installed Agentch dependencies. Temporary data are
automatically deleted. No real provider or conversation data are used.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from agentch.auth import create_token
from agentch.config import Settings
from agentch.db import connect, init_db
from agentch.intake import IntakeRequest, register_upload, stage_upload
from agentch.storage import AudioStore
from agentch.timeutil import to_ms, utc_now

_WORKER_MEASURE_CODE = """
import json, resource, subprocess, sys, time
start = time.monotonic()
subprocess.run([sys.executable, "-m", "agentch", "worker", "--once"], check=True)
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
print(json.dumps({"worker_seconds": round(time.monotonic() - start, 3),
    "child_peak_rss_mib": round(rss / (1024 ** 2 if sys.platform == "darwin" else 1024), 2)}))
"""


def run(hours: int, active_seconds: int) -> dict:
    with TemporaryDirectory(prefix="agentch-benchmark-") as temp:
        directory = Path(temp)
        pulse = directory / "pattern.flac"
        audio = directory / "recording.mka"
        base = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
        # Repeat an independently compressed ten-minute block. No full PCM file.
        formula = f"aevalsrc=if(lt(t\\,{active_seconds})\\,0.15*sin(2*PI*440*t)\\,0):s=16000:d=600"
        subprocess.run([*base, "-f", "lavfi", "-i", formula, "-threads", "1", "-c:a", "flac", str(pulse)], check=True)
        subprocess.run(
            [*base, "-stream_loop", str(hours * 6 - 1), "-i", str(pulse), "-c:a", "copy", str(audio)], check=True
        )
        # Accept explicitly controlled locale/search paths, never forward external credentials.
        env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL") if k in os.environ}
        env.update(
            AGENTCH_DATA_DIR=str(directory / "data"),
            AGENTCH_TRANSCRIPTION_PROVIDER="fake",
            PYTHONPATH=str(Path(__file__).resolve().parents[1]),
            AGENTCH_MAX_AUDIO_DURATION_SECONDS=str(hours * 3600),
            AGENTCH_TIMEZONE="Asia/Tokyo",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
        settings = Settings.from_env(env)
        init_db(settings.db_path)
        store = AudioStore(settings.audio_dir)
        store.ensure_layout()
        now_ms = to_ms(utc_now())
        conn = connect(settings.db_path)
        try:
            token_id, _ = create_token(conn, name="synthetic benchmark", scope="ingest", now_ms=now_ms)
            with audio.open("rb") as source:
                staged = stage_upload(source, store, settings.max_upload_bytes)
            result = register_upload(
                conn, store, settings, staged,
                IntakeRequest("manual", token_id, None, None, audio.name, None), now_ms,
            )
        finally:
            conn.close()

        measured = subprocess.run(
            [sys.executable, "-c", _WORKER_MEASURE_CODE], env=env, check=True, text=True, stdout=subprocess.PIPE
        )
        metrics = json.loads(measured.stdout)
        conn = sqlite3.connect(settings.db_path)
        try:
            status, duration, kept = conn.execute(
                "SELECT status, duration_ms, speech_ms FROM recordings WHERE id = ?", (result.recording_id,)
            ).fetchone()
            calls, sent_ms = conn.execute("SELECT COUNT(*), SUM(audio_ms) FROM usage_events").fetchone()
            first, last = conn.execute("SELECT MIN(start_ms), MAX(end_ms) FROM chunks").fetchone()
            derived = sum(p.stat().st_size for p in (settings.audio_dir / "chunks").rglob("*.wav"))
        finally:
            conn.close()
        assert status == "transcribed" and duration == hours * 3_600_000
        assert calls == hours * 6 and sent_ms == kept
        assert first == 0 and (hours * 3600 - 600) * 1000 < last <= duration
        return {
            **metrics, "source_hours": hours, "tone_seconds_per_600": active_seconds,
            "encoded_input_bytes": audio.stat().st_size, "derived_wav_bytes": derived,
            "fake_provider_calls": calls, "kept_ms": kept, "last_original_offset_ms": last,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", choices=(1, 12, 18), type=int, default=18)
    parser.add_argument("--active-seconds", choices=(3, 90), type=int, default=90)
    args = parser.parse_args()
    print(json.dumps(run(args.hours, args.active_seconds), indent=2))
