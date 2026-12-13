"""Shared fixtures. All audio is synthetic; no test touches the network or real credentials."""

from __future__ import annotations

import io
import sqlite3
import wave
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agentch.api import create_app
from agentch.audio import PcmAudio
from agentch.auth import SCOPES, create_token
from agentch.config import Settings
from agentch.db import connect
from agentch.diarization import Diarizer
from agentch.providers import ChunkContext, FakeTranscriptionProvider, TranscriptionResult, TranscriptSegment
from agentch.storage import AudioStore
from agentch.timeutil import to_ms
from agentch.worker import Worker

SAMPLE_RATE = 16_000
LOUD = 0.3  # sine amplitude, about -13 dBFS RMS
SOFT = 0.01  # about -43 dBFS RMS: quiet speech that must not be clipped
SILENCE = 0.0  # background noise only, about -70 dBFS
# 9 s: silence, loud speech, long silence, soft speech, silence.
STANDARD_PARTS: list[tuple[int, float]] = [(2000, SILENCE), (1000, LOUD), (3000, SILENCE), (1000, SOFT), (2000, SILENCE)]


def synth_samples(parts: Sequence[tuple[int, float]], seed: int = 0) -> np.ndarray:
    """Concatenates (duration_ms, amplitude) parts of a 220 Hz tone over faint Gaussian noise."""
    rng = np.random.default_rng(seed)
    pieces = []
    for duration_ms, amplitude in parts:
        count = SAMPLE_RATE * duration_ms // 1000
        t = np.arange(count) / SAMPLE_RATE
        pieces.append(amplitude * np.sin(2 * np.pi * 220 * t) + rng.normal(0.0, 0.0003, count))
    signal = np.concatenate(pieces)
    return np.clip(np.round(signal * 32767), -32768, 32767).astype(np.int16)


def wav_bytes(samples: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(samples.astype("<i2").tobytes())
    return buffer.getvalue()


def standard_wav(seed: int = 0) -> bytes:
    """Different seeds give different bytes (distinct recordings) with identical speech timing."""
    return wav_bytes(synth_samples(STANDARD_PARTS, seed))


class WaveDecoder:
    """Test decoder for 16-bit mono WAV so most tests do not need ffmpeg installed."""

    def decode(self, path: Path) -> PcmAudio:
        with wave.open(str(path), "rb") as wav_file:
            assert wav_file.getnchannels() == 1 and wav_file.getsampwidth() == 2
            frames = wav_file.readframes(wav_file.getnframes())
            return PcmAudio(np.frombuffer(frames, dtype="<i2").astype(np.int16), wav_file.getframerate())


class FrozenClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


def texts_script(texts_by_recording: dict[str, list[str]]) -> Callable[[ChunkContext], TranscriptionResult]:
    """Fake provider script: chunk N of a recording returns texts_by_recording[recording_id][N]."""

    def script(context: ChunkContext) -> TranscriptionResult:
        texts = texts_by_recording.get(context.recording_id, [])
        text = texts[context.chunk_index] if context.chunk_index < len(texts) else ""
        return TranscriptionResult(segments=(TranscriptSegment(0, context.duration_ms, text),))

    return script


@dataclass
class Harness:
    settings: Settings
    clock: FrozenClock
    client: TestClient
    # repr=False keeps bearer tokens out of pytest failure output.
    tokens: dict[str, str] = field(repr=False)
    workers: list[Worker] = field(default_factory=list)

    def auth(self, scope: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.tokens[scope]}"}

    def upload(
        self,
        audio: bytes,
        *,
        idempotency_key: str | None = None,
        recorded_at: str | None = None,
        source: str | None = None,
        scope: str = "ingest",
        filename: str = "conversation.wav",
    ) -> Any:
        headers = self.auth(scope)
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key
        form = {"model": "whisper-1"}
        if recorded_at is not None:
            form["recorded_at"] = recorded_at
        if source is not None:
            form["source"] = source
        return self.client.post(
            "/v1/audio/transcriptions", headers=headers, data=form, files={"file": (filename, audio, "audio/wav")}
        )

    def upload_ok(self, audio: bytes, **kwargs: Any) -> str:
        response = self.upload(audio, **kwargs)
        assert response.status_code == 202, response.text
        return response.json()["agentch"]["recording_id"]

    def make_worker(self, provider: Any = None, diarizer: Diarizer | None = None, decoder: Any = None) -> Worker:
        worker = Worker(
            settings=self.settings,
            store=AudioStore(self.settings.audio_dir),
            decoder=decoder if decoder is not None else WaveDecoder(),
            provider=provider if provider is not None else FakeTranscriptionProvider(),
            diarizer=diarizer,
            clock=self.clock,
            random_fraction=lambda: 1.0,  # no jitter: delay = base * 2**(attempt-1)
        )
        self.workers.append(worker)
        return worker

    @staticmethod
    def drain(worker: Worker) -> int:
        processed = 0
        while worker.run_once():
            processed += 1
            assert processed < 100, "worker did not settle"
        return processed

    def get(self, path: str, scope: str = "read", **params: Any) -> Any:
        return self.client.get(path, headers=self.auth(scope), params=params)

    def search(self, q: str, **params: Any) -> dict[str, Any]:
        response = self.get("/v1/search", q=q, **params)
        assert response.status_code == 200, response.text
        return response.json()

    def job_for(self, recording_id: str) -> dict[str, Any]:
        jobs = self.get("/v1/admin/jobs", scope="admin").json()["jobs"]
        return next(job for job in jobs if job["recording_id"] == recording_id)


SCHEMA_12_TRIGGERS = (
    "task_cancellation_events_guard", "task_cancellation_events_mutation_delete",
    "task_cancellation_events_mutation_insert", "task_cancellation_events_no_update",
    "task_cancellation_freezes_task",
)


SCHEMA_13_TRIGGERS = (
    "follow_up_ledger_generation", "follow_up_ledger_guard", "follow_up_ledger_mutation_delete", "follow_up_ledger_mutation_insert",
    "follow_up_ledger_mutation_update", "follow_up_ledger_on_cancellation", "follow_up_ledger_on_clock",
    "follow_up_ledger_on_revision", "follow_up_ledger_on_task_change", "follow_up_ledger_suppress_only",
)


SCHEMA_14_TRIGGERS = (
    "transcript_comparisons_guard", "transcript_comparisons_mutation_delete", "transcript_comparisons_mutation_insert",
    "transcript_comparisons_no_update",
)


SCHEMA_15_TRIGGERS = ("auday_async_tasks_no_update",)


SCHEMA_16_TRIGGERS = (
    "segment_chunk_speakers_guard", "segment_chunk_speakers_mutation_delete",
    "segment_chunk_speakers_mutation_insert", "segment_chunk_speakers_no_update",
)


SCHEMA_17_TRIGGERS = (
    "people_update_guard", "recording_speaker_people_guard", "recording_speaker_people_mutation_delete",
    "recording_speaker_people_mutation_insert", "recording_speaker_people_no_update",
)


SCHEMA_18_TRIGGERS = (
    "voice_reference_intents_end_only", "voice_reference_intents_guard", "voice_reference_intents_mutation_delete",
    "voice_reference_intents_mutation_insert", "voice_reference_intents_mutation_update",
    "voice_reference_intents_on_audio_delete", "voice_reference_intents_on_expiry_change",
    "voice_reference_intents_on_person_update", "voice_reference_intents_on_purge", "voice_reference_intents_on_revision",
    "voice_reference_intents_on_segment_insert", "voice_reference_intents_on_segment_speaker",
    "voice_reference_intents_on_unlink",
)


SCHEMA_19_TRIGGERS = (
    "chunk_block_commitments_guard", "chunk_block_commitments_no_update", "chunk_block_commitments_on_audio_delete",
    "chunk_block_commitments_on_purge", "chunk_block_commitments_on_segment_erasure",
    "chunk_block_commitments_on_transcript_erasure",
)


SCHEMA_20_TRIGGERS = (
    "transcript_feed_credentials_baseline", "transcript_feed_credentials_no_delete",
    "transcript_feed_credentials_revoke_only", "transcript_feed_events_no_delete", "transcript_feed_events_no_update",
    "transcript_feed_events_on_transcribed", "transcript_feed_meta_no_delete", "transcript_feed_meta_no_update",
    "transcript_feed_source_versions_needs_event", "transcript_feed_source_versions_no_delete",
    "transcript_feed_source_versions_replace_only", "transcript_feed_version_chunk_speaker_delete",
    "transcript_feed_version_chunk_speaker_insert", "transcript_feed_version_person_link_delete",
    "transcript_feed_version_person_link_insert", "transcript_feed_version_person_name",
    "transcript_feed_version_recording", "transcript_feed_version_revision_delete",
    "transcript_feed_version_revision_insert", "transcript_feed_version_segment_delete",
    "transcript_feed_version_segment_erasure", "transcript_feed_version_segment_insert",
    "transcript_feed_version_segment_speaker", "transcript_feed_version_speaker_delete",
    "transcript_feed_version_speaker_insert", "transcript_feed_version_speaker_update",
    "transcript_feed_version_transcript_erasure",
)


def drop_schema_20_objects(conn: sqlite3.Connection) -> None:
    """Rewinds a current archive to before schema 20: no transcript feed tables or triggers (the completion and
    source-version triggers sit on recordings, segments, revisions, erasures, speakers, people and person links).
    Feed events and source versions hold ids, random values and times only and exist for every transcribed fixture
    recording, so they are dropped with their tables; fails loudly if schema 20 changes or the fixture created a
    feed credential."""
    names = sorted(r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'transcript\\_feed\\_%' ESCAPE '\\'"
    ))
    assert tuple(names) == SCHEMA_20_TRIGGERS
    for name in names:
        conn.execute(f"DROP TRIGGER {name}")
    assert conn.execute("SELECT COUNT(*) FROM transcript_feed_credentials").fetchone()[0] == 0
    for table in ("transcript_feed_credentials", "transcript_feed_source_versions", "transcript_feed_events",
                  "transcript_feed_meta"):
        conn.execute(f"DROP TABLE {table}")  # drops their indexes too


def drop_schema_19_objects(conn: sqlite3.Connection) -> None:
    """Rewinds a current archive to before schema 19 (and therefore 20): no chunk block commitments or their triggers
    (several sit on audio_files, recordings, transcript_erasures and segment_erasures). Fails loudly if schema 19
    changes or the fixture stored commitments (the capture is off by default)."""
    drop_schema_20_objects(conn)
    names = sorted(r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'chunk\\_block\\_commitments\\_%' ESCAPE '\\'"
    ))
    assert tuple(names) == SCHEMA_19_TRIGGERS
    for name in names:
        conn.execute(f"DROP TRIGGER {name}")
    assert conn.execute("SELECT COUNT(*) FROM chunk_block_commitments").fetchone()[0] == 0
    conn.execute("DROP TABLE chunk_block_commitments")  # drops its index too


def drop_schema_18_objects(conn: sqlite3.Connection) -> None:
    """Rewinds a current archive to before schema 18 (and therefore 19): no voice reference intents or their
    triggers (several sit on people, recording_speaker_people, segments, segment_revisions, recordings and
    audio_files). Fails loudly if schema 18 changes or the fixture granted an intent."""
    drop_schema_19_objects(conn)
    names = sorted(r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'voice\\_reference\\_intents\\_%' ESCAPE '\\'"
    ))
    assert tuple(names) == SCHEMA_18_TRIGGERS
    for name in names:
        conn.execute(f"DROP TRIGGER {name}")
    assert conn.execute("SELECT COUNT(*) FROM voice_reference_intents").fetchone()[0] == 0
    conn.execute("DROP TABLE voice_reference_intents")  # drops its indexes too


def drop_schema_17_objects(conn: sqlite3.Connection) -> None:
    """Rewinds a current archive to before schema 17 (and therefore 18): no people registry, person links or their
    triggers. Fails loudly if schema 17 changes or the fixture registered or linked a person."""
    drop_schema_18_objects(conn)
    names = sorted(r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND (name LIKE 'people\\_%' ESCAPE '\\' "
        "OR name LIKE 'recording\\_speaker\\_people\\_%' ESCAPE '\\')"
    ))
    assert tuple(names) == SCHEMA_17_TRIGGERS
    for name in names:
        conn.execute(f"DROP TRIGGER {name}")
    for table in ("recording_speaker_people", "people"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        conn.execute(f"DROP TABLE {table}")  # drops its indexes too


def drop_schema_16_objects(conn: sqlite3.Connection) -> None:
    """Rewinds a current archive to before schema 16 (and therefore 17): no chunk-local speaker table or
    triggers. Fails loudly if schema 16 changes or the fixture stored a chunk speaker (the default fake
    provider never does)."""
    drop_schema_17_objects(conn)
    names = sorted(r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'segment\\_chunk\\_speakers\\_%' ESCAPE '\\'"
    ))
    assert tuple(names) == SCHEMA_16_TRIGGERS
    for name in names:
        conn.execute(f"DROP TRIGGER {name}")
    assert conn.execute("SELECT COUNT(*) FROM segment_chunk_speakers").fetchone()[0] == 0
    conn.execute("DROP TABLE segment_chunk_speakers")  # drops its index too


def drop_schema_15_objects(conn: sqlite3.Connection) -> None:
    """Rewinds a current archive to before schema 15 (and therefore 16): no native Auday async task table or
    trigger. Fails loudly if schema 15 changes or the fixture created a task."""
    drop_schema_16_objects(conn)
    names = sorted(r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'auday\\_async\\_%' ESCAPE '\\'"
    ))
    assert tuple(names) == SCHEMA_15_TRIGGERS
    for name in names:
        conn.execute(f"DROP TRIGGER {name}")
    assert conn.execute("SELECT COUNT(*) FROM auday_async_tasks").fetchone()[0] == 0
    conn.execute("DROP TABLE auday_async_tasks")


def drop_schema_14_objects(conn: sqlite3.Connection) -> None:
    """Rewinds a current archive to before schema 14 (and therefore 15): no transcript comparison table or
    triggers. Fails loudly if schema 14 changes or the fixture registered a comparison."""
    drop_schema_15_objects(conn)
    names = sorted(r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'transcript\\_comparisons\\_%' ESCAPE '\\'"
    ))
    assert tuple(names) == SCHEMA_14_TRIGGERS
    for name in names:
        conn.execute(f"DROP TRIGGER {name}")
    assert conn.execute("SELECT COUNT(*) FROM transcript_comparisons").fetchone()[0] == 0
    conn.execute("DROP TABLE transcript_comparisons")


def drop_schema_13_objects(conn: sqlite3.Connection) -> None:
    """Rewinds a current archive to before schema 13 (and therefore 14): no follow-up ledger, none of its
    triggers (several sit on task_candidates, segment_revisions, recordings and task_cancellation_events,
    which some fixtures rebuild). Fails loudly if schema 13 changes or the fixture staged anything."""
    drop_schema_14_objects(conn)
    names = sorted(r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'follow\\_up\\_ledger\\_%' ESCAPE '\\'"
    ))
    assert tuple(names) == SCHEMA_13_TRIGGERS
    for name in names:
        conn.execute(f"DROP TRIGGER {name}")
    assert conn.execute("SELECT COUNT(*) FROM follow_up_ledger").fetchone()[0] == 0
    conn.execute("DROP TABLE follow_up_ledger")  # drops its indexes too
    conn.execute("DROP TABLE follow_up_task_generations")  # counters only; recreated empty by the upgrade


def drop_schema_12_objects(conn: sqlite3.Connection) -> None:
    """Rewinds a current archive to before schema 12 (and therefore 13): archives older than 12 have no
    task cancellation log and none of its triggers (two of which reference task_candidates, which some
    fixtures rebuild). Fails loudly if schema 12 changes or the fixture canceled anything."""
    drop_schema_13_objects(conn)
    names = sorted(r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'task\\_cancellation\\_%' ESCAPE '\\'"
    ))
    assert tuple(names) == SCHEMA_12_TRIGGERS
    for name in names:
        conn.execute(f"DROP TRIGGER {name}")
    assert conn.execute("SELECT COUNT(*) FROM task_cancellation_events").fetchone()[0] == 0
    conn.execute("DROP TABLE task_cancellation_events")


@pytest.fixture
def clock() -> FrozenClock:
    return FrozenClock(datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc))  # 12:00 in Asia/Tokyo


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        transcription_provider="fake",
        timezone="Asia/Tokyo",
        retry_base_seconds=10,
        retry_max_seconds=60,
        max_job_attempts=3,
    )


@pytest.fixture
def harness(settings: Settings, clock: FrozenClock) -> Iterator[Harness]:
    app = create_app(settings, clock=clock)
    conn = connect(settings.db_path)
    try:
        tokens = {
            scope: create_token(conn, name=f"test-{scope}", scope=scope, now_ms=to_ms(clock()))[1] for scope in SCOPES
        }
    finally:
        conn.close()
    with TestClient(app) as client:
        test_harness = Harness(settings=settings, clock=clock, client=client, tokens=tokens)
        yield test_harness
        for worker in test_harness.workers:
            worker.close()
