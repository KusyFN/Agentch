"""Chunk-local provider speakers through the worker, DB, read views, search, admin correction and erasure.

The real OpenAI adapter runs against httpx.MockTransport with scripted diarized_json bodies; the synthetic
standard WAV yields two 1.8 s chunks. No network, no real key.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import Harness, drop_schema_16_objects, standard_wav

from agentch.config import OPENAI_DIARIZE_MODEL, Settings
from agentch.db import SCHEMA_VERSION, init_db
from agentch.providers import OpenAITranscriptionProvider

FAKE_KEY = "sk-test-not-a-real-key"
# Both chunks use provider label "A"; they must never be presented as the same speaker.
CHUNK_0 = {"text": "今日は 了解", "segments": [
    {"start": 0.0, "end": 0.8, "text": "今日は", "speaker": "A"},
    {"start": 0.9, "end": 1.7, "text": "了解", "speaker": "B"},
]}
CHUNK_1 = {"text": "資料を送ります", "segments": [{"start": 0.1, "end": 1.5, "text": "資料を送ります", "speaker": "A"}]}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data", transcription_provider="openai", openai_model=OPENAI_DIARIZE_MODEL,
        timezone="Asia/Tokyo", retry_base_seconds=10, retry_max_seconds=60, max_job_attempts=3,
    )


class ScriptedTransport:
    """Returns the next scripted (status, body) per request and counts requests (billable calls)."""

    def __init__(self, *responses: tuple[int, dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.calls += 1
        status, body = self.responses.pop(0)
        return httpx.Response(status, json=body)


def _provider(transport: ScriptedTransport, model: str = OPENAI_DIARIZE_MODEL) -> OpenAITranscriptionProvider:
    return OpenAITranscriptionProvider(
        api_key=FAKE_KEY, model=model, base_url="https://transcription.invalid/v1", timeout_seconds=5,
        http_client=httpx.Client(transport=httpx.MockTransport(transport)),
    )


def _segments(harness: Harness, rid: str) -> list[dict[str, Any]]:
    response = harness.get(f"/v1/recordings/{rid}/segments")
    assert response.status_code == 200, response.text
    return response.json()["segments"]


def _keys(segments: list[dict[str, Any]]) -> list[str | None]:
    return [s["chunk_speaker"]["key"] if s["chunk_speaker"] else None for s in segments]


def _db_rows(harness: Harness, sql: str, *params: object) -> list[tuple]:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        return [tuple(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()


def _transcribe(harness: Harness, seed: int = 0) -> tuple[str, ScriptedTransport]:
    transport = ScriptedTransport((200, CHUNK_0), (200, CHUNK_1))
    rid = harness.upload_ok(standard_wav(seed=seed), recorded_at="2026-11-30T10:00:00+09:00")
    harness.drain(harness.make_worker(_provider(transport)))
    return rid, transport


def test_repeated_label_a_in_two_chunks_stays_two_chunk_local_speakers(harness: Harness) -> None:
    rid, transport = _transcribe(harness, seed=1)
    assert transport.calls == 2  # one request per chunk, no second pass

    segments = _segments(harness, rid)
    assert [s["text"] for s in segments] == ["今日は", "了解", "資料を送ります"]
    assert _keys(segments) == ["c0-s1", "c0-s2", "c1-s1"]
    assert all(s["chunk_speaker"]["identity"] is False and s["chunk_speaker"]["scope"] == "chunk" for s in segments)
    # Times are mapped from the chunk to the original timeline (chunk 1 starts later than chunk 0 ends).
    starts = [s["citation"]["start_ms"] for s in segments]
    assert starts == sorted(starts) and starts[2] > segments[1]["citation"]["end_ms"]
    # Nothing became a recording-level speaker, name, owner or diarization result.
    assert all(s["speaker"]["status"] == "unknown" and s["speaker"]["label"] is None for s in segments)
    recording = harness.get(f"/v1/recordings/{rid}").json()
    assert recording["speakers"] == [] and recording["diarization_status"] == "not_attempted"
    tasks = harness.get("/v1/tasks").json()["tasks"]
    assert tasks and all(task["owner"] is None for task in tasks)

    (hit,) = harness.search("資料")["results"]
    assert hit["chunk_speaker"]["key"] == "c1-s1" and hit["speaker"]["status"] == "unknown"
    # Recording-level speaker filters are unaffected by chunk-local hints.
    assert harness.search("資料", speaker_label="A")["results"] == []
    assert len(harness.search("資料", speaker_label="unknown")["results"]) == 1


def test_chunk_speakers_survive_worker_restart_without_rebilling(harness: Harness) -> None:
    transport = ScriptedTransport((200, CHUNK_0), (503, {"error": {"type": "server_error"}}))
    rid = harness.upload_ok(standard_wav(seed=2), recorded_at="2026-11-30T10:00:00+09:00")
    first = harness.make_worker(_provider(transport))
    assert first.run_once()
    assert harness.job_for(rid)["status"] == "queued"  # 503 = retryable, chunk 0 already stored
    stored = _db_rows(harness, "SELECT segment_id, chunk_id, ordinal FROM segment_chunk_speakers ORDER BY segment_id")
    assert [row[2] for row in stored] == [1, 2]
    first.close()

    harness.clock.advance(seconds=120)
    resumed = ScriptedTransport((200, CHUNK_1))
    harness.drain(harness.make_worker(_provider(resumed)))

    assert transport.calls == 2 and resumed.calls == 1  # chunk 0 was not sent again
    assert _db_rows(harness, "SELECT segment_id, chunk_id, ordinal FROM segment_chunk_speakers "
                             "ORDER BY segment_id")[:2] == stored
    assert _keys(_segments(harness, rid)) == ["c0-s1", "c0-s2", "c1-s1"]


def test_malformed_response_fails_without_partial_rows(harness: Harness) -> None:
    overlapping_order = {"text": "x y", "segments": [
        {"start": 1.0, "end": 1.5, "text": "x", "speaker": "A"},
        {"start": 0.2, "end": 0.4, "text": "y", "speaker": "B"},  # backwards in time
    ]}
    transport = ScriptedTransport((200, CHUNK_0), (200, overlapping_order))
    rid = harness.upload_ok(standard_wav(seed=3))
    harness.drain(harness.make_worker(_provider(transport)))

    job = harness.job_for(rid)
    assert job["status"] == "failed" and "malformed" in job["last_error"] and transport.calls == 2
    # Chunk 0 (valid) is kept with its speakers; chunk 1 wrote nothing.
    assert _db_rows(harness, "SELECT COUNT(*) FROM segments WHERE recording_id = ?", rid) == [(2,)]
    assert _db_rows(harness, "SELECT COUNT(*) FROM segment_chunk_speakers WHERE recording_id = ?", rid) == [(2,)]


def test_admin_assignment_is_the_only_way_to_a_recording_speaker(harness: Harness) -> None:
    rid, _ = _transcribe(harness, seed=4)
    segments = _segments(harness, rid)
    target = segments[2]["citation"]["segment_id"]
    response = harness.client.put(
        f"/v1/admin/recordings/{rid}/segments/{target}/speaker", headers=harness.auth("admin"), json={"label": "A"}
    )
    assert response.status_code == 200, response.text

    after = _segments(harness, rid)
    assert [s["speaker"]["label"] for s in after] == [None, None, "A"]  # no propagation to "c0-s1"
    assert _keys(after) == ["c0-s1", "c0-s2", "c1-s1"]  # the provider hint stays as evidence


def test_segment_and_recording_erasure_delete_chunk_speakers(harness: Harness) -> None:
    rid, _ = _transcribe(harness, seed=5)
    other, _ = _transcribe(harness, seed=6)
    sid = _segments(harness, rid)[0]["citation"]["segment_id"]
    admin = harness.auth("admin")

    base = f"/v1/admin/recordings/{rid}/segments/{sid}/erasure"
    token = harness.client.post(base + "/preview", headers=admin,
                                json={"recording_id": rid, "segment_id": sid}).json()["preview_token"]
    response = harness.client.post(base, headers=admin, json={
        "recording_id": rid, "segment_id": sid, "preview_token": token, "confirm": True})
    assert response.status_code == 200, response.text
    assert _db_rows(harness, "SELECT COUNT(*) FROM segment_chunk_speakers WHERE segment_id = ?", sid) == [(0,)]
    assert _keys(_segments(harness, rid)) == ["c0-s2", "c1-s1"]

    wide = f"/v1/admin/recordings/{rid}/transcript-erasure"
    token = harness.client.post(wide + "/preview", headers=admin, json={"recording_id": rid}).json()["preview_token"]
    response = harness.client.post(wide, headers=admin,
                                   json={"recording_id": rid, "preview_token": token, "confirm": True})
    assert response.status_code == 200, response.text
    assert _db_rows(harness, "SELECT COUNT(*) FROM segment_chunk_speakers WHERE recording_id = ?", rid) == [(0,)]
    # Another recording keeps its rows.
    assert _db_rows(harness, "SELECT COUNT(*) FROM segment_chunk_speakers WHERE recording_id = ?", other) == [(3,)]


def test_rows_are_immutable_and_must_match_their_segment(harness: Harness) -> None:
    rid, _ = _transcribe(harness, seed=7)
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        segment_id, chunk_id = conn.execute(
            "SELECT segment_id, chunk_id FROM segment_chunk_speakers WHERE recording_id = ? LIMIT 1", (rid,)
        ).fetchone()
        with pytest.raises(sqlite3.DatabaseError, match="immutable"):
            conn.execute("UPDATE segment_chunk_speakers SET ordinal = 3 WHERE segment_id = ?", (segment_id,))
        with pytest.raises(sqlite3.DatabaseError, match="existing segment"):
            conn.execute("INSERT INTO segment_chunk_speakers VALUES (?, 'rec_other', ?, 1, 'openai_diarized_json')",
                         (segment_id + 1000, chunk_id))
    finally:
        conn.close()


def test_worker_refuses_a_local_diarizer_next_to_provider_speakers(harness: Harness) -> None:
    class AnyDiarizer:
        name = "test"

        def assign(self, pcm, segments):  # pragma: no cover - never reached
            return [None] * len(segments)

    with pytest.raises(ValueError, match="local diarizer"):
        harness.make_worker(_provider(ScriptedTransport()), diarizer=AnyDiarizer())


def test_default_model_writes_no_chunk_speakers(harness: Harness) -> None:
    transport = ScriptedTransport((200, {"text": "一つ目"}), (200, {"text": "二つ目"}))
    rid = harness.upload_ok(standard_wav(seed=8))
    harness.drain(harness.make_worker(_provider(transport, model="gpt-transcribe")))

    segments = _segments(harness, rid)
    assert [s["text"] for s in segments] == ["一つ目", "二つ目"]
    assert [s["chunk_speaker"] for s in segments] == [None, None]
    assert _db_rows(harness, "SELECT COUNT(*) FROM segment_chunk_speakers") == [(0,)]


def test_version_15_archive_upgrades_without_changing_rows(harness: Harness) -> None:
    transport = ScriptedTransport((200, {"text": "一つ目"}), (200, {"text": "二つ目"}))
    harness.upload_ok(standard_wav(seed=9))
    harness.drain(harness.make_worker(_provider(transport, model="gpt-transcribe")))
    for worker in harness.workers:
        worker.close()
    harness.workers.clear()
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        drop_schema_16_objects(conn)
        conn.execute("UPDATE schema_meta SET version = 15")
        conn.commit()
        before = {t: conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall() for t in ("segments", "chunks")}
    finally:
        conn.close()

    init_db(harness.settings.db_path)

    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 16
        assert conn.execute("SELECT COUNT(*) FROM segment_chunk_speakers").fetchone()[0] == 0
        for table, rows in before.items():
            assert conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall() == rows
    finally:
        conn.close()
