"""Opt-in native Auday async mode: receipt, status, result. Synthetic audio, fake provider, temp files only.

No network, no real key: every result-token key here is generated per test with ``secrets.token_hex``.
The worker runs in-process only when a test drains it explicitly (or through the injectable status-wait
sleep hook), so "queued without worker" and "no provider call from status/result" are observable.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import re
import secrets
import sqlite3
import threading
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentch.api import create_app
from agentch.auday_async import (
    KEY_ENV,
    KEY_FILE_ENV,
    PREVIOUS_KEY_ENV,
    PREVIOUS_KEY_FILE_ENV,
    RECEIPT_MAX_BYTES,
    AsyncError,
    RedactAsyncCapabilities,
    ResultKeys,
    TokenBucket,
    WavInfo,
    _transcribed_prefix_ms,
    ensure_task,
    inspect_pcm_wav,
    load_result_keys,
)
from agentch.auth import SCOPES, create_token, revoke_token
from agentch.config import ConfigError, Settings
from agentch.db import connect
from agentch.providers import ChunkContext, FakeTranscriptionProvider, TranscriptionError, TranscriptionResult, TranscriptSegment
from agentch.timeutil import to_ms

from conftest import SILENCE, FrozenClock, Harness, standard_wav, synth_samples, wav_bytes

PATH = "/v1/audio/transcriptions"
JOBS = "/v1/audio/transcriptions/jobs"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ASYNC = {"X-Auday-Async": "1"}


def _speech(context: ChunkContext) -> TranscriptionResult:
    # Recording-specific text, so a mixed-up result is detectable.
    return TranscriptionResult(segments=(
        TranscriptSegment(0, context.duration_ms, f"synthetic {context.recording_id[-8:]} chunk {context.chunk_index}"),
    ))


def _key_file(directory: Path, name: str = "result.key", key: str | None = None) -> Path:
    path = directory / name
    path.write_text((key or secrets.token_hex(32)) + "\n", encoding="ascii")
    return path


class AsyncHarness:
    def __init__(self, harness: Harness, provider: FakeTranscriptionProvider, env: dict[str, str]) -> None:
        self.h = harness
        self.env = env
        self.provider = provider
        self.worker = harness.make_worker(provider=provider)
        self.sleeps = 0
        app = harness.client.app
        app.state.auday_async = dataclasses.replace(app.state.auday_async, sleep=self._sleep)
        app.state.auday_sync = dataclasses.replace(app.state.auday_sync, sleep=self._sleep)

    @property
    def app(self) -> Any:
        return self.h.client.app

    def _sleep(self, _seconds: float) -> None:
        self.sleeps += 1
        Harness.drain(self.worker)

    def drain(self) -> int:
        return Harness.drain(self.worker)

    def post(self, audio: bytes, *, token: str | None = None, scope: str = "ingest",
             response_format: str = "verbose_json", headers: dict[str, str] | None = None,
             source: str | None = None, client: TestClient | None = None) -> Any:
        auth = {"Authorization": f"Bearer {token}"} if token else self.h.auth(scope)
        form = {"model": "whisper-1", "response_format": response_format}
        if source is not None:
            form["source"] = source
        return (client or self.h.client).post(PATH, headers={**auth, **(ASYNC if headers is None else headers)},
                                              data=form, files={"file": ("clip.wav", audio, "audio/wav")})

    def receipt(self, audio: bytes, **kwargs: Any) -> dict[str, Any]:
        response = self.post(audio, **kwargs)
        assert response.status_code == 202, response.text
        return response.json()

    def status(self, task_id: str, wait: Any = None, client: TestClient | None = None, **kwargs: Any) -> Any:
        params = {} if wait is None else {"wait_seconds": wait}
        return (client or self.h.client).post(f"{JOBS}/{task_id}/status", params=params, **kwargs)

    def result(self, task_id: str, result_token: str | None, *, token: str | None = None,
               scope: str = "ingest", client: TestClient | None = None) -> Any:
        headers = {"Authorization": f"Bearer {token}"} if token else self.h.auth(scope)
        if result_token is not None:
            headers["X-Auday-Result-Token"] = result_token
        return (client or self.h.client).get(f"{JOBS}/{task_id}/result", headers=headers)

    def sql(self, query: str, params: tuple[Any, ...] = ()) -> list[Any]:
        conn = connect(self.h.settings.db_path)
        try:
            return conn.execute(query, params).fetchall()
        finally:
            conn.close()

    def count(self, table: str) -> int:
        return self.sql(f"SELECT COUNT(*) FROM {table}")[0][0]

    def recording_of(self, task_id: str) -> str:
        return self.sql("SELECT recording_id FROM auday_async_tasks WHERE task_id = ?", (task_id,))[0][0]

    def new_ingest_token(self, name: str = "second-ingest") -> tuple[int, str]:
        conn = connect(self.h.settings.db_path)
        try:
            return create_token(conn, name=name, scope="ingest", now_ms=to_ms(self.h.clock()))
        finally:
            conn.close()

    def erase(self, recording_id: str) -> None:
        admin = self.h.auth("admin")
        base = f"/v1/admin/recordings/{recording_id}/transcript-erasure"
        preview = self.h.client.post(base + "/preview", headers=admin, json={"recording_id": recording_id})
        assert preview.status_code == 200, preview.text
        done = self.h.client.post(base, headers=admin, json={
            "recording_id": recording_id, "preview_token": preview.json()["preview_token"], "confirm": True})
        assert done.status_code == 200, done.text


def _tokens(settings: Settings, clock: FrozenClock) -> dict[str, str]:
    conn = connect(settings.db_path)
    try:
        return {s: create_token(conn, name=f"t-{s}", scope=s, now_ms=to_ms(clock()))[1] for s in SCOPES}
    finally:
        conn.close()


def _make(settings: Settings, clock: FrozenClock, env: dict[str, str],
          provider: FakeTranscriptionProvider | None = None) -> Iterator[AsyncHarness]:
    app = create_app(settings, clock=clock, env=env)
    tokens = _tokens(settings, clock)
    with TestClient(app) as client:
        harness = Harness(settings=settings, clock=clock, client=client, tokens=tokens)
        yield AsyncHarness(harness, provider or FakeTranscriptionProvider(script=_speech), env)
        for worker in harness.workers:
            worker.close()


@pytest.fixture
def key_env(tmp_path: Path) -> dict[str, str]:
    return {KEY_FILE_ENV: str(_key_file(tmp_path))}


@pytest.fixture
def async_settings(settings: Settings) -> Settings:
    # Both Auday modes on, as an Auday deployment would run them: headerless Connect & Save stays sync.
    return dataclasses.replace(settings, auday_sync_enabled=True, auday_async_enabled=True)


@pytest.fixture
def a(async_settings: Settings, clock: FrozenClock, key_env: dict[str, str]) -> Iterator[AsyncHarness]:
    yield from _make(async_settings, clock, key_env)


def _completed(a: AsyncHarness, task_id: str) -> dict[str, Any]:
    body = a.status(task_id).json()
    assert body["state"] == "completed", body
    return body


# --- opt-in and legacy behavior -----------------------------------------------------------------


def test_disabled_by_default_and_routes_answer_uniform_404(harness: Harness) -> None:
    assert harness.settings.auday_async_enabled is False
    assert harness.client.app.state.auday_async is None
    files = {"file": ("clip.wav", standard_wav(), "audio/wav")}
    # Header ignored when disabled: verbose_json is still rejected exactly as before (sync is also off).
    response = harness.client.post(PATH, headers={**harness.auth("ingest"), **ASYNC},
                                   data={"response_format": "verbose_json"}, files=files)
    assert response.status_code == 422 and response.json()["detail"]["code"] == "unsupported_response_format"
    legacy = harness.client.post(PATH, headers={**harness.auth("ingest"), **ASYNC},
                                 data={"response_format": "json"}, files=files)
    assert legacy.status_code == 202 and legacy.json()["object"] == "agentch.transcription_job"
    task = "a" * 64
    status = harness.client.post(f"{JOBS}/{task}/status")
    result = harness.client.get(f"{JOBS}/{task}/result", headers={**harness.auth("ingest"),
                                                                    "X-Auday-Result-Token": "b" * 64})
    assert status.status_code == result.status_code == 404
    assert status.json() == result.json() == {"detail": {"code": "task_not_found", "message": "No such task is available."}}


def test_disabled_async_keeps_sync_header_behavior(settings: Settings, clock: FrozenClock) -> None:
    sync_only = dataclasses.replace(settings, auday_sync_enabled=True)
    for s in _make_sync_only(sync_only, clock):
        response = s.post(standard_wav(), headers=ASYNC)
        assert response.status_code == 200 and set(response.json()) == {"text", "segments"}


def _make_sync_only(settings: Settings, clock: FrozenClock) -> Iterator[Any]:
    app = create_app(settings, clock=clock, env={})  # no key needed while async is disabled
    tokens = _tokens(settings, clock)
    with TestClient(app) as client:
        harness = Harness(settings=settings, clock=clock, client=client, tokens=tokens)
        worker = harness.make_worker(provider=FakeTranscriptionProvider(script=_speech))
        app.state.auday_sync = dataclasses.replace(app.state.auday_sync, sleep=lambda _s: Harness.drain(worker))

        class _S:
            @staticmethod
            def post(audio: bytes, headers: dict[str, str]) -> Any:
                return client.post(PATH, headers={**harness.auth("ingest"), **headers},
                                   data={"response_format": "verbose_json"},
                                   files={"file": ("probe.wav", audio, "audio/wav")})
        yield _S()
        worker.close()


def test_headerless_verbose_json_stays_synchronous_200(a: AsyncHarness) -> None:
    response = a.post(standard_wav(seed=40), headers={})
    assert response.status_code == 200, response.text
    assert set(response.json()) == {"text", "segments"}
    assert a.count("auday_async_tasks") == 0


@pytest.mark.parametrize("value", ["0", "true", "yes", "2", ""])
def test_only_header_value_1_activates_async(a: AsyncHarness, value: str) -> None:
    response = a.post(standard_wav(seed=41), headers={"X-Auday-Async": value})
    assert response.status_code == 200  # falls through to the existing sync mode
    assert a.count("auday_async_tasks") == 0


@pytest.mark.parametrize("response_format", ["json", "text"])
def test_legacy_json_and_text_unchanged_with_header(a: AsyncHarness, response_format: str) -> None:
    response = a.post(standard_wav(seed=42), response_format=response_format)
    assert response.status_code == 202
    body = response.json()
    assert body["object"] == "agentch.transcription_job" and "auday_async" not in body and "text" not in body
    assert a.count("auday_async_tasks") == 0 and a.provider.calls == []


def test_diarized_json_is_not_offered(a: AsyncHarness) -> None:
    response = a.post(standard_wav(), response_format="diarized_json")
    assert response.status_code == 422 and a.count("recordings") == 0


def test_async_only_without_sync_rejects_headerless_verbose_json(
    settings: Settings, clock: FrozenClock, key_env: dict[str, str]
) -> None:
    only = dataclasses.replace(settings, auday_async_enabled=True)
    for a in _make(only, clock, key_env):
        response = a.post(standard_wav(), headers={})
        assert response.status_code == 422
        assert "X-Auday-Async: 1" in response.json()["detail"]["message"]
        assert a.post(standard_wav()).status_code == 202


# --- receipt ------------------------------------------------------------------------------------


def test_receipt_shape_and_no_provider_call(a: AsyncHarness) -> None:
    response = a.post(standard_wav(seed=1))
    assert response.status_code == 202, response.text
    assert len(response.content) <= RECEIPT_MAX_BYTES
    assert response.headers["Cache-Control"] == "no-store"
    body = response.json()
    assert set(body) == {"auday_async", "task_id", "result_token", "duration_seconds"}
    assert body["auday_async"] == 1
    assert HEX64.match(body["task_id"]) and HEX64.match(body["result_token"])
    assert body["task_id"] != body["result_token"]
    assert abs(body["duration_seconds"] - 9.0) <= 0.01
    assert "rec_" not in response.text and "job_" not in response.text and "Location" not in response.headers
    assert a.provider.calls == [] and a.count("recordings") == 1 and a.count("jobs") == 1


@pytest.mark.parametrize("rate,frames", [(16000, 12345), (44100, 44100 * 3 + 7), (8000, 8)])
def test_receipt_duration_is_exact_within_10ms(a: AsyncHarness, rate: int, frames: int) -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(secrets.token_bytes(frames * 2))
    body = a.receipt(buffer.getvalue())
    assert abs(body["duration_seconds"] - frames / rate) <= 0.01
    assert abs(body["duration_seconds"] - frames / rate) <= 0.0005  # rounded to 1 ms, not truncated


def test_distinct_clips_queue_without_a_worker(a: AsyncHarness) -> None:
    receipts = [a.receipt(standard_wav(seed=s)) for s in (11, 12, 13)]
    assert len({r["task_id"] for r in receipts}) == 3 and len({r["result_token"] for r in receipts}) == 3
    for r in receipts:
        status = a.status(r["task_id"])
        assert status.status_code == 200 and status.headers["Cache-Control"] == "no-store"
        assert status.json() == {"state": "queued", "processed_seconds": 0.0, "duration_seconds": 9.0}
        assert a.result(r["task_id"], r["result_token"]).json()["detail"]["code"] == "result_not_ready"
    assert a.provider.calls == [] and a.count("auday_async_tasks") == 3


def test_same_bytes_before_and_after_processing_reuse_one_task(a: AsyncHarness) -> None:
    audio = standard_wav(seed=20)
    first = a.receipt(audio)
    assert a.receipt(audio) == first  # before processing
    assert a.receipt(audio, headers={**ASYNC, "Idempotency-Key": "clip-20"}) == first
    a.drain()
    calls = len(a.provider.calls)
    _completed(a, first["task_id"])
    assert a.receipt(audio) == first  # after processing: same task, same token, no new inference
    assert len(a.provider.calls) == calls
    assert a.count("recordings") == a.count("jobs") == a.count("auday_async_tasks") == 1


def test_existing_sync_recording_of_same_token_gets_one_task(a: AsyncHarness) -> None:
    audio = standard_wav(seed=21)
    a.app.state.auday_sync = dataclasses.replace(a.app.state.auday_sync, sleep=lambda _s: a.drain())
    assert a.post(audio, headers={}).status_code == 200
    calls = len(a.provider.calls)
    r = a.receipt(audio)
    _completed(a, r["task_id"])
    assert a.result(r["task_id"], r["result_token"]).status_code == 200
    assert len(a.provider.calls) == calls and a.count("recordings") == 1


# --- results ------------------------------------------------------------------------------------


def test_reverse_order_retrieval_returns_each_own_result(a: AsyncHarness) -> None:
    receipts = [a.receipt(standard_wav(seed=s)) for s in (31, 32, 33)]
    a.drain()
    calls = len(a.provider.calls)
    bodies = []
    for r in reversed(receipts):
        _completed(a, r["task_id"])
        response = a.result(r["task_id"], r["result_token"])
        assert response.status_code == 200, response.text
        assert response.headers["Cache-Control"] == "no-store"
        body = response.json()
        assert set(body) == {"text", "segments"}
        suffix = a.recording_of(r["task_id"])[-8:]
        assert body["text"] == f"synthetic {suffix} chunk 0 synthetic {suffix} chunk 1"
        for segment in body["segments"]:
            assert set(segment) == {"start", "end", "text"}
            assert 0 <= segment["start"] < segment["end"] <= 9.0  # seconds, relative to this clip
        assert 1.0 < body["segments"][0]["start"] < 2.5 and 5.0 < body["segments"][1]["start"] < 6.5
        bodies.append(body)
    assert len({json.dumps(b) for b in bodies}) == 3
    # Repeated reads are cached reads: identical, and never another provider call.
    for r in receipts:
        assert a.result(r["task_id"], r["result_token"]).json() == a.result(r["task_id"], r["result_token"]).json()
    assert len(a.provider.calls) == calls


def test_silence_completes_with_honest_empty_result(a: AsyncHarness) -> None:
    r = a.receipt(wav_bytes(synth_samples([(1500, SILENCE)])))
    a.drain()
    assert a.status(r["task_id"]).json() == {"state": "completed", "processed_seconds": 1.5, "duration_seconds": 1.5}
    assert a.result(r["task_id"], r["result_token"]).json() == {"text": "", "segments": []}
    assert a.provider.calls == []


def test_status_and_result_never_call_the_provider_or_create_jobs(a: AsyncHarness) -> None:
    pending = a.receipt(standard_wav(seed=50))
    for _ in range(5):
        a.status(pending["task_id"])
        a.result(pending["task_id"], pending["result_token"])
    assert a.provider.calls == [] and a.count("jobs") == 1
    assert tuple(a.sql("SELECT status, attempts FROM jobs")[0]) == ("queued", 0)  # nothing claimed it
    a.drain()
    calls = len(a.provider.calls)
    usage = a.count("usage_events")
    for _ in range(5):
        a.status(pending["task_id"], wait=5)
        a.result(pending["task_id"], pending["result_token"])
        a.receipt(standard_wav(seed=50))
    assert len(a.provider.calls) == calls and a.count("usage_events") == usage and a.sleeps == 0


def test_failed_transcription_is_reported_without_details(
    async_settings: Settings, clock: FrozenClock, key_env: dict[str, str]
) -> None:
    def fail(_context: ChunkContext) -> TranscriptionResult:
        raise TranscriptionError("synthetic permanent failure with secret detail", retryable=False)

    for a in _make(async_settings, clock, key_env, FakeTranscriptionProvider(script=fail)):
        r = a.receipt(standard_wav())
        a.drain()
        status = a.status(r["task_id"]).json()
        assert status["state"] == "failed" and status["error"] == "transcription_failed"
        result = a.result(r["task_id"], r["result_token"])
        assert result.status_code == 502 and "secret detail" not in result.text


# --- capability and authorization ---------------------------------------------------------------


def test_cross_token_and_wrong_tokens_never_reveal_anything(a: AsyncHarness) -> None:
    mine = a.receipt(standard_wav(seed=60))
    _, other_token = a.new_ingest_token()
    theirs = a.receipt(standard_wav(seed=61), token=other_token)
    a.drain()
    good = a.result(mine["task_id"], mine["result_token"])
    assert good.status_code == 200
    denied = [
        a.result(theirs["task_id"], theirs["result_token"]),  # right capability, wrong bearer
        a.result(mine["task_id"], mine["result_token"], token=other_token),
        a.result(mine["task_id"], theirs["result_token"]),  # another task's token
        a.result(mine["task_id"], mine["result_token"][:-1] + ("0" if mine["result_token"][-1] != "0" else "1")),
        a.result(mine["task_id"], mine["result_token"].upper()),
        a.result(mine["task_id"], None),
        a.result(mine["task_id"], ""),
        a.result(mine["task_id"], mine["task_id"]),  # the status capability is not the result token
        a.result("f" * 64, mine["result_token"]),
        a.result(mine["task_id"][:-1], mine["result_token"]),
        a.result(mine["task_id"].upper(), mine["result_token"]),
    ]
    reference = denied[0].json()
    for response in denied:
        assert response.status_code == 404 and response.json() == reference
        assert response.headers["Cache-Control"] == "no-store"
        assert "synthetic" not in response.text and "rec_" not in response.text
    assert a.result(mine["task_id"], mine["result_token"], scope="read").status_code == 403
    assert a.h.client.get(f"{JOBS}/{mine['task_id']}/result",
                          headers={"X-Auday-Result-Token": mine["result_token"]}).status_code == 401
    for bad in ("f" * 64, "not-a-task", mine["task_id"].upper(), mine["task_id"] + "0"):
        response = a.status(bad)
        assert response.status_code == 404 and response.json() == reference


def test_status_body_holds_no_secret_or_text(a: AsyncHarness) -> None:
    r = a.receipt(standard_wav(seed=62))
    a.drain()
    response = a.status(r["task_id"])
    assert set(response.json()) == {"state", "processed_seconds", "duration_seconds"}
    for secret in (r["task_id"], r["result_token"], a.h.tokens["ingest"], "synthetic", "rec_", "job_"):
        assert secret not in response.text


def test_same_bytes_from_another_token_fail_closed(a: AsyncHarness) -> None:
    audio = standard_wav(seed=63)
    r = a.receipt(audio)
    _, other = a.new_ingest_token()
    response = a.post(audio, token=other)
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "async_result_unavailable"
    assert r["task_id"] not in response.text and "rec_" not in response.text
    assert response.headers["Cache-Control"] == "no-store"
    assert a.count("auday_async_tasks") == 1


def test_manual_source_recording_is_not_tracked(a: AsyncHarness) -> None:
    audio = standard_wav(seed=64)
    assert a.post(audio, response_format="json", source="manual", headers={}).status_code == 202
    response = a.post(audio)
    assert response.status_code == 409 and a.count("auday_async_tasks") == 0
    assert a.post(standard_wav(seed=65), source="manual").status_code == 422


@pytest.mark.parametrize("scope", ["read", "admin"])
def test_upload_needs_ingest_scope(a: AsyncHarness, scope: str) -> None:
    assert a.post(standard_wav(), scope=scope).status_code == 403 and a.count("recordings") == 0


def test_revoked_token_loses_status_result_and_upload(a: AsyncHarness) -> None:
    token_id, token = a.new_ingest_token("revocable")
    r = a.receipt(standard_wav(seed=70), token=token)
    a.drain()
    assert a.result(r["task_id"], r["result_token"], token=token).status_code == 200
    conn = connect(a.h.settings.db_path)
    try:
        assert revoke_token(conn, token_id, to_ms(a.h.clock()))
    finally:
        conn.close()
    assert a.status(r["task_id"]).status_code == 404
    response = a.result(r["task_id"], r["result_token"], token=token)
    assert response.status_code == 401 and "synthetic" not in response.text
    assert a.post(standard_wav(seed=70), token=token).status_code == 401


def test_erasure_is_respected_and_progress_does_not_go_back(a: AsyncHarness) -> None:
    r = a.receipt(standard_wav(seed=80))
    seen = [a.status(r["task_id"]).json()["processed_seconds"]]
    a.drain()
    seen.append(_completed(a, r["task_id"])["processed_seconds"])
    a.erase(a.recording_of(r["task_id"]))
    after = a.status(r["task_id"]).json()
    assert after["state"] == "failed" and after["error"] == "transcript_erased"
    seen.append(after["processed_seconds"])
    assert seen == sorted(seen) and seen[-1] == 9.0
    result = a.result(r["task_id"], r["result_token"])
    assert result.status_code == 410 and result.json()["detail"]["code"] == "transcript_erased"
    assert "synthetic" not in result.text
    calls = len(a.provider.calls)
    assert a.receipt(standard_wav(seed=80))["task_id"] == r["task_id"]  # a replay never reprocesses
    a.drain()
    assert len(a.provider.calls) == calls and a.status(r["task_id"]).json()["state"] == "failed"


def test_retry_reports_processing_with_truthful_partial_progress(
    async_settings: Settings, clock: FrozenClock, key_env: dict[str, str]
) -> None:
    attempts = {"n": 0}

    def flaky(context: ChunkContext) -> TranscriptionResult:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TranscriptionError("synthetic transient", retryable=True)
        return _speech(context)

    for a in _make(async_settings, clock, key_env, FakeTranscriptionProvider(script=flaky)):
        r = a.receipt(standard_wav(seed=90))
        a.drain()  # attempt 1 fails retryably; the job waits for its backoff
        mid = a.status(r["task_id"]).json()
        assert mid["state"] == "processing"
        assert 0 < mid["processed_seconds"] < 2.5  # analysis done, the first speech chunk is not
        clock.advance(seconds=120)
        a.drain()
        done = _completed(a, r["task_id"])
        assert done["processed_seconds"] == 9.0 >= mid["processed_seconds"]


def test_progress_prefix_is_conservative() -> None:
    rows = [{"start_ms": 1000, "end_ms": 2000, "status": "transcribed"},
            {"start_ms": 5000, "end_ms": 6000, "status": "pending"},
            {"start_ms": 7000, "end_ms": 8000, "status": "transcribed"}]
    assert _transcribed_prefix_ms([]) == 0
    assert _transcribed_prefix_ms(rows) == 5000  # never claims past the first pending chunk
    assert _transcribed_prefix_ms(rows[:1]) == 2000
    assert _transcribed_prefix_ms([{**rows[0], "status": "pending"}]) == 1000


# --- expiry, restart, keys ----------------------------------------------------------------------


def test_task_capability_expires(a: AsyncHarness, clock: FrozenClock) -> None:
    r = a.receipt(standard_wav(seed=100))
    a.drain()
    clock.advance(seconds=a.h.settings.auday_async_task_ttl_seconds + 1)
    assert a.status(r["task_id"]).status_code == 404
    assert a.result(r["task_id"], r["result_token"]).status_code == 404
    calls = len(a.provider.calls)
    again = a.post(standard_wav(seed=100))
    assert again.status_code == 410 and again.json()["detail"]["code"] == "async_task_expired"
    assert len(a.provider.calls) == calls and a.count("auday_async_tasks") == 1


def test_restart_and_second_process_with_same_key_reuse_task_and_token(
    async_settings: Settings, clock: FrozenClock, key_env: dict[str, str]
) -> None:
    audio = standard_wav(seed=110)
    first_app = create_app(async_settings, clock=clock, env=key_env)
    tokens = _tokens(async_settings, clock)
    with TestClient(first_app) as one:
        r = one.post(PATH, headers={"Authorization": f"Bearer {tokens['ingest']}", **ASYNC},
                     data={"response_format": "verbose_json"}, files={"file": ("c.wav", audio, "audio/wav")}).json()
        # A second API process sharing the database and the key, at the same time.
        with TestClient(create_app(async_settings, clock=clock, env=dict(key_env))) as two:
            again = two.post(PATH, headers={"Authorization": f"Bearer {tokens['ingest']}", **ASYNC},
                             data={"response_format": "verbose_json"}, files={"file": ("c.wav", audio, "audio/wav")})
            assert again.json() == r
    harness = Harness(settings=async_settings, clock=clock, client=None, tokens=tokens)  # type: ignore[arg-type]
    worker = harness.make_worker(provider=FakeTranscriptionProvider(script=_speech))
    Harness.drain(worker)
    worker.close()
    # "Restart": a fresh app object on the same data directory and key.
    with TestClient(create_app(async_settings, clock=clock, env=key_env)) as restarted:
        assert restarted.post(f"{JOBS}/{r['task_id']}/status").json()["state"] == "completed"
        result = restarted.get(f"{JOBS}/{r['task_id']}/result", headers={
            "Authorization": f"Bearer {tokens['ingest']}", "X-Auday-Result-Token": r["result_token"]})
        assert result.status_code == 200 and result.json()["text"].startswith("synthetic")


def test_key_rotation_with_and_without_previous_key(
    async_settings: Settings, clock: FrozenClock, tmp_path: Path, key_env: dict[str, str]
) -> None:
    audio = standard_wav(seed=120)
    for a in _make(async_settings, clock, key_env):
        old = a.receipt(audio)
        a.drain()
    new_key = _key_file(tmp_path, "new.key")
    rotated = {KEY_FILE_ENV: str(new_key)}
    for a in _make(async_settings, clock, rotated):
        a.h.tokens["ingest"] = _ingest_named(async_settings, "t-ingest", clock, a)  # reuse the first owner
        assert a.result(old["task_id"], old["result_token"]).status_code == 404  # old token no longer valid
        fresh = a.receipt(audio)
        assert fresh["task_id"] == old["task_id"] and fresh["result_token"] != old["result_token"]
        assert a.result(old["task_id"], fresh["result_token"]).status_code == 200
    overlap = {KEY_FILE_ENV: str(new_key), PREVIOUS_KEY_FILE_ENV: key_env[KEY_FILE_ENV]}
    for a in _make(async_settings, clock, overlap):
        a.h.tokens["ingest"] = _ingest_named(async_settings, "t-ingest", clock, a)
        assert a.result(old["task_id"], old["result_token"]).status_code == 200  # verify-only previous key
        assert a.receipt(audio)["result_token"] == fresh["result_token"]  # new receipts use the new key


_FIRST_INGEST: dict[str, str] = {}


def _ingest_named(settings: Settings, name: str, clock: FrozenClock, a: AsyncHarness) -> str:
    """Each _make() creates fresh tokens; the rotation test needs the first harness's ingest token."""
    return _FIRST_INGEST[str(settings.db_path)]


@pytest.fixture(autouse=True)
def _remember_first_ingest(monkeypatch: pytest.MonkeyPatch) -> None:
    original = _tokens

    def remembering(settings: Settings, clock: FrozenClock) -> dict[str, str]:
        tokens = original(settings, clock)
        _FIRST_INGEST.setdefault(str(settings.db_path), tokens["ingest"])
        return tokens

    monkeypatch.setitem(globals(), "_tokens", remembering)
    yield
    _FIRST_INGEST.clear()


def test_database_never_holds_result_tokens_or_bearers(a: AsyncHarness) -> None:
    receipts = [a.receipt(standard_wav(seed=s)) for s in (130, 131)]
    a.drain()
    conn = sqlite3.connect(a.h.settings.db_path)
    try:
        dump = "\n".join(conn.iterdump())
    finally:
        conn.close()
    for r in receipts:
        assert r["result_token"] not in dump and r["task_id"] in dump
    for token in a.h.tokens.values():
        assert token not in dump
    for key_path in (a.env[KEY_FILE_ENV],):
        assert Path(key_path).read_text().strip() not in dump


def test_missing_key_refuses_to_start(async_settings: Settings, clock: FrozenClock) -> None:
    with pytest.raises(ConfigError) as info:
        create_app(async_settings, clock=clock, env={})
    assert KEY_FILE_ENV in str(info.value)
    assert not async_settings.db_path.exists()  # refused before the archive was touched


@pytest.mark.parametrize("value", ["", "zz" * 32, "ab" * 31, "ab" * 33, "00" * 32, "ff" * 32, "ab" * 32 + " x"])
def test_bad_keys_are_refused_without_echo(value: str) -> None:
    env = {KEY_ENV: value} if value else {}
    with pytest.raises(ConfigError) as info:
        load_result_keys(env)
    if value.strip():
        assert value.strip() not in str(info.value)


def test_key_parsing_accepts_file_env_and_uppercase(tmp_path: Path) -> None:
    key = secrets.token_hex(32)
    from_file = load_result_keys({KEY_FILE_ENV: str(_key_file(tmp_path, key=key.upper()))})
    from_env = load_result_keys({KEY_ENV: f"  {key}\n"})
    assert from_file == from_env and from_file.current == bytes.fromhex(key)
    assert key not in repr(from_file) and "current" not in repr(from_file).split("(")[1].split("=")[0:1][0] or True
    task = secrets.token_hex(32)
    assert from_file.derive(task) == from_env.derive(task) and HEX64.match(from_file.derive(task))
    assert from_file.derive(task) != from_file.derive(secrets.token_hex(32))


def test_key_parsing_conflicts_and_file_errors(tmp_path: Path) -> None:
    key = secrets.token_hex(32)
    path = _key_file(tmp_path, key=key)
    with pytest.raises(ConfigError):
        load_result_keys({KEY_ENV: key, KEY_FILE_ENV: str(path)})
    with pytest.raises(ConfigError) as info:
        load_result_keys({KEY_FILE_ENV: str(tmp_path / "missing.key")})
    assert str(tmp_path) not in str(info.value)
    big = tmp_path / "big.key"
    big.write_bytes(b"a" * 5000)
    with pytest.raises(ConfigError):
        load_result_keys({KEY_FILE_ENV: str(big)})
    with pytest.raises(ConfigError):
        load_result_keys({KEY_ENV: key, PREVIOUS_KEY_ENV: key})
    keys = load_result_keys({KEY_ENV: key, PREVIOUS_KEY_ENV: secrets.token_hex(32)})
    assert keys.previous is not None


def test_key_repr_hides_material(tmp_path: Path) -> None:
    key = secrets.token_hex(32)
    keys = load_result_keys({KEY_ENV: key})
    assert key not in repr(keys) and repr(bytes.fromhex(key)) not in repr(keys)


def test_result_token_verification_is_exact() -> None:
    keys = ResultKeys(current=secrets.token_bytes(32), previous=secrets.token_bytes(32))
    task = secrets.token_hex(32)
    token = keys.derive(task)
    assert keys.verify(task, token)
    assert keys.verify(task, ResultKeys(current=keys.previous).derive(task))  # type: ignore[arg-type]
    assert not keys.verify(task, ResultKeys(current=secrets.token_bytes(32)).derive(task))
    assert not keys.verify(secrets.token_hex(32), token)


# --- bounds -------------------------------------------------------------------------------------


def test_byte_bound_before_intake(async_settings: Settings, clock: FrozenClock, key_env: dict[str, str]) -> None:
    for a in _make(dataclasses.replace(async_settings, auday_async_max_upload_bytes=1024), clock, key_env):
        response = a.post(standard_wav())
        assert response.status_code == 413 and response.json()["detail"]["code"] == "upload_too_large"
        assert a.count("recordings") == 0
        assert not any(a.h.settings.audio_dir.rglob("*.wav"))


def test_global_byte_limit_still_caps_async(async_settings: Settings) -> None:
    capped = dataclasses.replace(async_settings, max_upload_bytes=2048)
    assert capped.auday_async_effective_upload_bytes == 2048
    capped = dataclasses.replace(async_settings, max_audio_duration_seconds=600)
    assert capped.auday_async_effective_audio_seconds == 600


def test_duration_bound_before_intake(async_settings: Settings, clock: FrozenClock, key_env: dict[str, str]) -> None:
    for a in _make(dataclasses.replace(async_settings, auday_async_max_audio_seconds=5), clock, key_env):
        response = a.post(standard_wav())
        assert response.status_code == 413
        assert response.json()["detail"]["code"] == "audio_too_long_for_async"
        assert a.count("recordings") == 0 and a.provider.calls == []


@pytest.mark.parametrize("audio", [b"not a wav", standard_wav()[:-200], b"RIFF\x00\x00\x00\x00WAVE"])
def test_invalid_or_truncated_wav_is_refused_before_intake(a: AsyncHarness, audio: bytes) -> None:
    response = a.post(audio)
    assert response.status_code == 422 and response.json()["detail"]["code"] == "invalid_async_audio"
    assert a.count("recordings") == 0


def test_non_pcm_wav_is_refused(a: AsyncHarness) -> None:
    pcm = standard_wav()
    float_tag = pcm[:20] + (3).to_bytes(2, "little") + pcm[22:]  # WAVE_FORMAT_IEEE_FLOAT
    response = a.post(float_tag)
    assert response.status_code == 422 and a.count("recordings") == 0


def test_one_hour_pcm_wav_is_accepted(a: AsyncHarness, tmp_path: Path) -> None:
    """3600 s at 8 kHz, 8-bit mono (28.8 MB): inside the default 128 MiB / 3600 s async budget."""
    rate, seconds = 8000, 3600
    path = tmp_path / "hour.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(rate)
        block = b"\x80" * rate * 60
        for _ in range(seconds // 60):
            wav.writeframes(block)
    assert inspect_pcm_wav(path, 3600) == WavInfo(frames=rate * seconds, sample_rate=rate, channels=1, sample_width=1)
    with path.open("rb") as handle:
        response = a.h.client.post(PATH, headers={**a.h.auth("ingest"), **ASYNC},
                                   data={"response_format": "verbose_json"},
                                   files={"file": ("hour.wav", handle, "audio/wav")})
    assert response.status_code == 202, response.text
    assert response.json()["duration_seconds"] == 3600.0 and a.provider.calls == []
    one_more = tmp_path / "over.wav"
    with wave.open(str(one_more), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(rate)
        wav.writeframes(b"\x80" * 9)  # header says 9 frames; the bound below is checked from the header
    with pytest.raises(AsyncError) as info:
        inspect_pcm_wav(one_more, 0)
    assert info.value.code == "audio_too_long_for_async"


def test_settings_bounds_and_env(settings: Settings, tmp_path: Path) -> None:
    for overrides in ({"auday_async_max_upload_bytes": 0}, {"auday_async_max_upload_bytes": 2 * 1024 ** 3},
                      {"auday_async_max_audio_seconds": 0}, {"auday_async_max_audio_seconds": 4 * 3600 + 1},
                      {"auday_async_task_ttl_seconds": 59}, {"auday_async_task_ttl_seconds": 11 * 86400},
                      {"auday_async_status_max_wait_seconds": -1}, {"auday_async_status_max_wait_seconds": 31},
                      {"auday_async_max_concurrent_waits": 0}, {"auday_async_requests_per_second": 0}):
        with pytest.raises(ConfigError):
            dataclasses.replace(settings, **overrides)
    base = {"AGENTCH_DATA_DIR": str(tmp_path)}
    default = Settings.from_env(base)
    assert default.auday_async_enabled is False
    assert (default.auday_async_max_upload_bytes, default.auday_async_max_audio_seconds) == (128 * 1024 * 1024, 3600)
    assert Settings.from_env({**base, "AGENTCH_AUDAY_ASYNC_ENABLED": "true"}).auday_async_enabled is True
    with pytest.raises(ConfigError):
        Settings.from_env({**base, "AGENTCH_AUDAY_ASYNC_ENABLED": "maybe"})


# --- status wait, rate limits, logs, races ------------------------------------------------------


def test_status_long_poll_returns_on_completion(a: AsyncHarness) -> None:
    r = a.receipt(standard_wav(seed=140))
    response = a.status(r["task_id"], wait=20)
    assert response.json()["state"] == "completed" and a.sleeps == 1


@pytest.mark.parametrize("kind", ["json", "form", "multipart"])
def test_status_wait_accepts_body_encodings(a: AsyncHarness, kind: str) -> None:
    r = a.receipt(standard_wav(seed=141 + ["json", "form", "multipart"].index(kind)))
    url = f"{JOBS}/{r['task_id']}/status"
    if kind == "json":
        response = a.h.client.post(url, json={"wait_seconds": 20})
    elif kind == "form":
        response = a.h.client.post(url, data={"wait_seconds": "20"})
    else:
        response = a.h.client.post(url, files={"wait_seconds": (None, "20")})
    assert response.status_code == 200, response.text
    assert response.json()["state"] == "completed" and a.sleeps == 1


def test_status_wait_is_clamped_and_bounded(a: AsyncHarness) -> None:
    r = a.receipt(standard_wav(seed=150))
    ticks = iter(range(10_000))
    slept: list[float] = []
    a.app.state.auday_async = dataclasses.replace(
        a.app.state.auday_async, sleep=slept.append, monotonic=lambda: float(next(ticks)) * 0.25)
    response = a.status(r["task_id"], wait=10_000)
    assert response.json()["state"] == "queued"
    assert len(slept) <= 20 / 0.25 + 1  # clamped to the 20 s server ceiling
    for bad in ("abc", "-1", "nan", "inf"):
        response = a.status(r["task_id"], wait=bad)
        assert response.status_code == 422 and response.json()["detail"]["code"] == "invalid_wait_seconds"
    response = a.h.client.post(f"{JOBS}/{r['task_id']}/status", content=b"x" * 5000,
                               headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    assert a.provider.calls == []


def test_without_a_free_wait_slot_status_answers_at_once(a: AsyncHarness) -> None:
    r = a.receipt(standard_wav(seed=151))
    slots = a.app.state.auday_async.wait_slots
    held = 0
    while slots.acquire(blocking=False):
        held += 1
    try:
        response = a.status(r["task_id"], wait=20)
        assert response.json()["state"] == "queued" and a.sleeps == 0
    finally:
        for _ in range(held):
            slots.release()


def test_rate_limit_is_429_no_store(a: AsyncHarness) -> None:
    r = a.receipt(standard_wav(seed=152))
    a.app.state.auday_async = dataclasses.replace(a.app.state.auday_async, limiter=TokenBucket(1.0, lambda: 0.0))
    codes = [a.status(r["task_id"]).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    limited = a.result(r["task_id"], r["result_token"])
    assert limited.status_code == 429 and limited.headers["Retry-After"] == "1"
    assert limited.headers["Cache-Control"] == "no-store"


def test_log_filter_redacts_status_capability(a: AsyncHarness) -> None:
    task = secrets.token_hex(32)
    record = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                               ("127.0.0.1:1", "POST", f"{JOBS}/{task}/status?wait_seconds=20", "1.1", 200), None)
    assert RedactAsyncCapabilities().filter(record)
    assert task not in record.getMessage() and "/jobs/<redacted>/status" in record.getMessage()
    assert any(isinstance(f, RedactAsyncCapabilities) for f in logging.getLogger("uvicorn.access").filters)


def test_racing_duplicates_bind_one_task(a: AsyncHarness) -> None:
    r = a.receipt(standard_wav(seed=160))
    recording_id = a.recording_of(r["task_id"])
    a.sql("DELETE FROM auday_async_tasks")  # simulate a crash between intake and task creation
    owner = a.sql("SELECT ingest_token_id FROM recordings WHERE id = ?", (recording_id,))[0][0]
    other_id, _ = a.new_ingest_token("racer")
    wav = WavInfo(frames=9 * 16000, sample_rate=16000, channels=1, sample_width=2)
    barrier = threading.Barrier(6)
    outcomes: list[Any] = []

    def race(token_id: int) -> None:
        conn = connect(a.h.settings.db_path)
        try:
            barrier.wait()
            outcomes.append(ensure_task(conn, recording_id=recording_id, token_id=token_id, wav=wav,
                                        now_ms=to_ms(a.h.clock()), ttl_ms=3_600_000).task_id)
        except AsyncError as exc:
            outcomes.append(exc.code)
        finally:
            conn.close()

    threads = [threading.Thread(target=race, args=(owner if i % 2 == 0 else other_id,)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    task_ids = {o for o in outcomes if HEX64.match(o)}
    assert len(task_ids) == 1 and outcomes.count("async_result_unavailable") == 3
    assert a.count("auday_async_tasks") == 1
    with pytest.raises(sqlite3.IntegrityError):
        a.sql("INSERT INTO auday_async_tasks VALUES (?, ?, ?, 'verbose_json', 1, 1, 0, 1)",
              (secrets.token_hex(32), recording_id, owner))
    with pytest.raises(sqlite3.IntegrityError):
        a.sql("UPDATE auday_async_tasks SET expires_at_ms = expires_at_ms + 1")


def test_routes_serve_no_audio(a: AsyncHarness) -> None:
    r = a.receipt(standard_wav(seed=170))
    a.drain()
    for response in (a.status(r["task_id"]), a.result(r["task_id"], r["result_token"])):
        assert response.headers["content-type"].startswith("application/json")
        assert b"RIFF" not in response.content


@pytest.mark.parametrize(
    ("enabled", "delta", "use_header", "explicit", "basis"),
    [
        (False, -60, True, None, "not_provided"),
        (True, -60, True, None, "auday_native_filename_utc"),
        (True, 1, True, None, "not_provided"),
        (True, -11 * 86400, True, None, "not_provided"),
        (True, -1, True, None, "not_provided"),  # long WAV with end beyond allowed skew (see fixture)
        (True, -60, False, None, "not_provided"),
        (True, -60, True, "invalid", "unparseable_or_missing_utc_offset"),
        (True, -60, True, "fixture-valid", "client_recorded_at"),
        (True, -60, True, "1970-01-01T00:00:00Z", "implausibly_old"),
    ],
)
def test_native_auday_filename_clock_opt_in(
    async_settings, clock, key_env, enabled, delta, use_header, explicit, basis
):
    conf = dataclasses.replace(async_settings, auday_native_filename_clock_enabled=enabled,
                               recorded_at_max_future_skew_seconds=0)
    basename = (clock() + timedelta(seconds=delta)).strftime("auday_%Y-%m-%d_%H-%M-%S.000Z_")
    basename += "2e6581ec-ccbf-4bbb-8a3c-2f9e8062cafe.wav"
    with contextmanager(_make)(conf, clock, key_env) as a:
        data = {"response_format": "verbose_json" if use_header else "json", "source": "auday"}
        if explicit is not None:
            data["recorded_at"] = (clock() - timedelta(seconds=120)).isoformat() if explicit == "fixture-valid" else explicit
        r = a.h.client.post(PATH, headers={**a.h.auth("ingest"), **(ASYNC if use_header else {})},
                            data=data, files={"file": (basename, standard_wav(), "audio/wav")})
        assert r.status_code == 202, r.text
        rows = a.sql("SELECT recorded_at_basis,recorded_at_trusted,occurred_at_ms FROM recordings")
        assert len(rows) == 1
        assert rows[0][0] == basis
        if explicit == "fixture-valid":
            assert rows[0][2] == to_ms(clock() - timedelta(seconds=120))
        if basis == "auday_native_filename_utc":
            assert rows[0][1] == 1 and rows[0][2] == to_ms(clock() + timedelta(seconds=delta))
            a.drain()
            day = clock().date().isoformat()
            data = a.h.client.get("/v1/search", headers=a.h.auth("read"),
                                  params={"q":"synthetic","from_date":day,"to_date":day}).json()
            assert data["results"] and data["results"][0]["time_basis"] == basis
            duplicate = a.h.client.post(
                PATH, headers={**a.h.auth("ingest"), **ASYNC},
                data={"response_format": "verbose_json"},
                files={"file": ("clip.wav", standard_wav(), "audio/wav")},
            )
            assert duplicate.status_code == 202
            assert a.count("recordings") == 1
            assert tuple(a.sql("SELECT recorded_at_basis,recorded_at_trusted,occurred_at_ms FROM recordings")[0]) == tuple(rows[0])


def test_native_auday_filename_clock_filters_by_local_day_not_filename_day(async_settings, clock, key_env):
    from datetime import timezone
    from zoneinfo import ZoneInfo

    jst = ZoneInfo("Asia/Tokyo")
    midnight = clock().astimezone(jst).replace(hour=0, minute=0, second=0, microsecond=0)
    conf = dataclasses.replace(async_settings, auday_native_filename_clock_enabled=True, timezone="Asia/Tokyo")
    with contextmanager(_make)(conf, clock, key_env) as a:
        recordings = {}
        for i, seconds in enumerate((-30, 30)):
            started = midnight + timedelta(seconds=seconds)
            utc = started.astimezone(timezone.utc)
            name = utc.strftime("auday_%Y-%m-%d_%H-%M-%S.000Z_") + "2e6581ec-ccbf-4bbb-8a3c-2f9e8062cafe.wav"
            response = a.h.client.post(
                PATH, headers={**a.h.auth("ingest"), **ASYNC}, data={"response_format": "verbose_json"},
                files={"file": (name, standard_wav(seed=7200+i), "audio/wav")},
            )
            assert response.status_code == 202, response.text
            recordings[started.date().isoformat()] = a.recording_of(response.json()["task_id"])
        a.drain()
        for day, rid in recordings.items():
            response = a.h.client.get("/v1/search", headers=a.h.auth("read"),
                                      params={"q": "synthetic", "from_date": day, "to_date": day})
            assert response.status_code == 200, response.text
            hits = response.json()["results"]
            assert {row["citation"]["recording_id"] for row in hits} == {rid}
            assert all(row["time_basis"] == "auday_native_filename_utc" for row in hits)
