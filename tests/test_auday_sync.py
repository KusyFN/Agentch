"""Opt-in synchronous Auday verbose_json mode. Synthetic audio and a fake provider only.

The fake worker boundary: the API's wait loop sleeps through an injectable hook, and the tests make
that hook drain an in-process worker, so the real HTTP multipart route, intake, worker and database
are exercised end to end without timing flakiness, network or credentials.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentch.api import create_app
from agentch.auday_sync import SyncError, SyncWaiter, build_verbose_json
from agentch.auth import SCOPES, create_token
from agentch.config import ConfigError, Settings
from agentch.db import connect
from agentch.providers import (
    ChunkContext,
    FakeTranscriptionProvider,
    TranscriptionError,
    TranscriptionResult,
    TranscriptSegment,
)
from agentch.timeutil import to_ms

from conftest import SILENCE, FrozenClock, Harness, standard_wav, synth_samples, wav_bytes

PATH = "/v1/audio/transcriptions"


def _speech(context: ChunkContext) -> TranscriptionResult:
    return TranscriptionResult(segments=(TranscriptSegment(0, context.duration_ms, f"synthetic chunk {context.chunk_index}"),))


class SyncHarness:
    def __init__(self, harness: Harness, provider: FakeTranscriptionProvider) -> None:
        self.h = harness
        self.provider = provider
        self.worker = harness.make_worker(provider=provider)
        self.sleeps = 0
        app = harness.client.app
        self.waiter: SyncWaiter = app.state.auday_sync
        app.state.auday_sync = dataclasses.replace(self.waiter, sleep=self._sleep)
        self.waiter = app.state.auday_sync

    def _sleep(self, _seconds: float) -> None:
        self.sleeps += 1
        Harness.drain(self.worker)

    def post(self, audio: bytes, *, token: str | None = None, scope: str = "ingest",
             response_format: str = "verbose_json", headers: dict[str, str] | None = None,
             source: str | None = None) -> Any:
        auth = {"Authorization": f"Bearer {token}"} if token else self.h.auth(scope)
        form = {"model": "whisper-1", "response_format": response_format}
        if source is not None:
            form["source"] = source
        return self.h.client.post(PATH, headers={**auth, **(headers or {})}, data=form,
                                  files={"file": ("probe.wav", audio, "audio/wav")})

    def recordings(self) -> int:
        conn = connect(self.h.settings.db_path)
        try:
            return conn.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]
        finally:
            conn.close()

    def new_ingest_token(self) -> str:
        conn = connect(self.h.settings.db_path)
        try:
            return create_token(conn, name="second-ingest", scope="ingest", now_ms=to_ms(self.h.clock()))[1]
        finally:
            conn.close()


def _make_harness(settings: Settings, clock: FrozenClock) -> Iterator[Harness]:
    app = create_app(settings, clock=clock)
    conn = connect(settings.db_path)
    try:
        tokens = {s: create_token(conn, name=f"t-{s}", scope=s, now_ms=to_ms(clock()))[1] for s in SCOPES}
    finally:
        conn.close()
    with TestClient(app) as client:
        harness = Harness(settings=settings, clock=clock, client=client, tokens=tokens)
        yield harness
        for worker in harness.workers:
            worker.close()


@pytest.fixture
def sync_settings(settings: Settings) -> Settings:
    return dataclasses.replace(settings, auday_sync_enabled=True)


@pytest.fixture
def sync(sync_settings: Settings, clock: FrozenClock) -> Iterator[SyncHarness]:
    for harness in _make_harness(sync_settings, clock):
        yield SyncHarness(harness, FakeTranscriptionProvider(script=_speech))


# --- opt-in and legacy behavior ---------------------------------------------------------------


def test_disabled_by_default_rejects_verbose_json_and_keeps_202(harness: Harness) -> None:
    assert harness.settings.auday_sync_enabled is False
    files = {"file": ("probe.wav", standard_wav(), "audio/wav")}
    response = harness.client.post(PATH, headers=harness.auth("ingest"),
                                   data={"response_format": "verbose_json"}, files=files)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "unsupported_response_format"
    assert harness.upload(standard_wav()).status_code == 202


def test_enabled_keeps_legacy_json_202(sync: SyncHarness) -> None:
    response = sync.post(standard_wav(), response_format="json")
    assert response.status_code == 202
    assert "text" not in response.json()
    assert sync.sleeps == 0


def test_diarized_json_is_not_offered(sync: SyncHarness) -> None:
    response = sync.post(standard_wav(), response_format="diarized_json")
    assert response.status_code == 422
    assert sync.recordings() == 0


# --- happy path: real multipart, real units ---------------------------------------------------


def test_verbose_json_returns_source_relative_seconds(sync: SyncHarness) -> None:
    response = sync.post(standard_wav(), headers={"X-Auday-Async": "1"})  # ignored: always sync
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"text", "segments"}
    segments = body["segments"]
    assert len(segments) == 2
    for segment in segments:
        assert set(segment) == {"start", "end", "text"}  # no speaker
        assert 0 <= segment["start"] < segment["end"] <= 9.0  # seconds, within the 9 s source
    # Speech is at 2-3 s and 6-7 s; padding widens it slightly. Milliseconds would be >= 1000.
    assert 1.0 < segments[0]["start"] < 2.5 and 2.5 < segments[0]["end"] < 4.0
    assert 5.0 < segments[1]["start"] < 6.5 and 6.5 < segments[1]["end"] < 8.0
    assert body["text"] == "synthetic chunk 0 synthetic chunk 1"


def test_silence_returns_honest_empty_result(sync: SyncHarness) -> None:
    silent = wav_bytes(synth_samples([(1000, SILENCE)]))
    response = sync.post(silent)
    assert response.status_code == 200, response.text
    assert response.json() == {"text": "", "segments": []}
    assert sync.provider.calls == []  # nothing was sent for transcription, nothing invented


# --- dedupe, idempotency, isolation ----------------------------------------------------------


def test_reused_input_is_not_processed_again(sync: SyncHarness) -> None:
    audio = standard_wav(seed=3)
    first = sync.post(audio)
    calls = len(sync.provider.calls)
    second = sync.post(audio)
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert len(sync.provider.calls) == calls
    assert sync.recordings() == 1


def test_idempotency_conflict_is_409_without_processing(sync: SyncHarness) -> None:
    assert sync.post(standard_wav(seed=1), headers={"Idempotency-Key": "probe-1"}).status_code == 200
    calls = len(sync.provider.calls)
    response = sync.post(standard_wav(seed=2), headers={"Idempotency-Key": "probe-1"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "idempotency_key_reused"
    assert len(sync.provider.calls) == calls and sync.recordings() == 1


def test_deduped_recording_of_another_token_fails_closed(sync: SyncHarness) -> None:
    audio = standard_wav(seed=5)
    assert sync.post(audio).status_code == 200
    calls = len(sync.provider.calls)
    response = sync.post(audio, token=sync.new_ingest_token())
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "sync_result_unavailable"
    assert "synthetic" not in response.text and "rec_" not in response.text
    assert len(sync.provider.calls) == calls and sync.recordings() == 1


def test_deduped_recording_with_other_source_fails_closed(sync: SyncHarness) -> None:
    audio = standard_wav(seed=6)
    assert sync.post(audio, response_format="json", source="manual").status_code == 202
    response = sync.post(audio)
    assert response.status_code == 409
    assert "synthetic" not in response.text


def test_sync_requires_auday_source(sync: SyncHarness) -> None:
    response = sync.post(standard_wav(), source="manual")
    assert response.status_code == 422 and sync.recordings() == 0


@pytest.mark.parametrize("scope", ["read", "admin"])
def test_no_privilege_beyond_ingest(sync: SyncHarness, scope: str) -> None:
    response = sync.post(standard_wav(), scope=scope)
    assert response.status_code == 403
    assert sync.recordings() == 0


def test_missing_token_is_rejected_before_parse(sync: SyncHarness) -> None:
    response = sync.h.client.post(PATH, data={"response_format": "verbose_json"},
                                  files={"file": ("probe.wav", standard_wav(), "audio/wav")})
    assert response.status_code == 401
    assert sync.recordings() == 0


# --- bounds, failure, timeout, concurrency ----------------------------------------------------


def test_byte_bound(sync_settings: Settings, clock: FrozenClock) -> None:
    settings = dataclasses.replace(sync_settings, auday_sync_max_upload_bytes=1024)
    for harness in _make_harness(settings, clock):
        s = SyncHarness(harness, FakeTranscriptionProvider(script=_speech))
        response = s.post(standard_wav())
        assert response.status_code == 413 and s.recordings() == 0


def test_duration_bound_fails_before_intake(sync_settings: Settings, clock: FrozenClock) -> None:
    settings = dataclasses.replace(sync_settings, auday_sync_max_audio_seconds=5)
    for harness in _make_harness(settings, clock):
        s = SyncHarness(harness, FakeTranscriptionProvider(script=_speech))
        response = s.post(standard_wav())
        assert response.status_code == 413
        assert response.json()["detail"]["code"] == "audio_too_long_for_sync"
        assert s.recordings() == 0 and s.provider.calls == []


def test_non_wav_is_rejected_before_intake(sync: SyncHarness) -> None:
    response = sync.post(b"not a wav file at all")
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_sync_audio"
    assert sync.recordings() == 0


def test_transcription_failure_is_502(sync_settings: Settings, clock: FrozenClock) -> None:
    def fail(_context: ChunkContext) -> TranscriptionResult:
        raise TranscriptionError("synthetic permanent failure", retryable=False)

    for harness in _make_harness(sync_settings, clock):
        s = SyncHarness(harness, FakeTranscriptionProvider(script=fail))
        response = s.post(standard_wav())
        assert response.status_code == 502
        assert response.json()["detail"]["code"] == "transcription_failed"


def test_timeout_is_504_not_202(sync_settings: Settings, clock: FrozenClock) -> None:
    settings = dataclasses.replace(sync_settings, auday_sync_wait_seconds=2.0)
    for harness in _make_harness(settings, clock):
        ticks = iter(range(1000))
        app = harness.client.app
        app.state.auday_sync = dataclasses.replace(
            app.state.auday_sync, sleep=lambda _s: None, monotonic=lambda: float(next(ticks))
        )
        files = {"file": ("probe.wav", standard_wav(), "audio/wav")}
        response = harness.client.post(PATH, headers=harness.auth("ingest"),
                                       data={"response_format": "verbose_json"}, files=files)
        assert response.status_code == 504
        assert response.json()["detail"]["code"] == "sync_timeout"
        # The slot is released after the request.
        assert app.state.auday_sync.slots.acquire(blocking=False)
        app.state.auday_sync.slots.release()


def test_concurrency_bound_is_503_before_intake(sync: SyncHarness) -> None:
    held = 0
    while sync.waiter.slots.acquire(blocking=False):
        held += 1
    try:
        response = sync.post(standard_wav())
        assert response.status_code == 503 and response.headers["Retry-After"] == "5"
        assert sync.recordings() == 0
    finally:
        for _ in range(held):
            sync.waiter.slots.release()


# --- renderer: invalid / out-of-range data fails closed ---------------------------------------


def test_renderer_converts_ms_to_seconds_and_skips_empty_text() -> None:
    body = build_verbose_json([(250, 1500, " a "), (1500, 1600, "  "), (1600, 2000, "b")], 2000)
    assert body == {"text": "a b", "segments": [{"start": 0.25, "end": 1.5, "text": "a"},
                                                 {"start": 1.6, "end": 2.0, "text": "b"}]}


@pytest.mark.parametrize("segment", [(-1, 100, "x"), (100, 100, "x"), (200, 100, "x"), (0, 2001, "x")])
def test_renderer_rejects_out_of_range_timing(segment: tuple[int, int, str]) -> None:
    with pytest.raises(SyncError) as info:
        build_verbose_json([segment], 2000)
    assert info.value.status_code == 502 and info.value.code == "invalid_transcript_timing"


@pytest.mark.parametrize(
    "overrides",
    [{"auday_sync_max_upload_bytes": 0}, {"auday_sync_max_upload_bytes": 9 * 1024 * 1024},
     {"auday_sync_max_audio_seconds": 0}, {"auday_sync_wait_seconds": 0},
     {"auday_sync_wait_seconds": 61}, {"auday_sync_max_concurrent": 0}],
)
def test_settings_bounds(settings: Settings, overrides: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        dataclasses.replace(settings, **overrides)


def test_env_opt_in(tmp_path: Any) -> None:
    assert Settings.from_env({"AGENTCH_DATA_DIR": str(tmp_path)}).auday_sync_enabled is False
    enabled = Settings.from_env({"AGENTCH_DATA_DIR": str(tmp_path), "AGENTCH_AUDAY_SYNC_ENABLED": "true"})
    assert enabled.auday_sync_enabled is True
    with pytest.raises(ConfigError):
        Settings.from_env({"AGENTCH_DATA_DIR": str(tmp_path), "AGENTCH_AUDAY_SYNC_ENABLED": "maybe"})

def test_truncated_wav_fails_before_intake(sync: SyncHarness) -> None:
    resp = sync.post(standard_wav()[:-200])
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "invalid_sync_audio"
    assert sync.recordings() == 0 and sync.provider.calls == []


def test_revoked_during_the_wait_cannot_receive_completion(sync: SyncHarness) -> None:
    def process_then_revoke(_wait: float) -> None:
        Harness.drain(sync.worker)
        conn = connect(sync.h.settings.db_path)
        try:
            conn.execute("UPDATE api_tokens SET revoked_at_ms = ? WHERE name = 't-ingest'", (to_ms(sync.h.clock()),))
        finally:
            conn.close()

    sync.h.client.app.state.auday_sync = dataclasses.replace(sync.waiter, sleep=process_then_revoke)
    response = sync.post(standard_wav())
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "sync_result_unavailable"
    assert "synthetic chunk" not in response.text


def test_submillisecond_wav_fails_before_intake(sync: SyncHarness) -> None:
    import io
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0")
    response = sync.post(buffer.getvalue())
    assert response.status_code == 422
    assert sync.recordings() == 0 and sync.provider.calls == []
