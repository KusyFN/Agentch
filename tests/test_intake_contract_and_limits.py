"""Async intake contract, upload pre-check, decoded-duration limit and safe failure states.

All inputs are synthetic; no network, no real credentials and no real ffmpeg are required.
"""

from __future__ import annotations

import stat
import sys
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from conftest import Harness, standard_wav

from agentch.audio import FFMPEG_PROTOCOL_WHITELIST, AudioDecodeError, AudioTooLongError, FfmpegDecoder
from agentch.providers import FakeTranscriptionProvider, OpenAITranscriptionProvider


@pytest.mark.parametrize("response_format", ["json", "text"])
def test_upload_returns_202_job_metadata_and_no_transcript_text(harness: Harness, response_format: str) -> None:
    response = harness.client.post(
        "/v1/audio/transcriptions",
        headers=harness.auth("ingest"),
        data={"model": "whisper-1", "response_format": response_format},
        files={"file": ("a.wav", standard_wav(seed=60), "audio/wav")},
    )

    assert response.status_code == 202
    body = response.json()
    assert "text" not in body
    job = body["agentch"]
    assert job["status"] == "queued"
    assert job["status_url"] == f"/v1/recordings/{job['recording_id']}"
    assert response.headers["Location"] == job["status_url"]
    assert response.headers["X-Agentch-Job-Id"] == job["job_id"]


def test_manual_polling_reports_queued_then_transcribed(harness: Harness) -> None:
    response = harness.upload(standard_wav(seed=61))
    status_url = response.json()["agentch"]["status_url"]

    assert harness.get(status_url).json()["status"] == "queued"
    harness.drain(harness.make_worker())
    assert harness.get(status_url).json()["status"] == "transcribed"


def test_declared_oversize_body_is_rejected_before_parsing_or_auth(harness: Harness) -> None:
    harness.client.app.state.settings = replace(harness.settings, max_upload_bytes=1000)

    # No Authorization header: a 413 instead of 401 shows the request was refused
    # before multipart parsing and dependency resolution.
    response = harness.client.post(
        "/v1/audio/transcriptions", files={"file": ("a.wav", standard_wav(seed=62), "audio/wav")}
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "upload_too_large"
    assert not list((harness.settings.audio_dir / "incoming").iterdir())


def test_audio_over_configured_duration_fails_before_any_provider_call(harness: Harness) -> None:
    # The standard synthetic recording is 9 s long.
    harness.settings = replace(harness.settings, max_audio_duration_seconds=5)
    provider = FakeTranscriptionProvider()
    worker = harness.make_worker(provider)
    recording_id = harness.upload_ok(standard_wav(seed=63))

    harness.drain(worker)

    job = harness.job_for(recording_id)
    assert job["status"] == "failed" and job["attempts"] == 1
    assert "5s limit" in job["last_error"]
    assert provider.calls == []
    assert harness.get("/v1/admin/usage", scope="admin").json()["days"] == []


def test_uncertain_send_outcome_fails_job_once_for_manual_recovery(harness: Harness) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        request.read()
        raise httpx.ReadTimeout("no response", request=request)

    provider = OpenAITranscriptionProvider(
        api_key="sk-test-not-a-real-key",
        model="gpt-transcribe",
        base_url="https://transcription.invalid/v1",
        timeout_seconds=5,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    worker = harness.make_worker(provider)
    recording_id = harness.upload_ok(standard_wav(seed=64))

    for _ in range(5):
        worker.run_once()
        harness.clock.advance(seconds=120)

    job = harness.job_for(recording_id)
    assert job["status"] == "failed" and job["attempts"] == 1
    assert calls["count"] == 1
    assert "outcome unknown" in job["last_error"]
    (day,) = harness.get("/v1/admin/usage", scope="admin").json()["days"]
    assert (day["calls"], day["permanent_errors"]) == (1, 1)

    retry = harness.client.post(f"/v1/admin/jobs/{job['job_id']}/retry", headers=harness.auth("admin"))
    assert retry.status_code == 200
    harness.drain(harness.make_worker())
    assert harness.job_for(recording_id)["status"] == "succeeded"


def test_ffmpeg_command_restricts_input_to_local_files_and_bounds_output(tmp_path: Path) -> None:
    command = FfmpegDecoder("ffmpeg", 10, max_duration_seconds=60).command(tmp_path / "x.wav")

    assert command[command.index("-protocol_whitelist") + 1] == FFMPEG_PROTOCOL_WHITELIST == "file"
    assert "-format_whitelist" in command
    assert command[command.index("-i") + 1] == f"file:{tmp_path / 'x.wav'}"
    assert command[command.index("-t") + 1] == "61"


def _fake_ffmpeg(tmp_path: Path, body: str) -> str:
    script = tmp_path / "fake-ffmpeg"
    script.write_text(f"#!{sys.executable}\nimport sys\n{body}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


@pytest.mark.skipif(sys.platform == "win32", reason="uses an executable script as a stand-in for ffmpeg")
def test_ffmpeg_failure_message_does_not_include_stderr(tmp_path: Path) -> None:
    ffmpeg = _fake_ffmpeg(tmp_path, "sys.stderr.write('MARKER-from-stderr\\n'); sys.exit(1)")

    with pytest.raises(AudioDecodeError) as error:
        FfmpegDecoder(ffmpeg, 10, max_duration_seconds=60).decode(tmp_path / "x.wav")

    assert "MARKER" not in str(error.value)
    assert "exit 1" in str(error.value)


@pytest.mark.skipif(sys.platform == "win32", reason="uses an executable script as a stand-in for ffmpeg")
def test_decoder_rejects_output_longer_than_limit(tmp_path: Path) -> None:
    # 3 s of silent 16 kHz int16 PCM against a 2 s limit.
    ffmpeg = _fake_ffmpeg(tmp_path, "sys.stdout.buffer.write(bytes(3 * 16000 * 2))")

    with pytest.raises(AudioTooLongError):
        FfmpegDecoder(ffmpeg, 10, max_duration_seconds=2).decode(tmp_path / "x.wav")
