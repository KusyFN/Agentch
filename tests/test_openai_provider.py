"""OpenAI adapter behaviour against a mocked transport. No network access and no real key."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from conftest import standard_wav

from agentch.config import ConfigError, Settings
from agentch.providers import ChunkContext, OpenAITranscriptionProvider, TranscriptionError
from agentch.runtime import build_provider

FAKE_KEY = "sk-test-not-a-real-key"
CONTEXT = ChunkContext(recording_id="rec_" + "0" * 32, chunk_index=0, duration_ms=1800)


def _provider(handler) -> OpenAITranscriptionProvider:
    return OpenAITranscriptionProvider(
        api_key=FAKE_KEY,
        model="configured-transcribe-model",
        base_url="https://transcription.invalid/v1",
        timeout_seconds=5,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


@pytest.fixture
def chunk(tmp_path: Path) -> Path:
    path = tmp_path / "0000.wav"
    path.write_bytes(standard_wav())
    return path


def test_sends_multipart_request_and_maps_text_and_usage(chunk: Path) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = request.read()
        return httpx.Response(200, json={"text": "こんにちは", "usage": {"input_tokens": 12, "output_tokens": 3}})

    result = _provider(handler).transcribe(chunk, CONTEXT, "ja")

    assert seen["url"] == "https://transcription.invalid/v1/audio/transcriptions"
    assert seen["auth"] == f"Bearer {FAKE_KEY}"
    assert b'name="model"' in seen["body"] and b"configured-transcribe-model" in seen["body"]
    assert b'name="language"' in seen["body"]
    assert [(s.start_ms, s.end_ms, s.text) for s in result.segments] == [(0, 1800, "こんにちは")]
    assert (result.input_tokens, result.output_tokens) == (12, 3)


@pytest.mark.parametrize(
    ("status", "payload", "retryable"),
    [
        (429, {"error": {"code": "rate_limit_exceeded"}}, True),
        (429, {"error": {"code": "insufficient_quota"}}, False),
        (503, {"error": {"type": "server_error"}}, True),
        (408, {"error": {"type": "timeout"}}, True),
        # May arrive after the audio was processed and billed: no automatic retry.
        (500, {"error": {"type": "server_error"}}, False),
        (502, {}, False),
        (504, {}, False),
        (400, {"error": {"code": "invalid_value", "message": f"bad key {FAKE_KEY}"}}, False),
        (401, {"error": {"code": "invalid_api_key"}}, False),
    ],
)
def test_classifies_errors_without_leaking_provider_messages(chunk: Path, status: int, payload: dict, retryable: bool) -> None:
    provider = _provider(lambda request: httpx.Response(status, json=payload))

    with pytest.raises(TranscriptionError) as error:
        provider.transcribe(chunk, CONTEXT, None)

    assert error.value.retryable is retryable
    assert FAKE_KEY not in str(error.value)
    assert FAKE_KEY not in repr(provider)


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout])
def test_failure_before_sending_is_retryable(chunk: Path, error_type: type[httpx.TransportError]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error_type("not sent", request=request)

    with pytest.raises(TranscriptionError) as error:
        _provider(handler).transcribe(chunk, CONTEXT, None)
    assert error.value.retryable is True


@pytest.mark.parametrize(
    "error_type", [httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError]
)
def test_failure_after_sending_is_not_retried_automatically(
    chunk: Path, error_type: type[httpx.TransportError]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        request.read()  # the upload body was sent before the failure
        raise error_type("outcome unknown", request=request)

    with pytest.raises(TranscriptionError) as error:
        _provider(handler).transcribe(chunk, CONTEXT, None)
    assert error.value.retryable is False
    assert "outcome unknown" in str(error.value)


def test_gpt_transcribe_gets_no_unverified_language_field_and_keeps_json(chunk: Path) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.read()
        return httpx.Response(200, json={"text": "了解です"})

    provider = OpenAITranscriptionProvider(
        api_key=FAKE_KEY,
        model="gpt-transcribe",
        base_url="https://transcription.invalid/v1",
        timeout_seconds=5,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = provider.transcribe(chunk, CONTEXT, "ja")

    assert b'name="language"' not in seen["body"]
    assert b'name="languages' not in seen["body"]
    assert b'name="response_format"\r\n\r\njson' in seen["body"]
    assert [s.text for s in result.segments] == ["了解です"]


def test_openai_provider_defaults_to_gpt_transcribe_and_requires_key(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, transcription_provider="openai", openai_model=None)
    assert build_provider(settings, {"OPENAI_API_KEY": FAKE_KEY}).model == "gpt-transcribe"

    settings = Settings(data_dir=tmp_path, transcription_provider="openai", openai_model="configured-transcribe-model")
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        build_provider(settings, {})

    with pytest.raises(ConfigError, match="AGENTCH_TRANSCRIPTION_PROVIDER"):
        build_provider(Settings(data_dir=tmp_path), {})


def test_retention_cannot_exceed_ten_days(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        Settings(data_dir=tmp_path, audio_retention_days=11)
    with pytest.raises(ConfigError):
        Settings.from_env({"AGENTCH_DATA_DIR": str(tmp_path), "AGENTCH_AUDIO_RETENTION_DAYS": "30"})
