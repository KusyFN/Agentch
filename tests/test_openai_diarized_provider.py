"""Opt-in diarized OpenAI mode: request shape, strict response validation and config gates.

Mocked transport only: no network, no real key, synthetic WAV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import standard_wav

from agentch.config import OPENAI_DIARIZE_MODEL, ConfigError, Settings, VadSettings
from agentch.providers import (
    OPENAI_MAX_UPLOAD_BYTES,
    ChunkContext,
    OpenAITranscriptionProvider,
    TranscriptionError,
    parse_diarized_response,
)

FAKE_KEY = "sk-test-not-a-real-key"
CHUNK_MS = 1800
CONTEXT = ChunkContext(recording_id="rec_" + "0" * 32, chunk_index=0, duration_ms=CHUNK_MS)


def _provider(handler, model: str = OPENAI_DIARIZE_MODEL) -> OpenAITranscriptionProvider:
    return OpenAITranscriptionProvider(
        api_key=FAKE_KEY, model=model, base_url="https://transcription.invalid/v1", timeout_seconds=5,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _seg(start: Any, end: Any, text: str = "はい", speaker: Any = "A") -> dict[str, Any]:
    return {"type": "transcript.text.segment", "id": "seg_x", "start": start, "end": end, "text": text,
            "speaker": speaker}


def _body(*segments: dict[str, Any], text: str | None = None, **extra: Any) -> dict[str, Any]:
    joined = " ".join(s["text"] for s in segments if isinstance(s, dict) and isinstance(s.get("text"), str))
    return {"text": joined if text is None else text, "segments": list(segments), **extra}


@pytest.fixture
def chunk(tmp_path: Path) -> Path:
    path = tmp_path / "0000.wav"
    path.write_bytes(standard_wav())
    return path


def test_diarized_request_uses_one_call_with_diarized_json_and_auto_chunking(chunk: Path) -> None:
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.read())
        return httpx.Response(200, json=_body(_seg(0.0, 0.8, "今日は"), _seg(0.9, 1.7, "了解", "B"),
                                              duration=1.8, usage={"input_tokens": 5, "output_tokens": 2}))

    result = _provider(handler).transcribe(chunk, CONTEXT, "ja")

    (body,) = seen
    assert b'name="response_format"\r\n\r\ndiarized_json' in body
    assert b'name="chunking_strategy"\r\n\r\nauto' in body
    # No unverified language field and nothing that could identify people.
    assert b'name="language"' not in body
    assert b"known_speaker" not in body
    assert [(s.start_ms, s.end_ms, s.text, s.chunk_speaker) for s in result.segments] == [
        (0, 800, "今日は", 1), (900, 1700, "了解", 2),
    ]
    assert (result.input_tokens, result.output_tokens) == (5, 2)


def test_label_a_in_two_requests_is_only_chunk_local() -> None:
    first = parse_diarized_response(_body(_seg(0.0, 0.5, "x", "B"), _seg(0.6, 1.0, "y", "A")), CHUNK_MS)
    second = parse_diarized_response(_body(_seg(0.0, 0.5, "z", "A")), CHUNK_MS)
    # Ordinals follow first appearance per response; the raw label "A" is never carried over.
    assert [s.chunk_speaker for s in first] == [1, 2]
    assert [s.chunk_speaker for s in second] == [1]


def test_silent_chunk_is_valid_and_blank_segments_are_dropped() -> None:
    assert parse_diarized_response({"text": "", "segments": []}, CHUNK_MS) == ()
    assert parse_diarized_response({"text": " ", "segments": [_seg(0.0, 0.0, " ")]}, CHUNK_MS) == ()


def test_overlapping_speech_is_kept_but_unattributed() -> None:
    segments = parse_diarized_response(
        _body(_seg(0.0, 1.0, "前半", "A"), _seg(0.5, 1.2, "かぶり", "B"), _seg(1.3, 1.7, "後半", "B")), CHUNK_MS
    )
    assert [(s.start_ms, s.end_ms, s.chunk_speaker) for s in segments] == [(0, 1000, None), (500, 1200, None),
                                                                           (1300, 1700, 1)]


def test_rounding_touch_is_not_overlap() -> None:
    segments = parse_diarized_response(_body(_seg(0.0, 0.81, "a", "A"), _seg(0.8, 1.2, "b", "B")), CHUNK_MS)
    assert [s.chunk_speaker for s in segments] == [1, 2]


@pytest.mark.parametrize(
    "segments",
    [
        [_seg(-0.1, 0.5)],  # negative
        [_seg(0.5, 0.4)],  # reversed
        [_seg(0.5, 0.5, "speech")],  # zero-duration speech
        [_seg(0.5, 1.0), _seg(0.2, 0.4)],  # backwards in time
        [_seg(1.9, 2.0)],  # starts after the chunk
        [_seg(0.0, 2.5)],  # ends well after the chunk
        [_seg(float("nan"), 0.5)],
        [_seg(0.0, float("inf"))],
        [_seg(0.0, 1e308)],
        [_seg(0.0, 10**400)],  # huge integer: must not raise OverflowError
        [_seg("0.0", 0.5)],
        [_seg(True, 0.5)],
        [_seg(0.0, None)],
    ],
)
def test_invalid_timestamps_reject_the_whole_response(segments: list[dict[str, Any]]) -> None:
    with pytest.raises(TranscriptionError) as error:
        parse_diarized_response(_body(*segments, text="x"), CHUNK_MS)
    assert error.value.retryable is False


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"segments": []},  # no text
        {"text": "x"},  # no segments
        {"text": "x", "segments": {}},
        {"text": "x", "segments": ["not an object"]},
        _body(_seg(0.0, 0.5, "x", "Speaker One")),  # label is not a short plain token
        _body(_seg(0.0, 0.5, "x", "")),
        _body(_seg(0.0, 0.5, "x", 1)),
        _body(_seg(0.0, 0.5, "x", None)),
        _body(_seg(0.0, 0.5, 7)),  # segment text not a string
        {"text": "said something", "segments": []},  # text without segments
        {"text": "", "segments": [_seg(0.0, 0.5, "x")]},  # segments without text
        _body(_seg(0.0, 0.5, "x"), duration=60.0),  # reported duration does not match the chunk
        _body(_seg(0.0, 0.5, "x"), duration=10**400),
        {"text": "x", "segments": [_seg(0.0, 0.001 * (i + 1), "x") for i in range(2001)]},  # too many segments
        _body(*[_seg(i * 0.05, i * 0.05 + 0.04, "x", f"S{i}") for i in range(27)]),  # too many speakers
    ],
)
def test_malformed_responses_are_rejected_without_retry(body: Any) -> None:
    with pytest.raises(TranscriptionError) as error:
        parse_diarized_response(body, CHUNK_MS)
    assert error.value.retryable is False


@pytest.mark.parametrize(("status", "retryable"), [(503, True), (429, True), (500, False), (400, False)])
def test_diarized_mode_keeps_existing_retry_classification(chunk: Path, status: int, retryable: bool) -> None:
    provider = _provider(lambda request: httpx.Response(status, json={"error": {"code": "x", "message": FAKE_KEY}}))
    with pytest.raises(TranscriptionError) as error:
        provider.transcribe(chunk, CONTEXT, None)
    assert error.value.retryable is retryable
    assert FAKE_KEY not in str(error.value)


def test_oversized_chunk_is_refused_before_sending(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    path = tmp_path / "big.wav"
    with path.open("wb") as handle:
        handle.truncate(OPENAI_MAX_UPLOAD_BYTES + 1)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"text": "", "segments": []})

    with pytest.raises(TranscriptionError, match="nothing was sent") as error:
        _provider(handler).transcribe(path, CONTEXT, None)
    assert error.value.retryable is False and calls == []


def test_default_model_request_is_unchanged(chunk: Path) -> None:
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.read())
        return httpx.Response(200, json={"text": "了解です"})

    provider = _provider(handler, model="gpt-transcribe")
    result = provider.transcribe(chunk, CONTEXT, "ja")
    assert provider.produces_chunk_speakers is False
    assert b'name="response_format"\r\n\r\njson' in seen[0] and b"chunking_strategy" not in seen[0]
    assert [(s.start_ms, s.end_ms, s.chunk_speaker) for s in result.segments] == [(0, CHUNK_MS, None)]


def test_config_gates(tmp_path: Path) -> None:
    def make(**kwargs: Any) -> Settings:
        return Settings(data_dir=tmp_path, **kwargs)

    assert make(transcription_provider="openai", openai_model=OPENAI_DIARIZE_MODEL).openai_diarize_mode
    assert not make(transcription_provider="openai").openai_diarize_mode
    with pytest.raises(ConfigError, match="exactly"):
        make(transcription_provider="openai", openai_model=OPENAI_DIARIZE_MODEL + "-2025-10-15")
    with pytest.raises(ConfigError, match="AGENTCH_TRANSCRIPTION_PROVIDER=openai"):
        make(transcription_provider="fake", openai_model=OPENAI_DIARIZE_MODEL)
    with pytest.raises(ConfigError, match="local diarizer"):
        make(transcription_provider="openai", openai_model=OPENAI_DIARIZE_MODEL, diarizer="sherpa-onnx",
             diarizer_segmentation_model=tmp_path / "s.onnx", diarizer_embedding_model=tmp_path / "e.onnx")
    with pytest.raises(ConfigError, match="AGENTCH_VAD_MAX_CHUNK_MS"):
        make(transcription_provider="openai", openai_model=OPENAI_DIARIZE_MODEL, vad=VadSettings(max_chunk_ms=700_000))
    with pytest.raises(ValueError, match="exact model"):
        _provider(lambda request: httpx.Response(200), model=OPENAI_DIARIZE_MODEL + "-x")
