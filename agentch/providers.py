"""Transcription providers.

A provider transcribes one speech-only chunk and returns segments with times
relative to that chunk. The worker maps them back to the original timeline.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx


@dataclass(frozen=True)
class ChunkContext:
    recording_id: str
    chunk_index: int
    duration_ms: int


@dataclass(frozen=True)
class TranscriptSegment:
    start_ms: int  # relative to the chunk
    end_ms: int
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    segments: tuple[TranscriptSegment, ...]
    input_tokens: int | None = None
    output_tokens: int | None = None


class TranscriptionError(Exception):
    """A provider call failed. retryable=True means the same request may succeed later."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class TranscriptionProvider(Protocol):
    name: str
    model: str

    def transcribe(self, audio_path: Path, context: ChunkContext, language: str | None) -> TranscriptionResult: ...


FakeScript = Callable[[ChunkContext], TranscriptionResult]


def _default_fake_script(context: ChunkContext) -> TranscriptionResult:
    text = f"（合成テキスト）チャンク{context.chunk_index}"
    return TranscriptionResult(segments=(TranscriptSegment(0, context.duration_ms, text),))


@dataclass
class FakeTranscriptionProvider:
    """Deterministic offline provider. Never calls the network.

    Tests pass a script to control text and failures; calls are recorded so
    tests can assert that completed chunks are not transcribed (billed) twice.
    """

    script: FakeScript = _default_fake_script
    name: str = "fake"
    model: str = "fake-transcriber-v1"
    calls: list[ChunkContext] = field(default_factory=list)

    def transcribe(self, audio_path: Path, context: ChunkContext, language: str | None) -> TranscriptionResult:
        if not audio_path.is_file():
            raise TranscriptionError("chunk audio file is missing", retryable=False)
        self.calls.append(context)
        return self.script(context)


_SAFE_ERROR_CODE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
_PERMANENT_RATE_LIMIT_CODES = frozenset({"insufficient_quota", "billing_hard_limit_reached"})
# Statuses that explicitly say the request was not processed and may be resent.
# Other 5xx (500, 502, 504, ...) may arrive after the audio was processed and
# billed, so they are treated like an uncertain outcome.
_RETRYABLE_REJECTION_STATUSES = frozenset({408, 503})
# Failures raised before any request bytes were sent; resending cannot double-bill.
_PRE_SEND_TRANSPORT_ERRORS: tuple[type[httpx.TransportError], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
)
# Models whose language-hint field is not verified against official documentation.
# gpt-transcribe documents a plural `languages` array, not the legacy singular
# `language`, and its multipart encoding is unverified, so no hint is sent.
# Remove a prefix here only after the request shape is confirmed.
_LANGUAGE_HINT_UNVERIFIED_MODEL_PREFIXES = ("gpt-transcribe",)


def sends_language_hint(model: str) -> bool:
    return not model.startswith(_LANGUAGE_HINT_UNVERIFIED_MODEL_PREFIXES)


class OpenAITranscriptionProvider:
    """Calls an OpenAI-compatible POST {base_url}/audio/transcriptions endpoint.

    Only `text` (and `usage` when present) is read from the JSON response, so
    segments cover the whole chunk. Error messages from the provider are never
    copied into logs or job errors because they can echo parts of the API key.
    """

    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        timeout_seconds: float,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must not be empty")
        if not model:
            raise ValueError("model must not be empty")
        self._api_key = api_key
        self.model = model
        self._endpoint = base_url.rstrip("/") + "/audio/transcriptions"
        self._client = http_client or httpx.Client(timeout=httpx.Timeout(timeout_seconds))

    def __repr__(self) -> str:
        return f"OpenAITranscriptionProvider(model={self.model!r}, endpoint={self._endpoint!r})"

    def transcribe(self, audio_path: Path, context: ChunkContext, language: str | None) -> TranscriptionResult:
        form = {"model": self.model, "response_format": "json"}
        if language and sends_language_hint(self.model):
            form["language"] = language
        try:
            with audio_path.open("rb") as audio:
                response = self._client.post(
                    self._endpoint,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    data=form,
                    files={"file": (audio_path.name, audio, "audio/wav")},
                )
        except _PRE_SEND_TRANSPORT_ERRORS as exc:
            raise TranscriptionError(
                f"transcription request was not sent ({type(exc).__name__})", retryable=True
            ) from exc
        except httpx.TransportError as exc:
            # Write/read timeouts, dropped connections and protocol errors happen after
            # some or all of the upload was sent: the provider may have billed it.
            raise TranscriptionError(
                f"transcription outcome unknown after sending ({type(exc).__name__}); "
                "not retried automatically, requeue manually if appropriate",
                retryable=False,
            ) from exc

        status = response.status_code
        if status >= 400:
            code = _error_code(response)
            retryable = (
                status == 429 and code not in _PERMANENT_RATE_LIMIT_CODES
            ) or status in _RETRYABLE_REJECTION_STATUSES
            raise TranscriptionError(f"provider returned HTTP {status} ({code})", retryable=retryable)
        try:
            body = response.json()
        except ValueError as exc:
            raise TranscriptionError("provider returned a non-JSON body", retryable=False) from exc
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str):
            raise TranscriptionError("provider response has no 'text' string", retryable=False)
        input_tokens, output_tokens = _usage_tokens(body.get("usage"))
        segments = (TranscriptSegment(0, context.duration_ms, text),) if text.strip() else ()
        return TranscriptionResult(segments=segments, input_tokens=input_tokens, output_tokens=output_tokens)


def _error_code(response: httpx.Response) -> str:
    try:
        error = response.json().get("error", {})
        candidate = error.get("code") or error.get("type")
    except (ValueError, AttributeError):
        return "unknown"
    if isinstance(candidate, str) and _SAFE_ERROR_CODE.match(candidate):
        return candidate
    return "unknown"


def _usage_tokens(usage: Any) -> tuple[int | None, int | None]:
    if not isinstance(usage, dict):
        return None, None
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    return (
        input_tokens if isinstance(input_tokens, int) else None,
        output_tokens if isinstance(output_tokens, int) else None,
    )
