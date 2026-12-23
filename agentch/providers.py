"""Transcription providers.

A provider transcribes one speech-only chunk and returns segments with times
relative to that chunk. The worker maps them back to the original timeline.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from agentch.config import OPENAI_DIARIZE_MODEL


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
    # Chunk-local anonymous speaker: 1, 2, ... in order of first appearance within THIS chunk's provider
    # response, or None when the provider did not diarize. Ordinal 1 of one chunk and ordinal 1 of another
    # chunk (or recording) are unrelated; the value is never a name, identity or recording-level label.
    chunk_speaker: int | None = None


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
# The diarizing model's language field was not re-verified for this slice either.
# Remove a prefix here only after the request shape is confirmed.
_LANGUAGE_HINT_UNVERIFIED_MODEL_PREFIXES = ("gpt-transcribe", OPENAI_DIARIZE_MODEL)

# Documented upload limit of the transcription endpoint. Checked before sending in the diarized mode,
# so an oversized chunk fails without being uploaded or billed.
OPENAI_MAX_UPLOAD_BYTES = 25_000_000
# Bounds on one diarized_json response. More segments or speakers than this for one chunk (at most
# OPENAI_DIARIZE_MAX_CHUNK_MS long) means a malformed response, not a real conversation.
MAX_DIARIZED_SEGMENTS_PER_CHUNK = 2000
MAX_CHUNK_SPEAKERS = 26
# Provider times are seconds as floats; a segment may end slightly after the chunk (frame rounding).
DIARIZED_END_TOLERANCE_MS = 500
# Segments may touch or overlap by this much from rounding alone. A larger overlap is real overlapping
# speech: it is kept, but unattributed. A segment that starts before the previous one is rejected.
DIARIZED_OVERLAP_TOLERANCE_MS = 20
# Any provider time beyond this cannot belong to a chunk (at most OPENAI_DIARIZE_MAX_CHUNK_MS long); the
# bound is checked before arithmetic so huge numbers cannot overflow.
_MAX_PROVIDER_SECONDS = 24 * 60 * 60
# The reported audio duration must match the chunk sent, within this tolerance, or every time in
# the response is untrustworthy.
DIARIZED_DURATION_TOLERANCE_MS = 1000
# Provider speaker labels are only grouping keys within one response ("A", "B", ...). They are
# validated and then replaced by ordinals; the raw label is never stored or shown.
_PROVIDER_SPEAKER_LABEL = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


MAX_KEYWORDS = 32
MAX_KEYWORD_CHARS = 80
MAX_KEYWORDS_BYTES = 4096


def validate_keywords(terms: tuple[str, ...]) -> tuple[str, ...]:
    """Validate literal, operator-selected vocabulary without exposing it in errors."""
    if not isinstance(terms, tuple):
        raise ValueError("transcription keywords must be a tuple")
    if len(terms) > MAX_KEYWORDS:
        raise ValueError("too many transcription keywords")
    clean: list[str] = []
    for term in terms:
        if not isinstance(term, str) or not term or term != term.strip() or len(term) > MAX_KEYWORD_CHARS:
            raise ValueError("invalid transcription keyword")
        if any(c in "<>" or unicodedata.category(c).startswith("C") or c in "\u2028\u2029" for c in term):
            raise ValueError("invalid transcription keyword")
        if term not in clean:
            clean.append(term)
    if len("\n".join(clean).encode("utf-8")) > MAX_KEYWORDS_BYTES:
        raise ValueError("transcription keywords exceed byte limit")
    return tuple(clean)


def sends_language_hint(model: str) -> bool:
    return not model.startswith(_LANGUAGE_HINT_UNVERIFIED_MODEL_PREFIXES)


class OpenAITranscriptionProvider:
    """Calls an OpenAI-compatible POST {base_url}/audio/transcriptions endpoint.

    Default mode (every model except the exact OPENAI_DIARIZE_MODEL): response_format=json; only
    `text` (and `usage` when present) is read, so one segment covers the whole chunk.

    Diarized mode (model == OPENAI_DIARIZE_MODEL, opt-in): the same single request per chunk with
    response_format=diarized_json and chunking_strategy=auto. The response is validated strictly
    (parse_diarized_response) and each segment carries a chunk-local speaker ordinal. Nothing but the
    chunk audio and these form fields is sent: no known-speaker names or reference clips.

    Both modes share the retry classification below. Error messages from the provider are never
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
        keywords: tuple[str, ...] = (),
    ) -> None:
        if not api_key:
            raise ValueError("api_key must not be empty")
        if not model:
            raise ValueError("model must not be empty")
        if model != OPENAI_DIARIZE_MODEL and model.startswith(OPENAI_DIARIZE_MODEL):
            raise ValueError(f"only the exact model {OPENAI_DIARIZE_MODEL!r} is supported for diarized output")
        self._keywords = validate_keywords(keywords)
        if self._keywords and model != "gpt-transcribe":
            raise ValueError("transcription keywords require gpt-transcribe")
        self._api_key = api_key
        self.model = model
        # Read by the worker: a provider that returns chunk-local speakers excludes a local diarizer.
        self.produces_chunk_speakers = model == OPENAI_DIARIZE_MODEL
        self._endpoint = base_url.rstrip("/") + "/audio/transcriptions"
        self._client = http_client or httpx.Client(timeout=httpx.Timeout(timeout_seconds))

    def __repr__(self) -> str:
        return f"OpenAITranscriptionProvider(model={self.model!r}, endpoint={self._endpoint!r})"

    def transcribe(self, audio_path: Path, context: ChunkContext, language: str | None) -> TranscriptionResult:
        if self.produces_chunk_speakers:
            return self._transcribe_diarized(audio_path, context)
        form: dict[str, str | list[str]] = {"model": self.model, "response_format": "json"}
        if self._keywords:
            form["keywords[]"] = list(self._keywords)
        if language and sends_language_hint(self.model):
            form["language"] = language
        body = self._post(audio_path, form)
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str):
            raise TranscriptionError("provider response has no 'text' string", retryable=False)
        input_tokens, output_tokens = _usage_tokens(body.get("usage"))
        segments = (TranscriptSegment(0, context.duration_ms, text),) if text.strip() else ()
        return TranscriptionResult(segments=segments, input_tokens=input_tokens, output_tokens=output_tokens)

    def _transcribe_diarized(self, audio_path: Path, context: ChunkContext) -> TranscriptionResult:
        try:
            size = audio_path.stat().st_size
        except OSError as exc:
            raise TranscriptionError("chunk audio file is unreadable; nothing was sent", retryable=False) from exc
        if size > OPENAI_MAX_UPLOAD_BYTES:
            raise TranscriptionError(
                f"chunk is {size} bytes, above the {OPENAI_MAX_UPLOAD_BYTES}-byte upload limit; nothing was sent",
                retryable=False,
            )
        # No language hint (unverified field) and no known_speaker_* fields: no names or voice references leave.
        form = {"model": self.model, "response_format": "diarized_json", "chunking_strategy": "auto"}
        body = self._post(audio_path, form)
        segments = parse_diarized_response(body, context.duration_ms)
        input_tokens, output_tokens = _usage_tokens(body.get("usage"))
        return TranscriptionResult(segments=segments, input_tokens=input_tokens, output_tokens=output_tokens)

    def _post(self, audio_path: Path, form: dict[str, str | list[str]]) -> Any:
        """Sends one request and returns the decoded JSON body; classifies every failure for retry."""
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
            return response.json()
        except ValueError as exc:
            raise TranscriptionError("provider returned a non-JSON body", retryable=False) from exc


def _malformed(reason: str) -> TranscriptionError:
    # The request was processed (and may be billed), so a malformed answer is never retried automatically.
    return TranscriptionError(f"provider diarized response is malformed ({reason})", retryable=False)


def _seconds_to_ms(value: Any, field_name: str) -> int:
    """Seconds -> ms. The range is checked by comparison BEFORE any arithmetic or float conversion, so a
    huge integer (math.isfinite would raise OverflowError) or a huge float (value * 1000 -> inf) is
    rejected as malformed instead of crashing the worker."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _malformed(f"{field_name} is not a number")
    if isinstance(value, float) and math.isnan(value):
        raise _malformed(f"{field_name} is not a finite number")
    if not 0 <= value <= _MAX_PROVIDER_SECONDS:
        raise _malformed(f"{field_name} is negative, infinite or far outside the chunk")
    return round(value * 1000)


def parse_diarized_response(body: Any, duration_ms: int) -> tuple[TranscriptSegment, ...]:
    """Validates a diarized_json body for one chunk of `duration_ms` and returns chunk-relative segments.

    The whole response is rejected (non-retryable TranscriptionError) rather than partially used when:
    a time is not a number, negative, non-finite or far out of range; a span is reversed; speech text
    has a zero-length span; a segment starts outside the chunk or ends well after it; a segment starts
    before the previous one (out of order); a speaker label is not a short plain token; segment or
    speaker counts exceed their bounds; a reported duration does not match the chunk; or `text` and the
    segments disagree about whether anything was said (a silent chunk is empty text and no speech).

    Overlapping speech (a segment starting before the previous one ended, beyond rounding) keeps its
    text and times but BOTH overlapping segments lose their speaker: overlap is stored unattributed
    rather than guessed. Segments with blank text are dropped after validation. Speaker labels become
    ordinals 1, 2, ... by first appearance among attributed segments of this response, so nothing
    provider-chosen is stored and nothing is comparable across chunks.
    """
    if not isinstance(body, dict):
        raise _malformed("body is not an object")
    text = body.get("text")
    if not isinstance(text, str):
        raise _malformed("no 'text' string")
    raw_segments = body.get("segments")
    if not isinstance(raw_segments, list):
        raise _malformed("no 'segments' list")
    if len(raw_segments) > MAX_DIARIZED_SEGMENTS_PER_CHUNK:
        raise _malformed(f"more than {MAX_DIARIZED_SEGMENTS_PER_CHUNK} segments")
    if "duration" in body:
        reported_ms = _seconds_to_ms(body["duration"], "duration")
        if reported_ms < 0 or abs(reported_ms - duration_ms) > DIARIZED_DURATION_TOLERANCE_MS:
            raise _malformed("reported duration does not match the chunk")

    # Pass 1: validate every segment and decide attribution. Entries: [start, end, text, label, attributed].
    entries: list[list[Any]] = []
    previous_start_ms = 0
    latest_end_ms = 0  # furthest end so far; an overlap may reach back past the immediately previous segment
    latest_end_index: int | None = None
    for raw in raw_segments:
        if not isinstance(raw, dict):
            raise _malformed("segment is not an object")
        start_ms = _seconds_to_ms(raw.get("start"), "segment start")
        end_ms = _seconds_to_ms(raw.get("end"), "segment end")
        segment_text = raw.get("text")
        label = raw.get("speaker")
        if not isinstance(segment_text, str):
            raise _malformed("segment text is not a string")
        if not isinstance(label, str) or not _PROVIDER_SPEAKER_LABEL.fullmatch(label):
            raise _malformed("segment speaker label is missing or not a short plain token")
        if end_ms < start_ms:
            raise _malformed("segment ends before it starts")
        has_speech = bool(segment_text.strip())
        if has_speech and end_ms == start_ms:
            raise _malformed("speech segment has zero duration")
        if start_ms >= duration_ms or end_ms > duration_ms + DIARIZED_END_TOLERANCE_MS:
            raise _malformed("segment lies outside the chunk")
        if start_ms < previous_start_ms:
            raise _malformed("segments are out of order")
        end_ms = min(end_ms, duration_ms)  # absorb frame rounding at the chunk end
        entry = [start_ms, end_ms, segment_text, label, has_speech]
        if has_speech and latest_end_index is not None and start_ms < latest_end_ms - DIARIZED_OVERLAP_TOLERANCE_MS:
            # Overlapping speech: who said which words in the overlap is unclear, so neither side is labeled.
            entry[4] = False
            entries[latest_end_index][4] = False
        entries.append(entry)
        previous_start_ms = start_ms
        if has_speech and end_ms >= latest_end_ms:
            latest_end_ms, latest_end_index = end_ms, len(entries) - 1

    # Pass 2: drop blank segments and number the attributed speakers by first appearance.
    segments: list[TranscriptSegment] = []
    ordinal_by_label: dict[str, int] = {}
    for start_ms, end_ms, segment_text, label, attributed in entries:
        if not segment_text.strip():
            continue
        ordinal: int | None = None
        if attributed:
            if label not in ordinal_by_label:
                if len(ordinal_by_label) >= MAX_CHUNK_SPEAKERS:
                    raise _malformed(f"more than {MAX_CHUNK_SPEAKERS} speakers in one chunk")
                ordinal_by_label[label] = len(ordinal_by_label) + 1
            ordinal = ordinal_by_label[label]
        segments.append(TranscriptSegment(start_ms, end_ms, segment_text, chunk_speaker=ordinal))
    if bool(segments) != bool(text.strip()):
        raise _malformed("'text' and the speech segments disagree about whether anything was said")
    return tuple(segments)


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
