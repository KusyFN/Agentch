"""Bounded, CPU-local speaker embedding of one explicitly selected short span (Issue #66, not wired in).

Nothing in the worker, API, MCP server, database, scheduler or diarizer calls this module; only the default-off
operator pilot (``agentch voice-reference-pilot``) builds its sherpa-onnx backend from a local model. It adds
no setting, default, download, persistence or enrollment. A caller (today: tests, and the library-only
:mod:`agentch.voice_reference_probe` through :func:`embed_wav_span`) passes

* an absolute path to a trusted, canonical 16 kHz mono int16 WAV (see :mod:`agentch.wav_span`),
* the source span ``[start_ms, end_ms)``, which must be 3-15 s long,
* :class:`~agentch.voice_match_preview.SpanQuality` flags that the caller has already established
  (speech duration, overlap, noise), and
* an :class:`EmbeddingBackend`: normally :class:`SherpaEmbeddingBackend` from
  :func:`build_sherpa_embedding_backend`, or a stand-in in tests.

What this module does and does not decide
-----------------------------------------
* It refuses spans the caller flagged as overlapped or noisy, or with less than
  :data:`~agentch.voice_match_preview.MIN_SPEECH_MS` of speech. It does **not** check that only one
  person speaks: energy says nothing about speaker count, so single-speaker cleanliness is the caller's
  responsibility, recorded in ``SpanQuality``.
* The only signal checks are guards against unusable audio: too little frame energy above
  :data:`SILENCE_DBFS` (silence or near-silence) and non-finite values after conversion.
* The returned :class:`SpanEmbedding` is an in-memory, ephemeral value. The vector is excluded from
  ``repr`` and equality and never appears in error messages. Nothing is logged.

Model assets (trust assumption)
-------------------------------
The embedding model is a single operator-provided ``.onnx`` file in a directory that only the operator
can write and that does not change while the process runs. Under that assumption the builder:

* requires an absolute path with no symlinked component, opens it with ``O_NOFOLLOW`` and requires a
  regular file of at most :data:`MAX_MODEL_BYTES`;
* hashes it from that open descriptor in bounded chunks and compares the SHA-256 with the expected
  digest, refusing a file that grows past its ``fstat`` size while hashing;
* after sherpa-onnx has loaded the model *by path*, checks that the path still names the same file
  (device, inode, size, mtime). This detects, but cannot fully prevent, a swap between hashing and
  loading by someone who can write the model directory; that is why the directory must be trusted.

sherpa-onnx (pinned 1.13.7, optional extra ``agentch[diarization]``) is imported only inside
:func:`build_sherpa_embedding_backend`, runs on CPU with one thread and never downloads anything.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

import numpy as np

from agentch.config import ConfigError
from agentch.voice_match_preview import (
    MAX_ABS_COMPONENT,
    MAX_DIMENSION,
    MIN_DIMENSION,
    MIN_SPEECH_MS,
    MIN_VECTOR_NORM,
    ExtractorSpec,
    QueryVoice,
    SpanQuality,
)
from agentch.audio import ms_to_sample
from agentch.wav_span import MAX_SPAN_MS, SAMPLE_RATE, WavSpan, WavSpanError, read_wav_span

MIN_SPAN_MS = MIN_SPEECH_MS  # 3 s: the preview never scores shorter spans either
FRAME_MS = 20
SILENCE_DBFS = -50.0  # frames quieter than this count as silence
MIN_ACTIVE_MS = 1_000  # at least this much non-silent audio, or the span is refused
MAX_MODEL_BYTES = 256 * 1024 * 1024
HASH_CHUNK_BYTES = 1024 * 1024
NUM_THREADS = 1
PROVIDER = "cpu"
DEFAULT_NAMESPACE = "agentch.voice.sherpa-onnx-1.13.7.v1"
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_INT16_SCALE = 32768.0


class VoiceEmbeddingError(ValueError):
    """The span, audio or embedding was refused. Messages never contain paths or feature values."""


class VoiceEmbeddingConfigError(ConfigError):
    """The model file or extractor could not be set up. Messages never contain paths."""


class EmbeddingBackend(Protocol):
    """Computes one embedding for a float32 16 kHz mono waveform in [-1, 1]."""

    @property
    def spec(self) -> ExtractorSpec: ...

    def embed(self, waveform: np.ndarray) -> object: ...


@dataclass(frozen=True, eq=False)
class SpanEmbedding:
    """Ephemeral feature of one source span. Not persisted; ``vector`` is read-only and hidden from repr."""

    extractor: ExtractorSpec
    span: SpanQuality
    start_ms: int
    end_ms: int
    vector: np.ndarray = field(repr=False)

    def to_query_voice(self, recording_id: str) -> QueryVoice:
        """Wraps the feature for :func:`agentch.voice_match_preview.preview_voice_match`."""
        return QueryVoice(recording_id=recording_id, extractor=self.extractor, span=self.span, vector=self.vector)


# --- span extraction ------------------------------------------------------------------------------


def _check_span_quality(span: object, span_ms: int) -> SpanQuality:
    if not isinstance(span, SpanQuality):
        raise VoiceEmbeddingError("span must be a SpanQuality")
    if isinstance(span.speech_ms, bool) or not isinstance(span.speech_ms, int):
        raise VoiceEmbeddingError("span.speech_ms must be an integer")
    if not isinstance(span.overlap, bool) or not isinstance(span.noisy, bool):
        raise VoiceEmbeddingError("span.overlap and span.noisy must be booleans")
    if span.overlap or span.noisy:
        raise VoiceEmbeddingError("span is flagged as overlapped or noisy; it is not embedded")
    if not MIN_SPEECH_MS <= span.speech_ms <= span_ms:
        raise VoiceEmbeddingError(f"span.speech_ms must be between {MIN_SPEECH_MS} and the span length")
    return span


def _check_signal(samples: np.ndarray) -> np.ndarray:
    """Converts to float32 in [-1, 1] and refuses silence and non-finite values."""
    waveform = samples.astype(np.float32) / np.float32(_INT16_SCALE)
    if not np.all(np.isfinite(waveform)):
        raise VoiceEmbeddingError("span audio contains non-finite values")
    frame = SAMPLE_RATE * FRAME_MS // 1000
    frames = waveform[: len(waveform) // frame * frame].reshape(-1, frame).astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    with np.errstate(divide="ignore"):
        levels = 20.0 * np.log10(rms)
    active_ms = int(np.count_nonzero(levels >= SILENCE_DBFS)) * FRAME_MS
    if active_ms < MIN_ACTIVE_MS:
        raise VoiceEmbeddingError("span audio is silent or nearly silent")
    return waveform


def _check_vector(raw: object, dimension: int) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.shape != (dimension,):
            raise VoiceEmbeddingError("embedding has the wrong shape")
        if raw.dtype.kind not in "iuf":
            raise VoiceEmbeddingError("embedding is not numeric")
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        if len(raw) != dimension:
            raise VoiceEmbeddingError("embedding has the wrong dimension")
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
               for v in raw):
            raise VoiceEmbeddingError("embedding is not numeric")
    else:
        raise VoiceEmbeddingError("embedding is not numeric")
    try:
        vector = np.array(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise VoiceEmbeddingError("embedding is not numeric") from None
    if vector.shape != (dimension,):
        raise VoiceEmbeddingError("embedding has the wrong shape")
    if not np.all(np.isfinite(vector)):
        raise VoiceEmbeddingError("embedding contains non-finite values")
    if float(np.max(np.abs(vector))) > MAX_ABS_COMPONENT:
        raise VoiceEmbeddingError("embedding components are out of range")
    if not float(np.linalg.norm(vector)) >= MIN_VECTOR_NORM:
        raise VoiceEmbeddingError("embedding is zero or near zero")
    vector.flags.writeable = False
    return vector


def require_backend_spec(backend: object) -> ExtractorSpec:
    """Returns the backend's ExtractorSpec, or raises :class:`VoiceEmbeddingError` if it is not valid."""
    spec = getattr(backend, "spec", None)
    if (
        not isinstance(spec, ExtractorSpec)
        or isinstance(spec.dimension, bool)
        or not isinstance(spec.dimension, int)
        or not MIN_DIMENSION <= spec.dimension <= MAX_DIMENSION
    ):
        raise VoiceEmbeddingError("backend must expose a valid ExtractorSpec")
    return spec


def _check_request(start_ms: object, end_ms: object, span: object, backend: object) -> tuple[SpanQuality, ExtractorSpec]:
    if isinstance(start_ms, bool) or isinstance(end_ms, bool) or not isinstance(start_ms, int) or not isinstance(end_ms, int):
        raise VoiceEmbeddingError("start_ms and end_ms must be integers")
    span_ms = end_ms - start_ms
    if not MIN_SPAN_MS <= span_ms <= MAX_SPAN_MS:
        raise VoiceEmbeddingError(f"span must be between {MIN_SPAN_MS} and {MAX_SPAN_MS} ms long")
    return _check_span_quality(span, span_ms), require_backend_spec(backend)


def extract_span_embedding(
    source: Path, start_ms: int, end_ms: int, span: SpanQuality, backend: EmbeddingBackend
) -> SpanEmbedding:
    """Embeds exactly ``[start_ms, end_ms)`` of ``source``; reads only that slice of the file.

    Raises :class:`VoiceEmbeddingError` for a refused span, file, signal or embedding. Has no side
    effects besides reading the file.
    """
    span, spec = _check_request(start_ms, end_ms, span, backend)
    try:
        pcm = read_wav_span(source, start_ms, end_ms)
    except WavSpanError as exc:
        # WavSpanError messages are path-free by contract.
        raise VoiceEmbeddingError(f"span audio refused: {exc}") from None
    return _embed_checked(pcm, start_ms, end_ms, spec, span, backend)


def embed_wav_span(pcm: WavSpan, start_ms: int, end_ms: int, span: SpanQuality, backend: EmbeddingBackend) -> SpanEmbedding:
    """Embeds a span the caller has already read (for example with
    :func:`agentch.wav_span.read_wav_span_from_descriptor`) under the same rules as
    :func:`extract_span_embedding`.

    ``start_ms``/``end_ms`` must be the offsets ``pcm`` was read with, so the length checks and the
    returned value describe exactly those samples. Raises :class:`VoiceEmbeddingError`.
    """
    span, spec = _check_request(start_ms, end_ms, span, backend)
    if not isinstance(pcm, WavSpan):
        raise VoiceEmbeddingError("pcm must be a WavSpan")
    if (pcm.start_sample, pcm.end_sample) != (ms_to_sample(start_ms, SAMPLE_RATE), ms_to_sample(end_ms, SAMPLE_RATE)):
        raise VoiceEmbeddingError("pcm was not read with these span offsets")
    if (
        not isinstance(pcm.samples, np.ndarray)
        or pcm.samples.dtype != np.dtype(np.int16)
        or pcm.samples.shape != (pcm.end_sample - pcm.start_sample,)
    ):
        raise VoiceEmbeddingError("pcm must contain exactly the declared 16-bit samples")
    return _embed_checked(pcm, start_ms, end_ms, spec, span, backend)


def _embed_checked(
    pcm: WavSpan, start_ms: int, end_ms: int, spec: ExtractorSpec, span: SpanQuality, backend: EmbeddingBackend
) -> SpanEmbedding:
    """Signal guard, backend call and vector validation for a span whose request was already checked."""
    waveform = _check_signal(pcm.samples)
    del pcm
    try:
        raw = backend.embed(waveform)
    except VoiceEmbeddingError:
        raise
    except Exception as exc:  # noqa: BLE001 - binding errors may echo paths: keep the type only
        raise VoiceEmbeddingError(f"embedding extraction failed ({type(exc).__name__})") from None
    vector = _check_vector(raw, spec.dimension)
    return SpanEmbedding(extractor=spec, span=span, start_ms=start_ms, end_ms=end_ms, vector=vector)


# --- sherpa-onnx backend --------------------------------------------------------------------------


@dataclass(frozen=True)
class _FileIdentity:
    device: int
    inode: int
    size: int
    mtime_ns: int

    @classmethod
    def of(cls, info: os.stat_result) -> _FileIdentity:
        return cls(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _hash_model_file(path: Path) -> tuple[str, _FileIdentity]:
    """Streams the SHA-256 of a regular, bounded, non-symlink model file from one descriptor."""
    if not isinstance(path, Path) or not path.is_absolute():
        raise VoiceEmbeddingConfigError("embedding model path must be an absolute pathlib.Path")
    if path.suffix.lower() != ".onnx":
        raise VoiceEmbeddingConfigError("embedding model must be an .onnx file")
    if os.path.realpath(path) != str(path):
        raise VoiceEmbeddingConfigError("embedding model path must not contain symlinks or '..' components")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        raise VoiceEmbeddingConfigError("embedding model could not be opened (missing, symlink or unreadable)") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise VoiceEmbeddingConfigError("embedding model is not a regular file")
        if not 0 < info.st_size <= MAX_MODEL_BYTES:
            raise VoiceEmbeddingConfigError(f"embedding model must be 1 byte to {MAX_MODEL_BYTES} bytes")
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as file:
        digest = hashlib.sha256()
        total = 0
        while chunk := file.read(HASH_CHUNK_BYTES):
            total += len(chunk)
            if total > info.st_size:
                raise VoiceEmbeddingConfigError("embedding model changed while it was hashed")
            digest.update(chunk)
    if total != info.st_size:
        raise VoiceEmbeddingConfigError("embedding model changed while it was hashed")
    return digest.hexdigest(), _FileIdentity.of(info)


def _import_sherpa_onnx() -> ModuleType:
    # Local import: the optional dependency and its pin check load only when a backend is built.
    from agentch.diarizer_sherpa import import_sherpa_onnx

    try:
        return import_sherpa_onnx()
    except ConfigError as exc:
        raise VoiceEmbeddingConfigError(f"speaker embedding extractor unavailable: {exc}") from None


class SherpaEmbeddingBackend:
    """Wraps a loaded ``sherpa_onnx.SpeakerEmbeddingExtractor``. Build it with the function below."""

    def __init__(self, engine: Any, spec: ExtractorSpec) -> None:
        self._engine = engine
        self._spec = spec

    @property
    def spec(self) -> ExtractorSpec:
        return self._spec

    def __repr__(self) -> str:
        return f"SherpaEmbeddingBackend(spec={self._spec!r})"

    def embed(self, waveform: np.ndarray) -> object:
        stream = self._engine.create_stream()
        stream.accept_waveform(sample_rate=SAMPLE_RATE, waveform=waveform)
        stream.input_finished()
        if not self._engine.is_ready(stream):
            raise VoiceEmbeddingError("embedding extractor did not accept the span (too short for the model)")
        return self._engine.compute(stream)


def build_sherpa_embedding_backend(
    model: Path, expected_sha256: str, *, namespace: str = DEFAULT_NAMESPACE, module: ModuleType | Any | None = None
) -> SherpaEmbeddingBackend:
    """Verifies and loads one local embedding model on CPU with one thread.

    ``expected_sha256`` is the lowercase hex digest the operator recorded for the model; it becomes the
    ``ExtractorSpec.fingerprint``, so vectors from another model file never compare as equal.
    ``module`` lets tests inject a stand-in for the ``sherpa_onnx`` package. Raises
    :class:`VoiceEmbeddingConfigError`.
    """
    if not isinstance(expected_sha256, str) or not _SHA256_HEX.fullmatch(expected_sha256):
        raise VoiceEmbeddingConfigError("expected_sha256 must be 64 lowercase hex characters")
    if not isinstance(namespace, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", namespace):
        raise VoiceEmbeddingConfigError("namespace must be 1-128 characters of [A-Za-z0-9_.:-]")
    actual, identity = _hash_model_file(model)
    if not hmac.compare_digest(actual, expected_sha256):
        raise VoiceEmbeddingConfigError("embedding model SHA-256 does not match the expected digest")

    sherpa = module if module is not None else _import_sherpa_onnx()
    try:
        config = sherpa.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=NUM_THREADS, provider=PROVIDER)
        valid = bool(config.validate())
    except Exception as exc:  # noqa: BLE001 - binding errors may echo paths
        raise VoiceEmbeddingConfigError(f"embedding extractor configuration was rejected ({type(exc).__name__})") from None
    if not valid:
        raise VoiceEmbeddingConfigError("embedding extractor configuration is invalid")
    try:
        engine = sherpa.SpeakerEmbeddingExtractor(config)
    except Exception as exc:  # noqa: BLE001
        raise VoiceEmbeddingConfigError(f"embedding model could not be loaded ({type(exc).__name__})") from None

    try:
        after = _FileIdentity.of(os.stat(model, follow_symlinks=False))
    except OSError:
        after = None
    if after != identity:
        raise VoiceEmbeddingConfigError("embedding model file changed between hashing and loading")

    dimension = getattr(engine, "dim", None)
    if isinstance(dimension, bool) or not isinstance(dimension, int) or not MIN_DIMENSION <= dimension <= MAX_DIMENSION:
        raise VoiceEmbeddingConfigError(f"embedding dimension must be an integer in [{MIN_DIMENSION}, {MAX_DIMENSION}]")
    spec = ExtractorSpec(namespace=namespace, fingerprint=expected_sha256, dimension=dimension)
    return SherpaEmbeddingBackend(engine, spec)
