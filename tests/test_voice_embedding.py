"""Synthetic tests for bounded span reading (agentch/wav_span.py) and span embedding (agentch/voice_embedding.py).

All audio is generated tones and noise; the "model" is a few random bytes and sherpa-onnx is replaced by a
fake module. No real recording, person, model, network or native library is used, so passing these tests
says nothing about embedding quality.
"""

from __future__ import annotations

import hashlib
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import agentch.wav_span as wav_span_module
from agentch.voice_embedding import (
    MAX_MODEL_BYTES,
    SpanEmbedding,
    VoiceEmbeddingConfigError,
    VoiceEmbeddingError,
    build_sherpa_embedding_backend,
    extract_span_embedding,
)
from agentch.voice_match_preview import ExtractorSpec, SpanQuality, preview_voice_match
from agentch.wav_span import MAX_SPAN_MS, WavSpanError, read_wav_span

RATE = 16_000
DIM = 8
CLEAN = SpanQuality(speech_ms=3_000, overlap=False, noisy=False)
SPEC = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ab" * 32, dimension=DIM)


# --- fixtures ---------------------------------------------------------------------------------------


def tone(seconds: float, *, amplitude: float = 0.3, seed: int = 0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    noise = np.random.default_rng(seed).normal(0.0, 0.01, t.size)
    return np.clip((amplitude * np.sin(2 * np.pi * 220 * t) + noise) * 32767, -32768, 32767).astype(np.int16)


def write_wav(path: Path, samples: np.ndarray, *, rate: int = RATE, channels: int = 1, width: int = 2) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    return path


def raw_wav(path: Path, fmt_body: bytes, data: bytes, *, declared_data: int | None = None, riff: bytes = b"RIFF") -> Path:
    size = len(data) if declared_data is None else declared_data
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body + b"data" + struct.pack("<I", size) + data
    path.write_bytes(riff + struct.pack("<I", len(body) - len(data) + size) + body)
    return path


def pcm_fmt(*, tag: int = 1, channels: int = 1, rate: int = RATE, bits: int = 16) -> bytes:
    align = channels * bits // 8
    return struct.pack("<HHIIHH", tag, channels, rate, rate * align, align, bits)


class DummyBackend:
    """Returns a deterministic vector derived from the waveform, or a configured raw output."""

    def __init__(self, output: object = None, error: Exception | None = None) -> None:
        self.spec = SPEC
        self.output = output
        self.error = error
        self.seen: list[np.ndarray] = []

    def embed(self, waveform: np.ndarray) -> object:
        self.seen.append(waveform)
        if self.error is not None:
            raise self.error
        if self.output is not None:
            return self.output
        return [float(np.mean(np.abs(waveform))) + i for i in range(DIM)]


# --- reading one span -------------------------------------------------------------------------------


def test_reads_exact_span_from_canonical_wav(tmp_path: Path) -> None:
    samples = tone(6)
    path = write_wav(tmp_path / "a.wav", samples)
    span = read_wav_span(path, 1_000, 4_500)
    assert (span.start_sample, span.end_sample, span.source_samples) == (16_000, 72_000, samples.size)
    assert np.array_equal(span.samples, samples[16_000:72_000])
    assert not span.samples.flags.writeable
    assert span.duration_ms == 3_500


def test_sparse_long_wav_reads_only_the_span_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hour_samples = 3600 * RATE
    path = tmp_path / "long.wav"
    raw_wav(path, pcm_fmt(), b"", declared_data=hour_samples * 2)
    header = path.stat().st_size
    start_ms = 1_800_000
    speech = tone(15)
    with open(path, "r+b") as handle:
        handle.truncate(header + hour_samples * 2)  # sparse: never materialized
        handle.seek(header + start_ms * RATE // 1000 * 2)
        handle.write(speech.tobytes())

    read_sizes: list[int] = []
    real_fdopen = os.fdopen

    class CountingReader:
        def __init__(self, inner) -> None:
            self.inner = inner

        def read(self, size: int = -1) -> bytes:
            data = self.inner.read(size)
            read_sizes.append(len(data))
            return data

        def __getattr__(self, name: str):
            return getattr(self.inner, name)

        def __enter__(self) -> CountingReader:
            return self

        def __exit__(self, *exc_info: object) -> None:
            self.inner.close()

    def counting_fdopen(fd: int, *args: object, **kwargs: object) -> CountingReader:
        return CountingReader(real_fdopen(fd, *args, **kwargs))

    monkeypatch.setattr(wav_span_module.os, "fdopen", counting_fdopen)
    for length_ms in (3_000, MAX_SPAN_MS):
        read_sizes.clear()
        span = read_wav_span(path, start_ms, start_ms + length_ms)
        assert np.array_equal(span.samples, speech[: length_ms * RATE // 1000])
        assert span.source_samples == hour_samples
        assert sum(read_sizes) <= 64 + length_ms * RATE // 1000 * 2


def test_span_outside_recording_or_malformed_bounds_is_refused(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "a.wav", tone(5))
    for start, end in ((4_000, 6_000), (0, MAX_SPAN_MS + 1), (2_000, 2_000), (3_000, 1_000), (-1, 1_000)):
        with pytest.raises(WavSpanError):
            read_wav_span(path, start, end)
    for start, end in ((True, 1_000), (0, 1_000.0), ("0", 1_000)):
        with pytest.raises(WavSpanError):
            read_wav_span(path, start, end)  # type: ignore[arg-type]
    with pytest.raises(WavSpanError):
        read_wav_span(Path("relative.wav"), 0, 1_000)


def test_truncated_data_chunk_is_refused_before_reading(tmp_path: Path) -> None:
    data = tone(4).tobytes()
    path = raw_wav(tmp_path / "t.wav", pcm_fmt(), data[: len(data) // 2], declared_data=len(data))
    with pytest.raises(WavSpanError, match="truncated"):
        read_wav_span(path, 0, 1_000)
    odd = raw_wav(tmp_path / "odd.wav", pcm_fmt(), data[:101])
    with pytest.raises(WavSpanError, match="whole number"):
        read_wav_span(odd, 0, 1)
    (tmp_path / "short.wav").write_bytes(b"RIFF\x00\x00")
    with pytest.raises(WavSpanError):
        read_wav_span(tmp_path / "short.wav", 0, 1)


@pytest.mark.parametrize(
    "fmt_body",
    [
        pcm_fmt(channels=2),
        pcm_fmt(rate=44_100),
        pcm_fmt(rate=8_000),
        pcm_fmt(bits=8),
        pcm_fmt(bits=24),
        pcm_fmt(tag=3, bits=32),  # IEEE float
        pcm_fmt(tag=0xFFFE) + struct.pack("<H", 22) + bytes(22),  # WAVE_FORMAT_EXTENSIBLE
    ],
)
def test_noncanonical_formats_are_refused_without_conversion(tmp_path: Path, fmt_body: bytes) -> None:
    path = raw_wav(tmp_path / "x.wav", fmt_body, bytes(RATE * 8))
    with pytest.raises(WavSpanError):
        read_wav_span(path, 0, 1_000)


def test_non_riff_symlink_and_directory_sources_are_refused(tmp_path: Path) -> None:
    rf64 = raw_wav(tmp_path / "rf64.wav", pcm_fmt(), bytes(RATE * 2), riff=b"RF64")
    target = write_wav(tmp_path / "real.wav", tone(4))
    link = tmp_path / "link.wav"
    link.symlink_to(target)
    for path in (rf64, link, tmp_path):
        with pytest.raises(WavSpanError) as info:
            read_wav_span(path, 0, 1_000)
        assert str(tmp_path) not in str(info.value)


# --- embedding one span -----------------------------------------------------------------------------


def test_extracts_finite_read_only_embedding_for_clean_span(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "a.wav", np.concatenate([np.zeros(RATE, np.int16), tone(4)]))
    backend = DummyBackend()
    result = extract_span_embedding(path, 1_000, 5_000, CLEAN, backend)
    assert isinstance(result, SpanEmbedding)
    assert result.vector.shape == (DIM,) and result.vector.dtype == np.float64
    assert not result.vector.flags.writeable
    assert (result.start_ms, result.end_ms, result.extractor) == (1_000, 5_000, SPEC)
    waveform = backend.seen[0]
    assert waveform.dtype == np.float32 and waveform.size == 4 * RATE and float(np.max(np.abs(waveform))) <= 1.0
    # The feature plugs into the #69 preview as a query; with no templates it abstains.
    preview = preview_voice_match(result.to_query_voice("rec_synthetic"), [])
    assert preview.outcome == "unknown" and preview.reason == "no_eligible_templates"


def test_span_length_limits_are_enforced(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "a.wav", tone(20))
    for start, end in ((0, 2_999), (0, 15_001), (0, 20_000)):
        with pytest.raises(VoiceEmbeddingError, match="between"):
            extract_span_embedding(path, start, end, CLEAN, DummyBackend())
    with pytest.raises(VoiceEmbeddingError, match="refused"):
        extract_span_embedding(path, 18_000, 21_000, CLEAN, DummyBackend())  # past end of stream


def test_silent_span_is_refused(tmp_path: Path) -> None:
    quiet = np.random.default_rng(1).normal(0.0, 3.0, 4 * RATE).astype(np.int16)  # about -80 dBFS
    path = write_wav(tmp_path / "s.wav", np.concatenate([np.zeros(4 * RATE, np.int16), quiet]))
    for start in (0, 4_000):
        with pytest.raises(VoiceEmbeddingError, match="silent"):
            extract_span_embedding(path, start, start + 4_000, CLEAN, DummyBackend())


@pytest.mark.parametrize(
    "quality",
    [
        SpanQuality(speech_ms=3_000, overlap=True, noisy=False),
        SpanQuality(speech_ms=3_000, overlap=False, noisy=True),
        SpanQuality(speech_ms=2_999, overlap=False, noisy=False),
        SpanQuality(speech_ms=5_000, overlap=False, noisy=False),  # longer than the 4 s span
        SpanQuality(speech_ms=True, overlap=False, noisy=False),  # type: ignore[arg-type]
        SpanQuality(speech_ms=3_000, overlap=0, noisy=False),  # type: ignore[arg-type]
    ],
)
def test_caller_flagged_or_inconsistent_spans_are_refused_before_reading(tmp_path: Path, quality: SpanQuality) -> None:
    backend = DummyBackend()
    with pytest.raises(VoiceEmbeddingError):
        extract_span_embedding(tmp_path / "missing.wav", 0, 4_000, quality, backend)
    assert backend.seen == []


def test_loud_span_is_not_treated_as_single_speaker_evidence(tmp_path: Path) -> None:
    # Two overlapping synthetic "voices" have plenty of energy; only the caller's flag can refuse them.
    mixed = (tone(4, seed=2).astype(np.int32) // 2 + tone(4, seed=3).astype(np.int32) // 2).astype(np.int16)
    path = write_wav(tmp_path / "m.wav", mixed)
    with pytest.raises(VoiceEmbeddingError, match="overlapped"):
        extract_span_embedding(path, 0, 4_000, SpanQuality(speech_ms=4_000, overlap=True, noisy=False), DummyBackend())


@pytest.mark.parametrize(
    "output",
    [
        [1.0] * (DIM - 1),
        [[1.0] * DIM],
        [float("nan")] + [1.0] * (DIM - 1),
        [float("inf")] + [1.0] * (DIM - 1),
        [0.0] * DIM,
        [1e7] + [1.0] * (DIM - 1),
        ["a"] * DIM,
        "12345678",
        object(),
    ],
)
def test_bad_embedding_outputs_are_refused_without_values(tmp_path: Path, output: object) -> None:
    path = write_wav(tmp_path / "a.wav", tone(4))
    with pytest.raises(VoiceEmbeddingError) as info:
        extract_span_embedding(path, 0, 4_000, CLEAN, DummyBackend(output=output))
    message = str(info.value).lower()
    assert "nan" not in message and "inf" not in message and "10000000" not in message


def test_backend_errors_keep_only_the_exception_type(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "a.wav", tone(4))
    leaky = RuntimeError(f"failed to load {tmp_path}/model.onnx")
    with pytest.raises(VoiceEmbeddingError) as info:
        extract_span_embedding(path, 0, 4_000, CLEAN, DummyBackend(error=leaky))
    assert "RuntimeError" in str(info.value) and str(tmp_path) not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__


def test_backend_without_valid_spec_is_refused(tmp_path: Path) -> None:
    backend = DummyBackend()
    backend.spec = "not a spec"  # type: ignore[assignment]
    with pytest.raises(VoiceEmbeddingError, match="ExtractorSpec"):
        extract_span_embedding(write_wav(tmp_path / "a.wav", tone(4)), 0, 4_000, CLEAN, backend)


def test_repr_never_contains_vector_values(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "a.wav", tone(4))
    marker = [123.456789] * DIM
    result = extract_span_embedding(path, 0, 4_000, CLEAN, DummyBackend(output=marker))
    assert "123.45" not in repr(result)
    assert "123.45" not in repr(result.to_query_voice("rec_synthetic"))


# --- sherpa-onnx backend with a fake module ---------------------------------------------------------


def fake_sherpa(*, dim: object = DIM, valid: bool = True, on_load=None, vector: object = None) -> SimpleNamespace:
    calls: dict[str, object] = {}

    class Config:
        def __init__(self, **kwargs: object) -> None:
            calls["config"] = kwargs

        def validate(self) -> bool:
            return valid

    class Stream:
        def accept_waveform(self, sample_rate: int, waveform: np.ndarray) -> None:
            calls["accepted"] = (sample_rate, waveform.dtype, waveform.size)

        def input_finished(self) -> None:
            calls["finished"] = True

    class Extractor:
        def __init__(self, config: Config) -> None:
            if on_load is not None:
                on_load()
            self.dim = dim

        def create_stream(self) -> Stream:
            return Stream()

        def is_ready(self, stream: Stream) -> bool:
            return True

        def compute(self, stream: Stream) -> object:
            return [0.5] * DIM if vector is None else vector

    return SimpleNamespace(SpeakerEmbeddingExtractorConfig=Config, SpeakerEmbeddingExtractor=Extractor, calls=calls)


def make_model(tmp_path: Path) -> tuple[Path, str]:
    model = tmp_path / "models" / "embedding.onnx"
    model.parent.mkdir()
    payload = os.urandom(4096)
    model.write_bytes(payload)
    return model.resolve(), hashlib.sha256(payload).hexdigest()


def test_sherpa_backend_end_to_end_with_fake_module(tmp_path: Path) -> None:
    model, digest = make_model(tmp_path)
    module = fake_sherpa()
    backend = build_sherpa_embedding_backend(model, digest, module=module)
    assert module.calls["config"] == {"model": str(model), "num_threads": 1, "provider": "cpu"}
    assert backend.spec.fingerprint == digest and backend.spec.dimension == DIM
    assert str(model) not in repr(backend)
    audio = write_wav(tmp_path / "a.wav", tone(4)).resolve()
    result = extract_span_embedding(audio, 0, 3_000, CLEAN, backend)
    assert module.calls["accepted"] == (RATE, np.float32, 3 * RATE) and module.calls["finished"]
    assert result.vector.shape == (DIM,)


def test_sherpa_backend_rejects_bad_model_files(tmp_path: Path) -> None:
    model, digest = make_model(tmp_path)
    module = fake_sherpa()
    link = tmp_path / "link.onnx"
    link.symlink_to(model)
    linked_dir = tmp_path / "linked"
    linked_dir.symlink_to(model.parent)
    other = model.with_suffix(".bin")
    other.write_bytes(b"x")
    cases = [
        (model, "0" * 64),  # digest mismatch
        (model, digest.upper()),  # not lowercase hex
        (model, digest[:-1]),
        (link, digest),
        (linked_dir.resolve().parent / "linked" / "embedding.onnx", digest),
        (Path("models/embedding.onnx"), digest),
        (other, hashlib.sha256(b"x").hexdigest()),
        (model.parent, digest),
    ]
    for path, expected in cases:
        with pytest.raises(VoiceEmbeddingConfigError) as info:
            build_sherpa_embedding_backend(path, expected, module=module)
        assert str(tmp_path) not in str(info.value)
    assert "config" not in module.calls  # nothing reached the loader


def test_sherpa_backend_refuses_oversized_model_without_hashing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, digest = make_model(tmp_path)
    monkeypatch.setattr("agentch.voice_embedding.MAX_MODEL_BYTES", 1024)
    assert MAX_MODEL_BYTES > 1024
    with pytest.raises(VoiceEmbeddingConfigError, match="bytes"):
        build_sherpa_embedding_backend(model, digest, module=fake_sherpa())


def test_sherpa_backend_detects_model_swap_during_load(tmp_path: Path) -> None:
    model, digest = make_model(tmp_path)

    def swap() -> None:
        replacement = model.with_name("swap.onnx")
        replacement.write_bytes(b"other model")
        os.replace(replacement, model)

    with pytest.raises(VoiceEmbeddingConfigError, match="changed"):
        build_sherpa_embedding_backend(model, digest, module=fake_sherpa(on_load=swap))


@pytest.mark.parametrize("module_kwargs", [{"valid": False}, {"dim": 0}, {"dim": True}, {"dim": 4096}, {"dim": "8"}])
def test_sherpa_backend_rejects_bad_config_or_dimension(tmp_path: Path, module_kwargs: dict) -> None:
    model, digest = make_model(tmp_path)
    with pytest.raises(VoiceEmbeddingConfigError):
        build_sherpa_embedding_backend(model, digest, module=fake_sherpa(**module_kwargs))


def test_sherpa_backend_rejects_bad_namespace(tmp_path: Path) -> None:
    model, digest = make_model(tmp_path)
    for namespace in ("", "has space", "x" * 129, 1):
        with pytest.raises(VoiceEmbeddingConfigError):
            build_sherpa_embedding_backend(model, digest, namespace=namespace, module=fake_sherpa())  # type: ignore[arg-type]


def test_sherpa_vector_output_is_validated(tmp_path: Path) -> None:
    model, digest = make_model(tmp_path)
    backend = build_sherpa_embedding_backend(model, digest, module=fake_sherpa(vector=[float("nan")] * DIM))
    audio = write_wav(tmp_path / "a.wav", tone(4)).resolve()
    with pytest.raises(VoiceEmbeddingError, match="non-finite"):
        extract_span_embedding(audio, 0, 3_000, CLEAN, backend)


def test_modules_do_not_import_sherpa_onnx_at_import_time() -> None:
    # A fresh interpreter, so modules already imported by other tests do not hide an eager import.
    code = "import sys, agentch.voice_embedding; assert 'sherpa_onnx' not in sys.modules"
    repo_root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", code], cwd=repo_root, check=True, timeout=60)


def test_rejects_data_that_overruns_the_declared_riff(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "overrun.wav", tone(4))
    with path.open("r+b") as handle:
        handle.seek(4)
        handle.write(struct.pack("<I", 36))  # audio exists on disk but lies outside the RIFF envelope
    with pytest.raises(WavSpanError, match="truncated"):
        read_wav_span(path, 0, 3_000)


@pytest.mark.parametrize("values", [np.ones(DIM, dtype=complex), ["1"] * DIM, [[1.0] * DIM] * DIM])
def test_rejects_non_real_or_non_scalar_native_values(tmp_path: Path, values: object) -> None:
    path = write_wav(tmp_path / "voice.wav", tone(4))
    with pytest.raises(VoiceEmbeddingError, match="not numeric"):
        extract_span_embedding(path, 0, 3_000, CLEAN, DummyBackend(output=values))
