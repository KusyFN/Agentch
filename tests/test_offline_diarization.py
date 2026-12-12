"""Optional local diarizer (AGENTCH_DIARIZER=sherpa-onnx, FR-04.3 narrow step).

Dependency-free: sherpa_onnx is replaced by an in-process stand-in that mirrors the
official offline Python API surface used by the adapter, and its "model output" is a
generated list of speaker turns. No model files, network, credentials or real
conversation audio are involved.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from conftest import Harness, WaveDecoder, standard_wav, texts_script
from test_streaming_worker import NoDecode, WaveBlockSource

from agentch.audio import TARGET_SAMPLE_RATE, PcmAudio
from agentch.config import DIARIZER_MAX_AUDIO_SECONDS_CEILING, ConfigError, Settings
from agentch.db import connect
from agentch.diarization import (
    MAX_DIARIZATION_TURNS,
    DiarizationError,
    DiarizationTurn,
    SegmentSpan,
    align_turns_to_spans,
    normalize_pcm,
    validate_turns,
)
from agentch.diarizer_sherpa import (
    SherpaOnnxDiarizer,
    SherpaOnnxOptions,
    build_sherpa_onnx_diarizer,
    check_model_file,
)
from agentch.providers import FakeTranscriptionProvider
from agentch.runtime import build_diarizer
from agentch.storage import AudioStore
from agentch.worker import Worker

SECRET_PATH_FRAGMENT = "operator-private-models"

# --- stand-in for the sherpa_onnx module ---------------------------------------------------


class _Config:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _DiarizationConfig(_Config):
    valid = True

    def validate(self) -> bool:
        return self.valid


class _Result:
    def __init__(self, turns: list[tuple[Any, Any, Any]]) -> None:
        self._turns = turns

    def sort_by_start_time(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(start=s, end=e, speaker=k) for s, e, k in sorted(self._turns, key=lambda t: t[0])]


class _Engine:
    sample_rate = TARGET_SAMPLE_RATE

    def __init__(self, config: _DiarizationConfig, turns: list[tuple[Any, Any, Any]] | None = None) -> None:
        self.config = config
        self.turns = turns or []
        self.inputs: list[np.ndarray] = []
        self.error: Exception | None = None

    def process(self, samples: np.ndarray) -> _Result:
        self.inputs.append(samples)
        if self.error is not None:
            raise self.error
        return _Result(self.turns)


def fake_sherpa(**overrides: Any) -> SimpleNamespace:
    module = SimpleNamespace(
        OfflineSpeakerDiarizationConfig=_DiarizationConfig,
        OfflineSpeakerSegmentationModelConfig=_Config,
        OfflineSpeakerSegmentationPyannoteModelConfig=_Config,
        SpeakerEmbeddingExtractorConfig=_Config,
        FastClusteringConfig=_Config,
        OfflineSpeakerDiarization=_Engine,
    )
    for key, value in overrides.items():
        setattr(module, key, value)
    return module


@pytest.fixture
def model_files(tmp_path: Path) -> tuple[Path, Path]:
    directory = tmp_path / SECRET_PATH_FRAGMENT
    directory.mkdir()
    segmentation, embedding = directory / "segmentation.onnx", directory / "embedding.onnx"
    segmentation.write_bytes(b"not a real model")
    embedding.write_bytes(b"not a real model")
    return segmentation, embedding


def _options(model_files: tuple[Path, Path], max_audio_seconds: int = 300) -> SherpaOnnxOptions:
    return SherpaOnnxOptions(model_files[0], model_files[1], 0.5, max_audio_seconds)


def scripted_diarizer(turns: list[tuple[Any, Any, Any]], max_audio_seconds: int = 300) -> SherpaOnnxDiarizer:
    return SherpaOnnxDiarizer(_Engine(_DiarizationConfig(), turns), max_audio_seconds)


# --- configuration --------------------------------------------------------------------------


def test_default_diarizer_is_none_and_attaches_nothing(tmp_path: Path) -> None:
    settings = Settings.from_env({"AGENTCH_DATA_DIR": str(tmp_path)})
    assert settings.diarizer == "none"
    assert settings.diarizer_segmentation_model is None and settings.diarizer_embedding_model is None
    assert build_diarizer(settings) == (None, None)


def test_sherpa_settings_from_env(tmp_path: Path, model_files: tuple[Path, Path]) -> None:
    settings = Settings.from_env({
        "AGENTCH_DATA_DIR": str(tmp_path),
        "AGENTCH_DIARIZER": "sherpa-onnx",
        "AGENTCH_DIARIZER_SEGMENTATION_MODEL": str(model_files[0]),
        "AGENTCH_DIARIZER_EMBEDDING_MODEL": str(model_files[1]),
        "AGENTCH_DIARIZER_CLUSTER_THRESHOLD": "0.7",
        "AGENTCH_DIARIZER_MAX_AUDIO_SECONDS": "120",
    })
    options = SherpaOnnxOptions.from_settings(settings)
    assert options == SherpaOnnxOptions(model_files[0], model_files[1], 0.7, 120)


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"AGENTCH_DIARIZER": "pyannote"}, "AGENTCH_DIARIZER must be one of"),
        ({"AGENTCH_DIARIZER": "sherpa-onnx"}, "AGENTCH_DIARIZER_SEGMENTATION_MODEL is required"),
        (
            {"AGENTCH_DIARIZER": "sherpa-onnx", "AGENTCH_DIARIZER_SEGMENTATION_MODEL": "/m/s.onnx"},
            "AGENTCH_DIARIZER_EMBEDDING_MODEL is required",
        ),
        (
            {"AGENTCH_DIARIZER": "sherpa-onnx", "AGENTCH_DIARIZER_SEGMENTATION_MODEL": "rel/s.onnx",
             "AGENTCH_DIARIZER_EMBEDDING_MODEL": "/m/e.onnx"},
            "must be an absolute path",
        ),
        (
            {"AGENTCH_DIARIZER": "sherpa-onnx", "AGENTCH_DIARIZER_SEGMENTATION_MODEL": "/m/s.onnx",
             "AGENTCH_DIARIZER_EMBEDDING_MODEL": "/m/e.onnx", "AGENTCH_DIARIZER_MAX_AUDIO_SECONDS": "301"},
            "AGENTCH_DIARIZER_MAX_AUDIO_SECONDS must be between 1 and 300",
        ),
        (
            {"AGENTCH_DIARIZER": "sherpa-onnx", "AGENTCH_DIARIZER_SEGMENTATION_MODEL": "/m/s.onnx",
             "AGENTCH_DIARIZER_EMBEDDING_MODEL": "/m/e.onnx", "AGENTCH_DIARIZER_CLUSTER_THRESHOLD": "nan"},
            "AGENTCH_DIARIZER_CLUSTER_THRESHOLD",
        ),
        ({"AGENTCH_DIARIZER_SEGMENTATION_MODEL": "/m/s.onnx"}, "only used with AGENTCH_DIARIZER=sherpa-onnx"),
    ],
)
def test_bad_diarizer_configuration_is_rejected(tmp_path: Path, env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message) as excinfo:
        Settings.from_env({"AGENTCH_DATA_DIR": str(tmp_path), **env})
    assert "/m/" not in str(excinfo.value) and "rel/" not in str(excinfo.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("diarizer_max_audio_seconds", True), ("diarizer_max_audio_seconds", 120.0),
        ("diarizer_max_audio_seconds", "120"), ("diarizer_max_audio_seconds", 0),
        ("diarizer_cluster_threshold", True), ("diarizer_cluster_threshold", "0.5"),
        ("diarizer_cluster_threshold", 0.0), ("diarizer_cluster_threshold", 2.0),
    ],
)
def test_direct_settings_reject_wrong_types_and_bounds(tmp_path: Path, field: str, value: object) -> None:
    with pytest.raises(ConfigError):
        Settings(
            data_dir=tmp_path, diarizer="sherpa-onnx",
            diarizer_segmentation_model=Path("/m/s.onnx"), diarizer_embedding_model=Path("/m/e.onnx"),
            **{field: value},  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_audio_seconds": True}, {"max_audio_seconds": 301}, {"max_audio_seconds": 1.5},
        {"cluster_threshold": False}, {"cluster_threshold": -1.0},
        {"segmentation_model": Path("relative.onnx")}, {"embedding_model": "/m/e.onnx"},
    ],
)
def test_direct_options_reject_wrong_types_and_bounds(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {
        "segmentation_model": Path("/m/s.onnx"), "embedding_model": Path("/m/e.onnx"),
        "cluster_threshold": 0.5, "max_audio_seconds": 300,
    }
    with pytest.raises(ConfigError) as excinfo:
        SherpaOnnxOptions(**{**base, **kwargs})  # type: ignore[arg-type]
    assert "/m/" not in str(excinfo.value) and "relative" not in str(excinfo.value)


def test_options_from_settings_without_models_is_a_config_error(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    object.__setattr__(settings, "diarizer", "sherpa-onnx")  # bypasses Settings validation on purpose
    with pytest.raises(ConfigError, match="model variables are required"):
        SherpaOnnxOptions.from_settings(settings)


def test_model_file_checks_never_echo_the_path(model_files: tuple[Path, Path]) -> None:
    missing = model_files[0].parent / "missing.onnx"
    wrong_suffix = model_files[0].with_suffix(".bin")
    wrong_suffix.write_bytes(b"x")
    for path in (missing, wrong_suffix, model_files[0].parent):
        with pytest.raises(ConfigError) as excinfo:
            check_model_file(path, "AGENTCH_DIARIZER_SEGMENTATION_MODEL")
        assert SECRET_PATH_FRAGMENT not in str(excinfo.value)
    check_model_file(model_files[0], "AGENTCH_DIARIZER_SEGMENTATION_MODEL")


def test_build_uses_the_official_offline_api_on_cpu_with_one_thread(model_files: tuple[Path, Path]) -> None:
    diarizer = build_sherpa_onnx_diarizer(_options(model_files, 200), module=fake_sherpa())
    config = diarizer._engine.config.kwargs  # noqa: SLF001
    segmentation = config["segmentation"].kwargs
    assert segmentation["pyannote"].kwargs == {"model": str(model_files[0])}
    assert (segmentation["num_threads"], segmentation["provider"]) == (1, "cpu")
    assert config["embedding"].kwargs == {"model": str(model_files[1]), "num_threads": 1, "provider": "cpu"}
    assert config["clustering"].kwargs == {"num_clusters": -1, "threshold": 0.5}
    assert diarizer.max_audio_seconds == 200


def test_build_fails_clearly_without_leaking_paths(model_files: tuple[Path, Path]) -> None:
    class Invalid(_DiarizationConfig):
        valid = False

    def exploding_engine(config: object) -> object:
        raise RuntimeError(f"cannot open {model_files[0]}")

    class OtherRate(_Engine):
        sample_rate = 8000

    cases = [
        (fake_sherpa(OfflineSpeakerDiarizationConfig=Invalid), "configuration is invalid"),
        (fake_sherpa(OfflineSpeakerDiarization=exploding_engine), r"could not load the diarizer models \(RuntimeError\)"),
        (fake_sherpa(OfflineSpeakerDiarization=OtherRate), "expect 8000 Hz"),
    ]
    for module, message in cases:
        with pytest.raises(ConfigError, match=message) as excinfo:
            build_sherpa_onnx_diarizer(_options(model_files), module=module)
        assert SECRET_PATH_FRAGMENT not in str(excinfo.value)
        error = excinfo.value
        assert error.__cause__ is None and (error.__context__ is None or error.__suppress_context__)


def test_missing_optional_package_is_a_clear_config_error(model_files: tuple[Path, Path], monkeypatch) -> None:
    import importlib.metadata

    def not_installed(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", not_installed)
    with pytest.raises(ConfigError, match=r"agentch\[diarization\]"):
        build_sherpa_onnx_diarizer(_options(model_files))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.12.0")
    with pytest.raises(ConfigError, match="sherpa-onnx 1.13.7 is required"):
        build_sherpa_onnx_diarizer(_options(model_files))


def test_diarizer_limit_cannot_exceed_the_ceiling() -> None:
    with pytest.raises(ConfigError):
        SherpaOnnxDiarizer(_Engine(_DiarizationConfig()), DIARIZER_MAX_AUDIO_SECONDS_CEILING + 1)


# --- normalization and result validation ------------------------------------------------------


def test_normalize_pcm_gives_float32_mono_16k_in_unit_range() -> None:
    samples = np.array([-32768, -16384, 0, 16384, 32767], dtype=np.int16)
    audio = normalize_pcm(PcmAudio(samples, TARGET_SAMPLE_RATE), max_samples=10)
    assert audio.dtype == np.float32 and audio.ndim == 1 and audio.flags["C_CONTIGUOUS"]
    assert audio.tolist() == pytest.approx([-1.0, -0.5, 0.0, 0.5, 32767 / 32768])


@pytest.mark.parametrize(
    "pcm",
    [
        PcmAudio(np.zeros(10, dtype=np.int16), 8000),
        PcmAudio(np.zeros((5, 2), dtype=np.int16), TARGET_SAMPLE_RATE),
        PcmAudio(np.zeros(10, dtype=np.float32), TARGET_SAMPLE_RATE),
        PcmAudio(np.zeros(0, dtype=np.int16), TARGET_SAMPLE_RATE),
        PcmAudio(np.zeros(11, dtype=np.int16), TARGET_SAMPLE_RATE),
    ],
)
def test_normalize_pcm_rejects_unexpected_input(pcm: PcmAudio) -> None:
    with pytest.raises(DiarizationError):
        normalize_pcm(pcm, max_samples=10)


@pytest.mark.parametrize(
    "turn",
    [
        (math.nan, 1.0, 0), (0.0, math.inf, 0), (-0.1, 1.0, 0), (1.0, 1.0, 0), (2.0, 1.0, 0),
        (0.0, 1.0, -1), (0.0, 1.0, 1000), (0.0, 1.0, True), (0.0, 1.0, 1.5), ("a", 1.0, 0),
        (9.0, 9.5, 0),  # starts at/after the end of 9 s of audio
        (0.0, 9.6, 0),  # ends more than the tolerance after the audio
    ],
)
def test_malformed_turns_reject_the_whole_result(turn: tuple[Any, Any, Any]) -> None:
    with pytest.raises(DiarizationError):
        validate_turns([(0.0, 0.5, 0), turn], duration_ms=9000)


def test_turn_bounds_and_speaker_count_are_limited() -> None:
    assert validate_turns([(8.5, 9.3, 0)], duration_ms=9000) == [DiarizationTurn(8500, 9000, 0)]
    with pytest.raises(DiarizationError, match="turns"):
        validate_turns([(0.0, 0.001, 0)] * (MAX_DIARIZATION_TURNS + 1), duration_ms=9000)
    with pytest.raises(DiarizationError, match="speaker clusters"):
        validate_turns([(i * 0.1, i * 0.1 + 0.05, i) for i in range(27)], duration_ms=9000)


# --- conservative alignment -------------------------------------------------------------------


def _spans(*pairs: tuple[int, int]) -> list[SegmentSpan]:
    return [SegmentSpan(index, start, end) for index, (start, end) in enumerate(pairs, 1)]


def test_alignment_labels_only_single_speaker_segments() -> None:
    turns = [DiarizationTurn(0, 2000, 5), DiarizationTurn(2000, 4000, 1), DiarizationTurn(5000, 6000, 5)]
    spans = _spans(
        (100, 1900),    # speaker 5 only -> valid single speaker
        (2100, 3900),   # speaker 1 only
        (1000, 3000),   # mixed 50/50: one text chunk spanning two speakers -> unknown
        (4000, 5000),   # silence -> unknown
        (4500, 5500),   # one speaker but only half covered (50% < 60%) -> unknown
        (3000, 3000),   # empty span -> unknown
        (2000, 4000),   # exact boundary: speaker 5 ends where the span starts -> speaker 1
        (0, 2000),      # exact boundary: speaker 1 starts where the span ends -> speaker 5
    )
    assert align_turns_to_spans(turns, spans) == [5, 1, None, None, None, None, 1, 5]


def test_alignment_any_brief_distinct_interjection_makes_the_span_unknown() -> None:
    # 150 ms of another speaker (~7% of the span), not overlapping anyone: still unknown.
    turns = [DiarizationTurn(1850, 2000, 5), DiarizationTurn(2000, 4000, 1)]
    assert align_turns_to_spans(turns, _spans((1850, 4000), (1990, 4000), (2000, 4000))) == [None, None, 1]


def test_alignment_treats_overlapping_speech_as_conflict() -> None:
    turns = [DiarizationTurn(0, 3000, 0), DiarizationTurn(1000, 2000, 1)]
    assert align_turns_to_spans(turns, _spans((0, 3000), (1000, 2000), (2000, 3000))) == [None, None, 0]
    brief = [DiarizationTurn(0, 3000, 0), DiarizationTurn(1500, 1550, 1)]  # 50 ms overlap
    assert align_turns_to_spans(brief, _spans((0, 3000), (2000, 3000))) == [None, 0]


def test_alignment_does_not_double_count_overlapping_turns_of_one_speaker() -> None:
    turns = [DiarizationTurn(0, 1000, 0), DiarizationTurn(0, 1000, 0)]
    assert align_turns_to_spans(turns, _spans((0, 2000))) == [None]  # 50% coverage, not 100%


# --- programmatic smoke: generated turns through the adapter ---------------------------------


def test_adapter_smoke_with_generated_turns() -> None:
    pcm = PcmAudio((np.sin(np.arange(16_000 * 4) / 7.0) * 8000).astype(np.int16), TARGET_SAMPLE_RATE)
    diarizer = scripted_diarizer([(2.0, 4.0, 3), (0.0, 2.0, 8)])
    keys = diarizer.assign(pcm, _spans((0, 1900), (2100, 4000), (1500, 2500)))
    assert keys == [8, 3, None]
    (fed,) = diarizer._engine.inputs  # noqa: SLF001
    assert fed.dtype == np.float32 and fed.shape == (64_000,) and float(np.max(np.abs(fed))) <= 1.0


def test_adapter_rejects_audio_over_its_limit_and_hides_inference_errors() -> None:
    with pytest.raises(DiarizationError, match="longer than"):
        scripted_diarizer([], max_audio_seconds=1).assign(
            PcmAudio(np.zeros(16_000 * 2, dtype=np.int16), TARGET_SAMPLE_RATE), _spans((0, 10))
        )
    diarizer = scripted_diarizer([])
    diarizer._engine.error = RuntimeError(f"/{SECRET_PATH_FRAGMENT}/embedding.onnx: bad")  # noqa: SLF001
    with pytest.raises(DiarizationError) as excinfo:
        diarizer.assign(PcmAudio(np.zeros(1600, dtype=np.int16), TARGET_SAMPLE_RATE), _spans((0, 10)))
    assert SECRET_PATH_FRAGMENT not in str(excinfo.value) and excinfo.value.__suppress_context__


# --- worker integration -----------------------------------------------------------------------
# standard_wav is 9 s with speech at 2-3 s and 6-7 s; with VAD padding it becomes two chunks of
# about [1.6, 3.4] s and [5.6, 7.4] s, and the fake provider returns one segment per whole chunk.


def _segments(harness: Harness, recording_id: str) -> list[dict]:
    return harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]


def _recording(harness: Harness, recording_id: str) -> dict:
    return harness.get(f"/v1/recordings/{recording_id}").json()


def _run(harness: Harness, diarizer: object, texts: list[str] | None = None, seed: int = 70) -> tuple[str, Any]:
    script: dict[str, list[str]] = {}
    provider = FakeTranscriptionProvider(script=texts_script(script))
    worker = harness.make_worker(provider, diarizer=diarizer)  # type: ignore[arg-type]
    recording_id = harness.upload_ok(standard_wav(seed=seed))
    script[recording_id] = texts or ["最初の発言です", "次の発言です"]
    assert harness.drain(worker) == 1
    return recording_id, provider


def test_worker_assigns_stable_labels_and_keeps_timestamps(harness: Harness) -> None:
    baseline_id, _ = _run(harness, None, seed=71)
    recording_id, provider = _run(harness, scripted_diarizer([(1.5, 3.5, 7), (5.5, 7.5, 2)]), seed=72)

    segments = _segments(harness, recording_id)
    assert [s["speaker"]["label"] for s in segments] == ["A", "B"]
    assert [s["speaker"]["display_name"] for s in segments] == [None, None]
    offsets = lambda rows: [(s["citation"]["start_ms"], s["citation"]["end_ms"]) for s in rows]  # noqa: E731
    assert offsets(segments) == offsets(_segments(harness, baseline_id))  # diarization never moves timestamps
    assert _recording(harness, recording_id)["diarization_status"] == "completed"
    assert len(provider.calls) == 2


def test_mixed_chunk_stays_unknown_and_manual_label_still_works(harness: Harness) -> None:
    # Speaker change in the middle of the first chunk: its single text segment must not be guessed.
    recording_id, _ = _run(harness, scripted_diarizer([(1.6, 2.5, 0), (2.5, 3.4, 1), (5.6, 7.4, 0)]))
    segments = _segments(harness, recording_id)
    assert [s["speaker"]["status"] for s in segments] == ["unknown", "labeled"]
    assert segments[1]["speaker"]["label"] == "A"
    assert _recording(harness, recording_id)["diarization_status"] == "completed"

    first_id = segments[0]["citation"]["segment_id"]
    response = harness.client.put(
        f"/v1/admin/recordings/{recording_id}/segments/{first_id}/speaker",
        headers=harness.auth("admin"), json={"label": "B"},
    )
    assert response.status_code == 200
    assert harness.client.put(
        f"/v1/admin/recordings/{recording_id}/speakers/B", headers=harness.auth("admin"), json={"display_name": "話者2"}
    ).status_code == 200
    assert [s["speaker"]["label"] for s in _segments(harness, recording_id)] == ["B", "A"]
    assert _segments(harness, recording_id)[0]["speaker"]["display_name"] == "話者2"


def test_silence_only_result_completes_with_unknown_speakers(harness: Harness) -> None:
    recording_id, _ = _run(harness, scripted_diarizer([]))
    assert [s["speaker"]["status"] for s in _segments(harness, recording_id)] == ["unknown", "unknown"]
    assert _recording(harness, recording_id)["diarization_status"] == "completed"
    assert _recording(harness, recording_id)["speakers"] == []


def test_invalid_result_fails_diarization_only_and_never_reruns_the_provider(harness: Harness) -> None:
    recording_id, provider = _run(harness, scripted_diarizer([(1.6, math.nan, 0)]))
    recording = _recording(harness, recording_id)
    assert (recording["status"], recording["diarization_status"]) == ("transcribed", "failed")
    assert [s["text"] for s in _segments(harness, recording_id)] == ["最初の発言です", "次の発言です"]
    assert [s["speaker"]["status"] for s in _segments(harness, recording_id)] == ["unknown", "unknown"]
    assert len(provider.calls) == 2


def test_lost_lease_during_inference_writes_nothing(harness: Harness) -> None:
    class TakenOver:
        name = "taken-over"
        max_audio_seconds = 300

        def assign(self, pcm: PcmAudio, segments: list[SegmentSpan]) -> list[int]:
            conn = connect(harness.settings.db_path)
            try:
                with conn:
                    conn.execute("UPDATE jobs SET lease_generation = lease_generation + 1")
            finally:
                conn.close()
            return [0 for _ in segments]

    recording_id, provider = _run(harness, TakenOver())
    recording = _recording(harness, recording_id)
    assert recording["status"] == "processing" and recording["diarization_status"] == "not_attempted"
    assert [s["speaker"]["status"] for s in _segments(harness, recording_id)] == ["unknown", "unknown"]
    assert len(provider.calls) == 2


class CountingDecoder(WaveDecoder):
    def __init__(self) -> None:
        self.calls = 0

    def decode(self, path: Path) -> PcmAudio:
        self.calls += 1
        return super().decode(path)


def _streaming(harness: Harness, diarizer: object, diarization_decoder: object) -> Worker:
    worker = Worker(
        settings=harness.settings, store=AudioStore(harness.settings.audio_dir), decoder=NoDecode(),
        provider=FakeTranscriptionProvider(), clock=harness.clock, random_fraction=lambda: 1.0,
        block_source=WaveBlockSource(), diarizer=diarizer,  # type: ignore[arg-type]
        diarization_decoder=diarization_decoder,  # type: ignore[arg-type]
    )
    harness.workers.append(worker)
    return worker


def test_streaming_worker_skips_long_recordings_before_any_decode(harness: Harness) -> None:
    decoder = CountingDecoder()
    recording_id = harness.upload_ok(standard_wav(seed=73))  # 9 s
    harness.drain(_streaming(harness, scripted_diarizer([(1.5, 3.5, 0)], max_audio_seconds=8), decoder))
    recording = _recording(harness, recording_id)
    assert (recording["status"], recording["diarization_status"]) == ("transcribed", "not_attempted")
    assert decoder.calls == 0
    assert [s["speaker"]["status"] for s in _segments(harness, recording_id)] == ["unknown", "unknown"]


def test_streaming_worker_diarizes_short_recordings_with_its_own_decoder(harness: Harness) -> None:
    decoder = CountingDecoder()
    recording_id = harness.upload_ok(standard_wav(seed=74))
    harness.drain(_streaming(harness, scripted_diarizer([(1.5, 3.5, 4), (5.5, 7.5, 4)], max_audio_seconds=9), decoder))
    assert decoder.calls == 1
    assert _recording(harness, recording_id)["diarization_status"] == "completed"
    assert [s["speaker"]["label"] for s in _segments(harness, recording_id)] == ["A", "A"]


def test_decoded_audio_over_the_limit_is_not_diarized(harness: Harness) -> None:
    class LongerThanMeasured(WaveDecoder):
        def decode(self, path: Path) -> PcmAudio:
            return PcmAudio(np.zeros(16_000 * 10, dtype=np.int16), TARGET_SAMPLE_RATE)

    recording_id = harness.upload_ok(standard_wav(seed=75))
    harness.drain(_streaming(harness, scripted_diarizer([(1.5, 3.5, 0)], max_audio_seconds=9), LongerThanMeasured()))
    assert _recording(harness, recording_id)["diarization_status"] == "not_attempted"
