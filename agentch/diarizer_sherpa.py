"""Optional local speaker diarizer backed by sherpa-onnx (AGENTCH_DIARIZER=sherpa-onnx).

Scope (FR-04.3, narrow first step):

* Local CPU inference only, one thread, on operator-provided ONNX model files
  (a pyannote segmentation model and a speaker-embedding model). Nothing is
  downloaded at install or run time except the explicitly opted-in pip extra
  ``agentch[diarization]`` (pinned ``sherpa-onnx==1.13.7``). No network, no
  Hugging Face token, no cloud, no speaker identity, no embedding is persisted.
* Short recordings only (<= DIARIZER_MAX_AUDIO_SECONDS_CEILING, measured length).
  The worker skips longer recordings before decoding anything.
* Output is reduced to anonymous per-recording cluster indices (never an
  inferred real-world identity) and aligned to transcript segments
  conservatively (agentch.diarization.align_turns_to_spans).
  Segments are not split by text, so a chunk transcribed as one segment that
  contains several speakers stays unknown.

Errors never include the model paths or the underlying exception text (which may
echo paths); only the exception type is reported.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from agentch.audio import TARGET_SAMPLE_RATE, PcmAudio, max_samples_for_duration
from agentch.config import DIARIZER_MAX_AUDIO_SECONDS_CEILING, ConfigError, Settings
from agentch.diarization import (
    MAX_DIARIZATION_TURNS,
    DiarizationError,
    DiarizationTurn,
    SegmentSpan,
    align_turns_to_spans,
    normalize_pcm,
    validate_turns,
)

SHERPA_ONNX_DISTRIBUTION = "sherpa-onnx"
SHERPA_ONNX_PINNED_VERSION = "1.13.7"
INSTALL_HINT = "install the optional extra: pip install 'agentch[diarization]'"
# CPU only and one inference thread, so the worker's CPU, pid and memory footprint stay predictable.
NUM_THREADS = 1
PROVIDER = "cpu"
# Let the clustering decide how many speakers there are (official example value).
NUM_CLUSTERS_AUTO = -1


@dataclass(frozen=True)
class SherpaOnnxOptions:
    segmentation_model: Path
    embedding_model: Path
    cluster_threshold: float
    max_audio_seconds: int

    def __post_init__(self) -> None:
        """Same bounds as Settings, for options built directly. Messages never echo paths."""
        for variable, path in (
            ("AGENTCH_DIARIZER_SEGMENTATION_MODEL", self.segmentation_model),
            ("AGENTCH_DIARIZER_EMBEDDING_MODEL", self.embedding_model),
        ):
            if not isinstance(path, Path) or not path.is_absolute():
                raise ConfigError(f"{variable} must be an absolute path")
        threshold = self.cluster_threshold
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 < threshold < 2.0:
            raise ConfigError("AGENTCH_DIARIZER_CLUSTER_THRESHOLD must be a number greater than 0 and less than 2")
        seconds = self.max_audio_seconds
        if isinstance(seconds, bool) or not isinstance(seconds, int):
            raise ConfigError("AGENTCH_DIARIZER_MAX_AUDIO_SECONDS must be an integer")
        if not 1 <= seconds <= DIARIZER_MAX_AUDIO_SECONDS_CEILING:
            raise ConfigError(
                f"AGENTCH_DIARIZER_MAX_AUDIO_SECONDS must be between 1 and {DIARIZER_MAX_AUDIO_SECONDS_CEILING}"
            )

    @classmethod
    def from_settings(cls, settings: Settings) -> SherpaOnnxOptions:
        if settings.diarizer != "sherpa-onnx":
            raise ConfigError("AGENTCH_DIARIZER is not sherpa-onnx")
        if settings.diarizer_segmentation_model is None or settings.diarizer_embedding_model is None:
            raise ConfigError("both diarizer model variables are required when AGENTCH_DIARIZER=sherpa-onnx")
        return cls(
            segmentation_model=settings.diarizer_segmentation_model,
            embedding_model=settings.diarizer_embedding_model,
            cluster_threshold=settings.diarizer_cluster_threshold,
            max_audio_seconds=settings.diarizer_max_audio_seconds,
        )


def check_model_file(path: Path, variable: str) -> None:
    """The model must be an existing, readable, absolute regular .onnx file. The path is never echoed."""
    if not path.is_absolute():
        raise ConfigError(f"{variable} must be an absolute path")
    if path.suffix.lower() != ".onnx":
        raise ConfigError(f"{variable} must name an .onnx model file")
    if not path.is_file() or not os.access(path, os.R_OK):
        raise ConfigError(f"{variable} does not name a readable model file")


def import_sherpa_onnx() -> ModuleType:
    """Imports the optional dependency and insists on the pinned version."""
    try:
        version = importlib.metadata.version(SHERPA_ONNX_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        raise ConfigError(f"AGENTCH_DIARIZER=sherpa-onnx needs the sherpa-onnx package; {INSTALL_HINT}") from None
    if version != SHERPA_ONNX_PINNED_VERSION:
        raise ConfigError(
            f"sherpa-onnx {SHERPA_ONNX_PINNED_VERSION} is required (found {version}); {INSTALL_HINT}"
        )
    try:
        return importlib.import_module("sherpa_onnx")
    except Exception as exc:  # noqa: BLE001 - e.g. a missing native library
        raise ConfigError(f"sherpa-onnx could not be imported ({type(exc).__name__}); {INSTALL_HINT}") from None


class SherpaOnnxDiarizer:
    """Diarizer protocol implementation. Built once at worker start, before any job is claimed."""

    name = "sherpa-onnx"

    def __init__(self, engine: Any, max_audio_seconds: int) -> None:
        if (
            isinstance(max_audio_seconds, bool) or not isinstance(max_audio_seconds, int)
            or not 1 <= max_audio_seconds <= DIARIZER_MAX_AUDIO_SECONDS_CEILING
        ):
            raise ConfigError(f"diarizer audio limit must be between 1 and {DIARIZER_MAX_AUDIO_SECONDS_CEILING}s")
        self._engine = engine
        # Read by the worker: recordings measured longer than this are skipped before any decode.
        self.max_audio_seconds = max_audio_seconds
        self._max_samples = max_samples_for_duration(max_audio_seconds)

    def assign(self, pcm: PcmAudio, segments: Sequence[SegmentSpan]) -> list[int | None]:
        return align_turns_to_spans(self.detect(pcm), segments)

    def detect(self, pcm: PcmAudio) -> list[DiarizationTurn]:
        """Anonymous turns on this input's timeline. Never compare cluster ids between calls."""
        audio = normalize_pcm(pcm, max_samples=self._max_samples)
        try:
            result = self._engine.process(audio).sort_by_start_time()
            raw: list[tuple[object, object, object]] = []
            for item in result:
                if len(raw) >= MAX_DIARIZATION_TURNS:
                    raise DiarizationError(f"diarizer returned more than {MAX_DIARIZATION_TURNS} turns")
                raw.append((item.start, item.end, item.speaker))
        except DiarizationError:
            raise
        except Exception as exc:  # noqa: BLE001 - binding errors may echo model paths: keep the type only
            raise DiarizationError(f"sherpa-onnx inference failed ({type(exc).__name__})") from None
        return validate_turns(raw, duration_ms=pcm.duration_ms)


def build_sherpa_onnx_diarizer(options: SherpaOnnxOptions, module: ModuleType | Any | None = None) -> SherpaOnnxDiarizer:
    """Validates files, builds the sherpa-onnx config (official offline API) and loads the models.

    Any failure is a ConfigError raised at worker start, so no job is claimed with a broken diarizer.
    `module` lets tests inject a stand-in for the sherpa_onnx package.
    """
    check_model_file(options.segmentation_model, "AGENTCH_DIARIZER_SEGMENTATION_MODEL")
    check_model_file(options.embedding_model, "AGENTCH_DIARIZER_EMBEDDING_MODEL")
    sherpa = module if module is not None else import_sherpa_onnx()
    try:
        config = sherpa.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(options.segmentation_model)),
                num_threads=NUM_THREADS,
                provider=PROVIDER,
            ),
            embedding=sherpa.SpeakerEmbeddingExtractorConfig(
                model=str(options.embedding_model), num_threads=NUM_THREADS, provider=PROVIDER
            ),
            clustering=sherpa.FastClusteringConfig(
                num_clusters=NUM_CLUSTERS_AUTO, threshold=float(options.cluster_threshold)
            ),
        )
        valid = bool(config.validate())
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"sherpa-onnx diarizer configuration was rejected ({type(exc).__name__})") from None
    if not valid:
        raise ConfigError("sherpa-onnx diarizer configuration is invalid (check the two model files)")
    try:
        engine = sherpa.OfflineSpeakerDiarization(config)
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"sherpa-onnx could not load the diarizer models ({type(exc).__name__})") from None
    sample_rate = getattr(engine, "sample_rate", TARGET_SAMPLE_RATE)
    if sample_rate != TARGET_SAMPLE_RATE:
        raise ConfigError(f"the diarizer models expect {sample_rate} Hz audio; only {TARGET_SAMPLE_RATE} Hz is supported")
    return SherpaOnnxDiarizer(engine, options.max_audio_seconds)
