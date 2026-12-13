"""Builds worker dependencies from settings and environment. Secrets are read only here."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

from agentch.audio import FfmpegDecoder, max_samples_for_duration
from agentch.config import DEFAULT_OPENAI_MODEL, ConfigError, Settings
from agentch.db import init_db
from agentch.diarization import Diarizer
from agentch.providers import FakeTranscriptionProvider, OpenAITranscriptionProvider, TranscriptionProvider
from agentch.storage import AudioStore
from agentch.streaming_chunks import FfmpegBlockSource
from agentch.worker import Worker

logger = logging.getLogger(__name__)


def load_openai_api_key(env: Mapping[str, str]) -> str:
    """Reads the existing OPENAI_API_KEY (or a Docker-secret style OPENAI_API_KEY_FILE). Never logged."""
    key_file = env.get("OPENAI_API_KEY_FILE", "").strip()
    key = Path(key_file).read_text(encoding="utf-8").strip() if key_file else env.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise ConfigError("OPENAI_API_KEY or OPENAI_API_KEY_FILE is required when AGENTCH_TRANSCRIPTION_PROVIDER=openai")
    return key


def build_provider(settings: Settings, env: Mapping[str, str]) -> TranscriptionProvider:
    if settings.transcription_provider is None:
        raise ConfigError("set AGENTCH_TRANSCRIPTION_PROVIDER to 'openai' or 'fake' before starting the worker")
    if settings.transcription_provider == "fake":
        logger.warning("using the fake transcription provider: transcripts will be synthetic placeholders")
        return FakeTranscriptionProvider()
    provider = OpenAITranscriptionProvider(
        api_key=load_openai_api_key(env),
        model=settings.openai_model or DEFAULT_OPENAI_MODEL,
        base_url=settings.openai_base_url,
        timeout_seconds=settings.openai_timeout_seconds,
    )
    if provider.produces_chunk_speakers:
        logger.warning(
            "opt-in diarized transcription (%s): segments get chunk-local anonymous speakers only; "
            "the provider has announced this model's shutdown for 2027-02-26",
            provider.model,
        )
    return provider


def build_worker(settings: Settings, env: Mapping[str, str]) -> Worker:
    init_db(settings.db_path)
    store = AudioStore(settings.audio_dir)
    store.ensure_layout()
    decoder = FfmpegDecoder(settings.ffmpeg_path, settings.ffmpeg_timeout_seconds, settings.max_audio_duration_seconds)
    # Built before the Worker exists, so a bad diarizer configuration stops the process before any
    # job is claimed. With the default 'none' nothing is attached and no whole-recording decode
    # ever happens in production; chunking streams PCM instead.
    diarizer, diarization_decoder = build_diarizer(settings)
    if settings.wav_block_commitments_enabled:
        # One line at start so an operator can confirm the opt-in before checking a canary chunk.
        logger.info("opt-in WAV block commitments enabled: only chunks written from now on can be attested")
    return Worker(
        settings=settings,
        store=store,
        decoder=decoder,
        block_source=FfmpegBlockSource(
            decoder,
            max_samples=max_samples_for_duration(settings.max_audio_duration_seconds),
            idle_timeout_seconds=settings.ffmpeg_idle_timeout_seconds,
            absolute_timeout_seconds=settings.ffmpeg_timeout_seconds,
        ),
        provider=build_provider(settings, env),
        diarizer=diarizer,
        diarization_decoder=diarization_decoder,
    )


def build_diarizer(settings: Settings) -> tuple[Diarizer | None, FfmpegDecoder | None]:
    """(diarizer, whole-recording decoder capped at the diarizer limit), or (None, None) for 'none'.

    Raises ConfigError (missing extra, wrong version, bad model files) without echoing paths.
    """
    if settings.diarizer == "none":
        return None, None
    from agentch.diarizer_sherpa import SherpaOnnxOptions, build_sherpa_onnx_diarizer

    options = SherpaOnnxOptions.from_settings(settings)
    diarizer = build_sherpa_onnx_diarizer(options)
    logger.info(
        "local sherpa-onnx diarizer enabled for recordings up to %ds (CPU, 1 thread)", options.max_audio_seconds
    )
    capped = FfmpegDecoder(settings.ffmpeg_path, settings.ffmpeg_timeout_seconds, options.max_audio_seconds)
    return diarizer, capped
