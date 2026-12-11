"""Builds worker dependencies from settings and environment. Secrets are read only here."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

from agentch.audio import FfmpegDecoder
from agentch.config import DEFAULT_OPENAI_MODEL, ConfigError, Settings
from agentch.db import init_db
from agentch.providers import FakeTranscriptionProvider, OpenAITranscriptionProvider, TranscriptionProvider
from agentch.storage import AudioStore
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
    return OpenAITranscriptionProvider(
        api_key=load_openai_api_key(env),
        model=settings.openai_model or DEFAULT_OPENAI_MODEL,
        base_url=settings.openai_base_url,
        timeout_seconds=settings.openai_timeout_seconds,
    )


def build_worker(settings: Settings, env: Mapping[str, str]) -> Worker:
    init_db(settings.db_path)
    store = AudioStore(settings.audio_dir)
    store.ensure_layout()
    # settings.diarizer is validated to 'none' (the only implemented option), so no diarizer is attached.
    return Worker(
        settings=settings,
        store=store,
        decoder=FfmpegDecoder(
            settings.ffmpeg_path, settings.ffmpeg_timeout_seconds, settings.max_audio_duration_seconds
        ),
        provider=build_provider(settings, env),
        diarizer=None,
    )
