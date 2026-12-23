"""Runtime configuration loaded from environment variables.

Secrets are deliberately not part of Settings. The OpenAI API key is read only by
the worker when it builds the OpenAI provider (agentch.runtime), so the API
process and its logs never hold it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

TRANSCRIPTION_PROVIDERS = ("fake", "openai")
# Used when AGENTCH_TRANSCRIPTION_PROVIDER=openai and AGENTCH_OPENAI_MODEL is unset.
DEFAULT_OPENAI_MODEL = "gpt-transcribe"
# Opt-in one-pass chunk-local speaker mode (docs/cloud-speaker-hints.md): only this exact model name
# switches the OpenAI request to response_format=diarized_json. Any other name that starts with it
# (dated snapshots, typos) is rejected at start, so no request silently uses an unverified shape.
# The provider has announced the shutdown of this model for 2027-02-26.
OPENAI_DIARIZE_MODEL = "gpt-4o-transcribe-diarize"
# Longest chunk sent in the diarized mode. 600 s of 16 kHz mono 16-bit WAV is about 19.2 MB, below
# the 25 MB upload limit of the transcription endpoint; the provider also checks each file before sending.
OPENAI_DIARIZE_MAX_CHUNK_MS = 600_000
# "none" (default): speakers stay unknown unless set manually.
# "sherpa-onnx": optional local CPU diarizer for short recordings (pip extra "diarization";
#                model files are provided by the operator, nothing is downloaded at run time).
DIARIZERS = ("none", "sherpa-onnx")
# Hard ceiling for the local diarizer: it decodes the whole recording into memory and runs
# CPU inference inside one job lease, so only short recordings are supported.
DIARIZER_MAX_AUDIO_SECONDS_CEILING = 300
DEFAULT_DIARIZER_CLUSTER_THRESHOLD = 0.5
# Product policy: audio (original and every derivative) is never kept longer than this.
MAX_AUDIO_RETENTION_DAYS = 10
# Headroom between the longest single external call (ffmpeg run or provider request
# timeout) and the job lease, covering DB writes and scheduling delay around the call.
# The lease is renewed right before each such call, so one call must fit in one lease.
JOB_LEASE_MARGIN_SECONDS = 120
# Who runs the periodic audio retention purge:
#   "worker"    (default, backward compatible): the transcription worker purges every purge_interval_seconds.
#   "dedicated": `agentch retention` purges; the worker skips its periodic purge but still refuses
#                expired audio and keeps its lease fences. Standard Compose uses this mode.
RETENTION_MODES = ("worker", "dedicated")
# Opt-in synchronous Auday compatibility (response_format=verbose_json). Hard ceilings keep the
# mode limited to short clips such as the app's Connect & Save probe; see docs/auday-sync.md.
AUDAY_SYNC_MAX_UPLOAD_BYTES_CEILING = 8 * 1024 * 1024
AUDAY_SYNC_MAX_AUDIO_SECONDS_CEILING = 120
AUDAY_SYNC_WAIT_SECONDS_CEILING = 60.0
AUDAY_SYNC_MAX_CONCURRENT_CEILING = 8
# Opt-in native Auday asynchronous mode (request header X-Auday-Async: 1 + verbose_json). A separate
# budget from the sync mode: long PCM WAV clips are accepted, persisted and answered with a small 202
# receipt; the effective byte/duration bounds are also never above the global AGENTCH_MAX_UPLOAD_BYTES /
# AGENTCH_MAX_AUDIO_DURATION_SECONDS. See docs/auday-async.md.
AUDAY_ASYNC_MAX_UPLOAD_BYTES_CEILING = 1024 * 1024 * 1024
AUDAY_ASYNC_MAX_AUDIO_SECONDS_CEILING = 4 * 60 * 60
AUDAY_ASYNC_TASK_TTL_SECONDS_MIN = 60 * 60
AUDAY_ASYNC_TASK_TTL_SECONDS_CEILING = MAX_AUDIO_RETENTION_DAYS * 24 * 60 * 60
AUDAY_ASYNC_STATUS_WAIT_SECONDS_CEILING = 30.0
AUDAY_ASYNC_MAX_CONCURRENT_WAITS_CEILING = 16
AUDAY_ASYNC_REQUESTS_PER_SECOND_CEILING = 100.0


# AGENTCH_VAD_MODE: "energy" (default) or "preserve" (opt-in, keeps all non-silent sound).
VAD_MODES = ("energy", "preserve")
# Provider chunk ceiling in preserve mode (also its default when AGENTCH_VAD_MAX_CHUNK_MS is unset).
PRESERVE_MAX_CHUNK_MS = 300_000  # 5 min; explicit shorter values (e.g. 60000, 30000) still allowed


class ConfigError(ValueError):
    """Configuration is missing or invalid; the process must not start."""


@dataclass(frozen=True)
class VadSettings:
    """Energy-based speech detection tuned to keep soft speech.

    A 30 ms frame counts as speech when its RMS level is at or above
    clamp(noise_floor + margin_db, threshold_floor_dbfs, threshold_ceiling_dbfs),
    where noise_floor is a low percentile of all frame levels. The ceiling makes
    sure anything louder than it is always kept even in noisy recordings.
    Silences shorter than min_silence_ms stay inside a region, and padding_ms is
    added on both sides, so the detector errs on the side of keeping audio.
    """

    frame_ms: int = 30
    noise_percentile: float = 10.0
    margin_db: float = 8.0
    threshold_floor_dbfs: float = -60.0
    threshold_ceiling_dbfs: float = -38.0
    min_speech_ms: int = 120
    min_silence_ms: int = 1500
    padding_ms: int = 400
    # 10 minutes of 16 kHz mono 16-bit WAV is about 19 MB, below common 25 MB upload limits.
    max_chunk_ms: int = 600_000
    # "energy" (default, unchanged behaviour) or "preserve": opt-in recall-first profile that keeps
    # ALL sound (noise included) and removes only long near-digital-silence interiors. Retained
    # audio in preserve mode is not "speech"; recordings.speech_ms then means retained ms.
    mode: str = "energy"
    near_silence_dbfs: float = -65.0
    near_silence_min_run_ms: int = 1_000
    near_silence_guard_ms: int = 450

    def __post_init__(self) -> None:
        if self.mode not in VAD_MODES:
            raise ConfigError(f"AGENTCH_VAD_MODE must be one of {VAD_MODES}, got {self.mode!r}")
        if self.mode == "preserve" and self.max_chunk_ms > PRESERVE_MAX_CHUNK_MS:
            raise ConfigError(
                f"AGENTCH_VAD_MAX_CHUNK_MS must be at most {PRESERVE_MAX_CHUNK_MS} with AGENTCH_VAD_MODE=preserve"
            )
        if self.mode == "preserve":
            if not -90 <= self.near_silence_dbfs <= -55:
                raise ConfigError("preserve near-silence threshold must be between -90 and -55 dBFS")
            if self.near_silence_min_run_ms < max(1000, self.frame_ms) or self.near_silence_guard_ms < 450:
                raise ConfigError("preserve near-silence needs at least a 1s run and 450ms guards")
        if self.frame_ms <= 0 or self.max_chunk_ms <= 0:
            raise ConfigError("VAD frame_ms and max_chunk_ms must be positive")
        if self.min_speech_ms < 0 or self.min_silence_ms < 0 or self.padding_ms < 0:
            raise ConfigError("VAD durations must not be negative")
        if self.threshold_floor_dbfs > self.threshold_ceiling_dbfs:
            raise ConfigError("VAD threshold floor must not exceed the ceiling")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    # None is allowed so the API process can start without transcription settings;
    # the worker refuses to start until a provider is chosen explicitly.
    transcription_provider: str | None = None
    openai_model: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_timeout_seconds: float = 300.0
    # ISO-639-1 hint sent to the provider; None lets the provider detect the language.
    transcription_language: str | None = "ja"
    diarizer: str = "none"
    # Only for diarizer="sherpa-onnx": absolute paths of operator-provided ONNX model files.
    diarizer_segmentation_model: Path | None = None
    diarizer_embedding_model: Path | None = None
    diarizer_cluster_threshold: float = DEFAULT_DIARIZER_CLUSTER_THRESHOLD
    # Recordings longer than this (measured length) are not diarized; at most the ceiling.
    diarizer_max_audio_seconds: int = DIARIZER_MAX_AUDIO_SECONDS_CEILING
    audio_retention_days: int = MAX_AUDIO_RETENTION_DAYS
    max_upload_bytes: int = 512 * 1024 * 1024
    max_job_attempts: int = 5
    retry_base_seconds: float = 30.0
    retry_max_seconds: float = 3600.0
    # Must cover ffmpeg_timeout_seconds and openai_timeout_seconds plus JOB_LEASE_MARGIN_SECONDS.
    job_lease_seconds: int = 1200
    worker_poll_seconds: float = 5.0
    purge_interval_seconds: float = 600.0
    retention_mode: str = "worker"
    # A device timestamp further in the future than this is treated as untrustworthy.
    recorded_at_max_future_skew_seconds: int = 300
    # Zone used to interpret calendar-date filters and relative due dates ("明日").
    timezone: str = "UTC"
    ffmpeg_path: str = "ffmpeg"
    # Absolute wall-clock budget of one ffmpeg run (each of the two streaming passes).
    ffmpeg_timeout_seconds: float = 900.0
    # The streaming decoder is killed when ffmpeg produces no bytes for this long.
    ffmpeg_idle_timeout_seconds: float = 60.0
    # Upper bound on decoded audio length. The worker streams PCM, so memory no longer
    # grows with it beyond one 30 ms level per frame (~17.3 MB at 18 h); it still bounds
    # CPU, chunk storage and billing, and is enforced before any chunk is written.
    max_audio_duration_seconds: int = 18 * 60 * 60
    # Budgets for derived speech chunks of one recording, checked before any is written.
    max_chunks_per_recording: int = 4096
    max_derived_audio_bytes: int = 512 * 1024 * 1024
    # Chunk files are only written if this much disk space stays free afterwards.
    min_free_disk_bytes: int = 256 * 1024 * 1024
    vad: VadSettings = field(default_factory=VadSettings)
    # Temporary shape-only diagnostic for authenticated Auday multipart uploads.
    auday_form_diagnostics: bool = False
    # Synchronous Auday mode. Disabled by default: verbose_json is then rejected (422) exactly as
    # before and json/text keep the asynchronous 202 contract.
    auday_sync_enabled: bool = False
    auday_sync_max_upload_bytes: int = 1024 * 1024
    auday_sync_max_audio_seconds: int = 30
    auday_sync_wait_seconds: float = 25.0
    auday_sync_max_concurrent: int = 2
    # Native asynchronous Auday mode. Disabled by default: X-Auday-Async is then ignored exactly as
    # before. When enabled, the API also needs the result-token HMAC key (agentch.auday_async).
    auday_async_enabled: bool = False
    auday_async_max_upload_bytes: int = 128 * 1024 * 1024
    auday_async_max_audio_seconds: int = 60 * 60
    # How long a task id / result token stays usable, counted from task creation.
    auday_async_task_ttl_seconds: int = 7 * 24 * 60 * 60
    # Server-side bound of the optional long-poll wait of the status endpoint.
    auday_async_status_max_wait_seconds: float = 20.0
    # Concurrent long-poll waits per API process; a request beyond it answers at once (no wait).
    auday_async_max_concurrent_waits: int = 4
    # Per-process token bucket shared by the status and result endpoints (burst = 2 x rate).
    auday_async_requests_per_second: float = 10.0
    # Admin voice reference intents (docs/voice-reference-intents.md). Disabled by default: preflight and grant
    # answer 404 voice_reference_intents_disabled and write nothing. Reading and revoking existing intents stay
    # available to admins in every mode, so turning the feature off never traps a grant.
    voice_reference_intents_enabled: bool = False
    # Writer-side WAV block commitments for newly streamed chunks (docs/wav-block-commitments.md, Issue #66).
    # AGENTCH_WAV_BLOCK_COMMITMENTS_ENABLED, disabled by default. Only the worker uses it, and Compose passes it
    # only through the opt-in overlay docker-compose.wav-block-commitments.yml, so the base stack never turns it on.
    # It affects only chunks written after the worker starts with it; existing chunks are never attested.
    # Off: the worker writes exactly what it wrote before and stores no commitments.
    wav_block_commitments_enabled: bool = False
    # Opt-in: on the native async PCM WAV path only, and only when no explicit recorded_at was sent,
    # trust the strict UTC timestamp in the exact observed Auday WAV basename (agentch.intake).
    auday_native_filename_clock_enabled: bool = False
    # Incremental transcript feed (docs/transcript-feed.md). AGENTCH_TRANSCRIPT_FEED_ENABLED, disabled by default. Only
    # the separate `agentch serve-feed` process reads it, and it refuses to start without it; the main API never
    # mounts feed routes, whatever this value is. The completion events themselves are recorded in every mode (ids
    # and times only), so turning the feed on later never needs a backfill and never delivers older completions.
    transcript_feed_enabled: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.auday_form_diagnostics, bool):
            raise ConfigError("AGENTCH_AUDAY_FORM_DIAGNOSTICS must be a boolean")
        self._validate_auday_sync()
        self._validate_auday_async()
        if not isinstance(self.transcript_feed_enabled, bool):
            raise ConfigError("AGENTCH_TRANSCRIPT_FEED_ENABLED must be a boolean")
        if not isinstance(self.voice_reference_intents_enabled, bool):
            raise ConfigError("AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED must be a boolean")
        if not isinstance(self.wav_block_commitments_enabled, bool):
            raise ConfigError("AGENTCH_WAV_BLOCK_COMMITMENTS_ENABLED must be a boolean")
        if self.transcription_provider is not None and self.transcription_provider not in TRANSCRIPTION_PROVIDERS:
            raise ConfigError(
                f"AGENTCH_TRANSCRIPTION_PROVIDER must be one of {TRANSCRIPTION_PROVIDERS}, "
                f"got {self.transcription_provider!r}"
            )
        if self.retention_mode not in RETENTION_MODES:
            raise ConfigError(f"AGENTCH_RETENTION_MODE must be one of {RETENTION_MODES}, got {self.retention_mode!r}")
        if self.diarizer not in DIARIZERS:
            raise ConfigError(f"AGENTCH_DIARIZER must be one of {DIARIZERS}; other diarizers are not implemented yet")
        self._validate_diarizer_options()
        self._validate_openai_diarize_mode()
        if not 1 <= self.audio_retention_days <= MAX_AUDIO_RETENTION_DAYS:
            raise ConfigError(
                f"AGENTCH_AUDIO_RETENTION_DAYS must be between 1 and {MAX_AUDIO_RETENTION_DAYS} (policy ceiling)"
            )
        if self.max_upload_bytes <= 0 or self.max_job_attempts < 1 or self.job_lease_seconds <= 0:
            raise ConfigError("upload limit, job attempts and job lease must be positive")
        longest_external_call_seconds = max(self.ffmpeg_timeout_seconds, self.openai_timeout_seconds)
        if self.job_lease_seconds < longest_external_call_seconds + JOB_LEASE_MARGIN_SECONDS:
            raise ConfigError(
                "AGENTCH_JOB_LEASE_SECONDS must be at least the larger of AGENTCH_FFMPEG_TIMEOUT_SECONDS and "
                f"AGENTCH_OPENAI_TIMEOUT_SECONDS plus {JOB_LEASE_MARGIN_SECONDS}s "
                f"(got lease {self.job_lease_seconds}s, longest call timeout {longest_external_call_seconds:.0f}s)"
            )
        if self.max_audio_duration_seconds <= 0:
            raise ConfigError("AGENTCH_MAX_AUDIO_DURATION_SECONDS must be positive")
        if not 0 < self.ffmpeg_idle_timeout_seconds <= self.ffmpeg_timeout_seconds:
            raise ConfigError("AGENTCH_FFMPEG_IDLE_TIMEOUT_SECONDS must be positive and at most the ffmpeg timeout")
        if self.max_chunks_per_recording <= 0 or self.max_derived_audio_bytes <= 0 or self.min_free_disk_bytes < 0:
            raise ConfigError("chunk count and derived byte limits must be positive; free-disk headroom not negative")
        if self.retry_base_seconds <= 0 or self.retry_max_seconds < self.retry_base_seconds:
            raise ConfigError("retry delays must be positive and max must be >= base")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ConfigError(f"AGENTCH_TIMEZONE is not a known IANA zone: {self.timezone!r}") from exc

    def _validate_auday_sync(self) -> None:
        if not isinstance(self.auday_sync_enabled, bool):
            raise ConfigError("AGENTCH_AUDAY_SYNC_ENABLED must be a boolean")
        if not 1 <= self.auday_sync_max_upload_bytes <= AUDAY_SYNC_MAX_UPLOAD_BYTES_CEILING:
            raise ConfigError(
                f"AGENTCH_AUDAY_SYNC_MAX_UPLOAD_BYTES must be between 1 and {AUDAY_SYNC_MAX_UPLOAD_BYTES_CEILING}"
            )
        if not 1 <= self.auday_sync_max_audio_seconds <= AUDAY_SYNC_MAX_AUDIO_SECONDS_CEILING:
            raise ConfigError(
                f"AGENTCH_AUDAY_SYNC_MAX_AUDIO_SECONDS must be between 1 and {AUDAY_SYNC_MAX_AUDIO_SECONDS_CEILING}"
            )
        if not 0 < self.auday_sync_wait_seconds <= AUDAY_SYNC_WAIT_SECONDS_CEILING:
            raise ConfigError(
                f"AGENTCH_AUDAY_SYNC_WAIT_SECONDS must be greater than 0 and at most {AUDAY_SYNC_WAIT_SECONDS_CEILING:.0f}"
            )
        if not 1 <= self.auday_sync_max_concurrent <= AUDAY_SYNC_MAX_CONCURRENT_CEILING:
            raise ConfigError(
                f"AGENTCH_AUDAY_SYNC_MAX_CONCURRENT must be between 1 and {AUDAY_SYNC_MAX_CONCURRENT_CEILING}"
            )

    def _validate_auday_async(self) -> None:
        if not isinstance(self.auday_async_enabled, bool):
            raise ConfigError("AGENTCH_AUDAY_ASYNC_ENABLED must be a boolean")
        if not isinstance(self.auday_native_filename_clock_enabled, bool):
            raise ConfigError("AGENTCH_AUDAY_NATIVE_FILENAME_CLOCK_ENABLED must be a boolean")
        integers = {
            "AGENTCH_AUDAY_ASYNC_MAX_UPLOAD_BYTES": (self.auday_async_max_upload_bytes, 1,
                                                     AUDAY_ASYNC_MAX_UPLOAD_BYTES_CEILING),
            "AGENTCH_AUDAY_ASYNC_MAX_AUDIO_SECONDS": (self.auday_async_max_audio_seconds, 1,
                                                      AUDAY_ASYNC_MAX_AUDIO_SECONDS_CEILING),
            "AGENTCH_AUDAY_ASYNC_TASK_TTL_SECONDS": (self.auday_async_task_ttl_seconds, AUDAY_ASYNC_TASK_TTL_SECONDS_MIN,
                                                     AUDAY_ASYNC_TASK_TTL_SECONDS_CEILING),
            "AGENTCH_AUDAY_ASYNC_MAX_CONCURRENT_WAITS": (self.auday_async_max_concurrent_waits, 1,
                                                         AUDAY_ASYNC_MAX_CONCURRENT_WAITS_CEILING),
        }
        for name, (value, low, high) in integers.items():
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ConfigError(f"{name} must be an integer between {low} and {high}")
        if not 0 <= self.auday_async_status_max_wait_seconds <= AUDAY_ASYNC_STATUS_WAIT_SECONDS_CEILING:
            raise ConfigError(
                "AGENTCH_AUDAY_ASYNC_STATUS_MAX_WAIT_SECONDS must be between 0 and "
                f"{AUDAY_ASYNC_STATUS_WAIT_SECONDS_CEILING:.0f}"
            )
        if not 0 < self.auday_async_requests_per_second <= AUDAY_ASYNC_REQUESTS_PER_SECOND_CEILING:
            raise ConfigError(
                "AGENTCH_AUDAY_ASYNC_REQUESTS_PER_SECOND must be greater than 0 and at most "
                f"{AUDAY_ASYNC_REQUESTS_PER_SECOND_CEILING:.0f}"
            )

    @property
    def openai_diarize_mode(self) -> bool:
        """True when AGENTCH_OPENAI_MODEL names the opt-in diarizing model exactly.

        Checked independently of the provider so the API process (which may have no provider set)
        and the worker reject the same conflicting configuration.
        """
        return self.openai_model == OPENAI_DIARIZE_MODEL

    def _validate_openai_diarize_mode(self) -> None:
        model = self.openai_model
        if model is not None and model != OPENAI_DIARIZE_MODEL and model.startswith(OPENAI_DIARIZE_MODEL):
            raise ConfigError(
                f"AGENTCH_OPENAI_MODEL must be exactly {OPENAI_DIARIZE_MODEL!r} for the chunk-local speaker mode; "
                "other variants of that model are not supported"
            )
        if not self.openai_diarize_mode:
            return
        if self.transcription_provider == "fake":
            raise ConfigError(f"AGENTCH_OPENAI_MODEL={OPENAI_DIARIZE_MODEL} requires AGENTCH_TRANSCRIPTION_PROVIDER=openai")
        if self.diarizer != "none":
            # Two speaker sources for one transcript could disagree; neither may silently overwrite the other.
            raise ConfigError(
                f"AGENTCH_OPENAI_MODEL={OPENAI_DIARIZE_MODEL} cannot be combined with a local diarizer; "
                "set AGENTCH_DIARIZER=none"
            )
        if self.vad.max_chunk_ms > OPENAI_DIARIZE_MAX_CHUNK_MS:
            raise ConfigError(
                f"AGENTCH_VAD_MAX_CHUNK_MS must be at most {OPENAI_DIARIZE_MAX_CHUNK_MS} with "
                f"AGENTCH_OPENAI_MODEL={OPENAI_DIARIZE_MODEL} (provider upload limit)"
            )

    @property
    def auday_async_effective_upload_bytes(self) -> int:
        return min(self.auday_async_max_upload_bytes, self.max_upload_bytes)

    @property
    def auday_async_effective_audio_seconds(self) -> int:
        return min(self.auday_async_max_audio_seconds, self.max_audio_duration_seconds)

    def _validate_diarizer_options(self) -> None:
        """Shape checks only (no file access); agentch.diarizer_sherpa checks the files at worker start.

        Messages name the variable, never the configured path.
        """
        models = {
            "AGENTCH_DIARIZER_SEGMENTATION_MODEL": self.diarizer_segmentation_model,
            "AGENTCH_DIARIZER_EMBEDDING_MODEL": self.diarizer_embedding_model,
        }
        if self.diarizer != "sherpa-onnx":
            for name, value in models.items():
                if value is not None:
                    raise ConfigError(f"{name} is only used with AGENTCH_DIARIZER=sherpa-onnx")
            return
        for name, value in models.items():
            if value is None:
                raise ConfigError(f"{name} is required when AGENTCH_DIARIZER=sherpa-onnx")
            if not value.is_absolute():
                raise ConfigError(f"{name} must be an absolute path")
        threshold = self.diarizer_cluster_threshold
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 < threshold < 2.0:
            raise ConfigError("AGENTCH_DIARIZER_CLUSTER_THRESHOLD must be a number greater than 0 and less than 2")
        max_seconds = self.diarizer_max_audio_seconds
        if isinstance(max_seconds, bool) or not isinstance(max_seconds, int):
            raise ConfigError("AGENTCH_DIARIZER_MAX_AUDIO_SECONDS must be an integer")
        if not 1 <= max_seconds <= DIARIZER_MAX_AUDIO_SECONDS_CEILING:
            raise ConfigError(
                f"AGENTCH_DIARIZER_MAX_AUDIO_SECONDS must be between 1 and {DIARIZER_MAX_AUDIO_SECONDS_CEILING} "
                "(long-recording diarization is not supported yet)"
            )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "agentch.sqlite3"

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    @classmethod
    def from_env(
        cls, env: Mapping[str, str] | None = None, *, resolve_data_dir: bool = True
    ) -> Settings:
        source = os.environ if env is None else env
        reader = _EnvReader(source)
        data_dir = Path(source.get("AGENTCH_DATA_DIR", "data")).expanduser()
        vad_mode = source.get("AGENTCH_VAD_MODE", "").strip().lower() or VadSettings.mode
        default_max_chunk_ms = PRESERVE_MAX_CHUNK_MS if vad_mode == "preserve" else VadSettings.max_chunk_ms
        vad = VadSettings(
            min_silence_ms=reader.integer("AGENTCH_VAD_MIN_SILENCE_MS", VadSettings.min_silence_ms),
            padding_ms=reader.integer("AGENTCH_VAD_PADDING_MS", VadSettings.padding_ms),
            margin_db=reader.number("AGENTCH_VAD_MARGIN_DB", VadSettings.margin_db),
            max_chunk_ms=reader.integer("AGENTCH_VAD_MAX_CHUNK_MS", default_max_chunk_ms),
            mode=vad_mode,
        )
        language = source.get("AGENTCH_TRANSCRIPTION_LANGUAGE", "ja").strip()
        return cls(
            data_dir=data_dir.resolve() if resolve_data_dir else data_dir.absolute(),
            transcription_provider=reader.optional_text("AGENTCH_TRANSCRIPTION_PROVIDER"),
            openai_model=reader.optional_text("AGENTCH_OPENAI_MODEL"),
            openai_base_url=source.get("AGENTCH_OPENAI_BASE_URL", cls.openai_base_url),
            openai_timeout_seconds=reader.number("AGENTCH_OPENAI_TIMEOUT_SECONDS", cls.openai_timeout_seconds),
            transcription_language=language or None,
            diarizer=source.get("AGENTCH_DIARIZER", "").strip() or "none",
            diarizer_segmentation_model=reader.optional_path("AGENTCH_DIARIZER_SEGMENTATION_MODEL"),
            diarizer_embedding_model=reader.optional_path("AGENTCH_DIARIZER_EMBEDDING_MODEL"),
            diarizer_cluster_threshold=reader.number(
                "AGENTCH_DIARIZER_CLUSTER_THRESHOLD", DEFAULT_DIARIZER_CLUSTER_THRESHOLD
            ),
            diarizer_max_audio_seconds=reader.integer(
                "AGENTCH_DIARIZER_MAX_AUDIO_SECONDS", DIARIZER_MAX_AUDIO_SECONDS_CEILING
            ),
            audio_retention_days=reader.integer("AGENTCH_AUDIO_RETENTION_DAYS", MAX_AUDIO_RETENTION_DAYS),
            max_upload_bytes=reader.integer("AGENTCH_MAX_UPLOAD_BYTES", cls.max_upload_bytes),
            max_job_attempts=reader.integer("AGENTCH_MAX_JOB_ATTEMPTS", cls.max_job_attempts),
            retry_base_seconds=reader.number("AGENTCH_RETRY_BASE_SECONDS", cls.retry_base_seconds),
            retry_max_seconds=reader.number("AGENTCH_RETRY_MAX_SECONDS", cls.retry_max_seconds),
            job_lease_seconds=reader.integer("AGENTCH_JOB_LEASE_SECONDS", cls.job_lease_seconds),
            worker_poll_seconds=reader.number("AGENTCH_WORKER_POLL_SECONDS", cls.worker_poll_seconds),
            purge_interval_seconds=reader.number("AGENTCH_PURGE_INTERVAL_SECONDS", cls.purge_interval_seconds),
            retention_mode=source.get("AGENTCH_RETENTION_MODE", "").strip() or cls.retention_mode,
            timezone=source.get("AGENTCH_TIMEZONE", "UTC"),
            ffmpeg_path=source.get("AGENTCH_FFMPEG_PATH", "ffmpeg"),
            ffmpeg_timeout_seconds=reader.number("AGENTCH_FFMPEG_TIMEOUT_SECONDS", cls.ffmpeg_timeout_seconds),
            ffmpeg_idle_timeout_seconds=reader.number(
                "AGENTCH_FFMPEG_IDLE_TIMEOUT_SECONDS", cls.ffmpeg_idle_timeout_seconds
            ),
            max_audio_duration_seconds=reader.integer(
                "AGENTCH_MAX_AUDIO_DURATION_SECONDS", cls.max_audio_duration_seconds
            ),
            max_chunks_per_recording=reader.integer("AGENTCH_MAX_CHUNKS_PER_RECORDING", cls.max_chunks_per_recording),
            max_derived_audio_bytes=reader.integer("AGENTCH_MAX_DERIVED_AUDIO_BYTES", cls.max_derived_audio_bytes),
            min_free_disk_bytes=reader.integer("AGENTCH_MIN_FREE_DISK_BYTES", cls.min_free_disk_bytes),
            vad=vad,
            auday_form_diagnostics=reader.boolean("AGENTCH_AUDAY_FORM_DIAGNOSTICS", False),
            auday_sync_enabled=reader.boolean("AGENTCH_AUDAY_SYNC_ENABLED", False),
            auday_sync_max_upload_bytes=reader.integer(
                "AGENTCH_AUDAY_SYNC_MAX_UPLOAD_BYTES", cls.auday_sync_max_upload_bytes
            ),
            auday_sync_max_audio_seconds=reader.integer(
                "AGENTCH_AUDAY_SYNC_MAX_AUDIO_SECONDS", cls.auday_sync_max_audio_seconds
            ),
            auday_sync_wait_seconds=reader.number("AGENTCH_AUDAY_SYNC_WAIT_SECONDS", cls.auday_sync_wait_seconds),
            auday_sync_max_concurrent=reader.integer(
                "AGENTCH_AUDAY_SYNC_MAX_CONCURRENT", cls.auday_sync_max_concurrent
            ),
            auday_async_enabled=reader.boolean("AGENTCH_AUDAY_ASYNC_ENABLED", False),
            auday_native_filename_clock_enabled=reader.boolean("AGENTCH_AUDAY_NATIVE_FILENAME_CLOCK_ENABLED", False),
            auday_async_max_upload_bytes=reader.integer(
                "AGENTCH_AUDAY_ASYNC_MAX_UPLOAD_BYTES", cls.auday_async_max_upload_bytes
            ),
            auday_async_max_audio_seconds=reader.integer(
                "AGENTCH_AUDAY_ASYNC_MAX_AUDIO_SECONDS", cls.auday_async_max_audio_seconds
            ),
            auday_async_task_ttl_seconds=reader.integer(
                "AGENTCH_AUDAY_ASYNC_TASK_TTL_SECONDS", cls.auday_async_task_ttl_seconds
            ),
            auday_async_status_max_wait_seconds=reader.number(
                "AGENTCH_AUDAY_ASYNC_STATUS_MAX_WAIT_SECONDS", cls.auday_async_status_max_wait_seconds
            ),
            auday_async_max_concurrent_waits=reader.integer(
                "AGENTCH_AUDAY_ASYNC_MAX_CONCURRENT_WAITS", cls.auday_async_max_concurrent_waits
            ),
            auday_async_requests_per_second=reader.number(
                "AGENTCH_AUDAY_ASYNC_REQUESTS_PER_SECOND", cls.auday_async_requests_per_second
            ),
            voice_reference_intents_enabled=reader.boolean("AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED", False),
            wav_block_commitments_enabled=reader.boolean("AGENTCH_WAV_BLOCK_COMMITMENTS_ENABLED", False),
            transcript_feed_enabled=reader.boolean("AGENTCH_TRANSCRIPT_FEED_ENABLED", False),
        )


class _EnvReader:
    def __init__(self, env: Mapping[str, str]) -> None:
        self._env = env

    def optional_text(self, name: str) -> str | None:
        value = self._env.get(name, "").strip()
        return value or None

    def optional_path(self, name: str) -> Path | None:
        value = self.optional_text(name)
        return Path(value) if value is not None else None

    def integer(self, name: str, default: int) -> int:
        raw = self._env.get(name)
        if raw is None or raw.strip() == "":
            return default
        try:
            return int(raw)
        except ValueError as exc:
            raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc

    def boolean(self, name: str, default: bool) -> bool:
        raw = self._env.get(name)
        if raw is None or raw.strip() == "":
            return default
        value = raw.strip().lower()
        if value in ("1", "true", "yes", "on"):
            return True
        if value in ("0", "false", "no", "off"):
            return False
        raise ConfigError(f"{name} must be a boolean (true/false), got {raw!r}")

    def number(self, name: str, default: float) -> float:
        raw = self._env.get(name)
        if raw is None or raw.strip() == "":
            return default
        try:
            return float(raw)
        except ValueError as exc:
            raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
