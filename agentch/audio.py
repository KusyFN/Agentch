"""Audio decoding (ffmpeg), speech detection and speech-only chunk planning.

Chunks are contiguous slices of the original timeline. A chunk never joins two
separate speech regions, so mapping a chunk-relative time back to the original
recording is a single addition: original_ms = chunk.start_ms + chunk_relative_ms.
"""

from __future__ import annotations

import math
import os
import subprocess
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agentch.config import VadSettings

TARGET_SAMPLE_RATE = 16_000
_SILENT_FRAME_DBFS = -200.0


class AudioDecodeError(Exception):
    """The original audio cannot be decoded. Retrying will not help."""


class DecoderUnavailableError(Exception):
    """ffmpeg is missing or timed out. This is an operational problem; the job may be retried."""


@dataclass(frozen=True)
class PcmAudio:
    samples: np.ndarray  # mono, int16
    sample_rate: int

    @property
    def duration_ms(self) -> int:
        return len(self.samples) * 1000 // self.sample_rate


class AudioTooLongError(Exception):
    """The decoded audio exceeds the configured duration limit. Retrying will not help."""


# Input is always a stored local file. Network, concat/playlist and device inputs are
# refused so that a crafted container cannot make ffmpeg open other resources.
FFMPEG_PROTOCOL_WHITELIST = "file"
# Demuxers for the audio containers accepted at intake (agentch.intake.ALLOWED_EXTENSIONS).
# "mov" covers m4a/mp4/3gp, "matroska" covers webm, "ogg" covers opus.
FFMPEG_FORMAT_WHITELIST = "wav,mp3,flac,ogg,matroska,webm,mov,mp4,m4a,3gp,aac,caf,amr"
# Audio decoding is cheap; ffmpeg would otherwise size its decoder and filter thread pools
# from the host's CPU count (which a container CPU quota does not hide). One thread each
# keeps the worker's pid and memory footprint predictable under a Compose pids/memory cap.
FFMPEG_THREADS = 1


class FfmpegDecoder:
    """Decodes a local audio file to 16 kHz mono 16-bit PCM in memory.

    Output is capped at max_duration_seconds (+1 s so overflow is detectable),
    which bounds memory to about 32 kB per second of allowed audio.
    ffmpeg's stderr is discarded: it can echo paths and container metadata and
    must not reach job errors or logs.
    """

    def __init__(
        self, ffmpeg_path: str = "ffmpeg", timeout_seconds: float = 900.0, max_duration_seconds: int = 7200
    ) -> None:
        self._ffmpeg_path = ffmpeg_path
        self._timeout_seconds = timeout_seconds
        self._max_duration_seconds = max_duration_seconds

    def command(self, path: Path) -> list[str]:
        return [
            self._ffmpeg_path, "-nostdin", "-hide_banner", "-loglevel", "error",
            # Global: threads for simple (-af/-ar resample) and complex filter graphs.
            "-filter_threads", str(FFMPEG_THREADS),
            "-filter_complex_threads", str(FFMPEG_THREADS),
            "-protocol_whitelist", FFMPEG_PROTOCOL_WHITELIST,
            "-format_whitelist", FFMPEG_FORMAT_WHITELIST,
            # Input option (before -i): decoder threads.
            "-threads", str(FFMPEG_THREADS),
            "-i", f"file:{path}",
            "-vn", "-sn", "-dn",
            "-t", str(self._max_duration_seconds + 1),
            # Output option: encoder threads (pcm_s16le is single-threaded; this is explicit).
            "-threads", str(FFMPEG_THREADS),
            "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE), "-acodec", "pcm_s16le", "-f", "s16le", "pipe:1",
        ]

    def decode(self, path: Path) -> PcmAudio:
        try:
            completed = subprocess.run(
                self.command(path),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=self._timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise DecoderUnavailableError("ffmpeg executable not found at the configured path") from exc
        except subprocess.TimeoutExpired as exc:
            raise DecoderUnavailableError(f"ffmpeg did not finish within {self._timeout_seconds:.0f}s") from exc
        if completed.returncode != 0:
            raise AudioDecodeError(f"ffmpeg could not decode the audio (exit {completed.returncode})")
        samples = np.frombuffer(completed.stdout, dtype="<i2").astype(np.int16)
        if samples.size == 0:
            raise AudioDecodeError("decoded audio contains no samples")
        pcm = PcmAudio(samples=samples, sample_rate=TARGET_SAMPLE_RATE)
        ensure_duration_within_limit(pcm, self._max_duration_seconds)
        return pcm


def ms_to_sample(ms: int, sample_rate: int) -> int:
    """Integer sample index of a millisecond offset (floor), as used for every chunk boundary."""
    return ms * sample_rate // 1000


def samples_to_ms(sample_count: int, sample_rate: int) -> int:
    return sample_count * 1000 // sample_rate


def max_samples_for_duration(max_duration_seconds: int, sample_rate: int = TARGET_SAMPLE_RATE) -> int:
    """Largest sample count whose duration_ms (floor) is still within the limit.

    samples_to_ms(n) <= limit_ms  <=>  n * 1000 < (limit_ms + 1) * sample_rate.
    """
    return ((max_duration_seconds * 1000 + 1) * sample_rate - 1) // 1000


def ensure_duration_within_limit(pcm: PcmAudio, max_duration_seconds: int) -> None:
    if pcm.duration_ms > max_duration_seconds * 1000:
        raise AudioTooLongError(f"decoded audio is longer than the {max_duration_seconds}s limit")


@dataclass(frozen=True)
class SpeechRegion:
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class VadResult:
    regions: tuple[SpeechRegion, ...]
    threshold_dbfs: float
    noise_floor_dbfs: float

    @property
    def speech_ms(self) -> int:
        return sum(region.end_ms - region.start_ms for region in self.regions)


def frame_levels_dbfs(pcm: PcmAudio, frame_ms: int) -> np.ndarray:
    """RMS level of each frame in dBFS. The last partial frame is zero-padded."""
    frame_length = frame_length_samples(pcm.sample_rate, frame_ms)
    frame_count = math.ceil(len(pcm.samples) / frame_length)
    if frame_count == 0:
        return np.empty(0)
    padded = np.zeros(frame_count * frame_length, dtype=np.int16)
    padded[: len(pcm.samples)] = pcm.samples
    return frame_rows_dbfs(padded.reshape(frame_count, frame_length))


def frame_length_samples(sample_rate: int, frame_ms: int) -> int:
    return max(1, sample_rate * frame_ms // 1000)


def frame_rows_dbfs(rows: np.ndarray) -> np.ndarray:
    """RMS level in dBFS of each row of int16 samples (one row per frame, zero-padded if partial).

    Shared by the in-memory and the streaming detector so both compute bit-identical levels.
    """
    frames = rows.astype(np.float64) / 32768.0
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-10))


def detect_speech_regions(pcm: PcmAudio, settings: VadSettings) -> VadResult:
    """Finds speech regions on the original timeline, biased toward keeping soft speech."""
    return detect_speech_regions_from_levels(frame_levels_dbfs(pcm, settings.frame_ms), pcm.duration_ms, settings)


def detect_speech_regions_from_levels(levels: np.ndarray, duration_ms: int, settings: VadSettings) -> VadResult:
    """VAD over precomputed frame levels covering the whole recording.

    Steps: threshold frames, merge regions separated by short silences, drop
    isolated blips, pad both sides, then merge any regions the padding made overlap.
    Merging happens before dropping so soft, fragmented speech (many short
    syllables) survives as one region. The noise floor is a percentile over *all*
    frames, so callers must pass levels for the entire recording, not a window.
    """
    if settings.mode == "preserve":
        return detect_retained_regions_from_levels(levels, duration_ms, settings)
    if levels.size == 0:
        return VadResult((), settings.threshold_floor_dbfs, _SILENT_FRAME_DBFS)
    noise_floor = float(np.percentile(levels, settings.noise_percentile))
    threshold = min(
        max(noise_floor + settings.margin_db, settings.threshold_floor_dbfs),
        settings.threshold_ceiling_dbfs,
    )
    raw = _active_runs(levels >= threshold, settings.frame_ms, duration_ms)
    merged = _merge_regions(raw, merge_if_gap_below_ms=settings.min_silence_ms)
    kept = [region for region in merged if region.end_ms - region.start_ms >= settings.min_speech_ms]
    padded = [
        SpeechRegion(max(0, region.start_ms - settings.padding_ms), min(duration_ms, region.end_ms + settings.padding_ms))
        for region in kept
    ]
    regions = _merge_regions(padded, merge_if_gap_below_ms=1)
    return VadResult(tuple(regions), threshold, noise_floor)


def detect_retained_regions_from_levels(levels: np.ndarray, duration_ms: int, settings: VadSettings) -> VadResult:
    """Preserve mode: keep everything except long near-silent interiors (not a speech detector).

    A run of complete frames at or below near_silence_dbfs lasting >= near_silence_min_run_ms is
    removed, minus near_silence_guard_ms on every side that borders sound (a run touching the clip
    start/end needs no guard there). A trailing partial frame (zero-padded, so biased quiet) is never
    judged silent. Noise, hum and weak/far speech are all retained. Same principle as the
    near_silence_only comparator of agentch.vad_recall_eval (PR #58).
    """
    threshold = settings.near_silence_dbfs
    frame_ms = settings.frame_ms
    if levels.size == 0 or duration_ms <= 0:
        return VadResult((), threshold, _SILENT_FRAME_DBFS)
    noise_floor = float(np.percentile(levels, settings.noise_percentile))
    has_tail = levels.size * frame_ms > duration_ms
    full_frames = levels.size - 1 if has_tail else levels.size
    silent = (levels[:full_frames] <= threshold).tolist()
    kept: list[SpeechRegion] = []
    cursor = 0
    i = 0
    while i < full_frames:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < full_frames and silent[j]:
            j += 1
        start, end = i * frame_ms, min(j * frame_ms, duration_ms)
        if end - start >= settings.near_silence_min_run_ms:
            cut_s = start + (settings.near_silence_guard_ms if i > 0 else 0)
            cut_e = end - (settings.near_silence_guard_ms if (j < full_frames or has_tail) else 0)
            if cut_e > cut_s:
                if cut_s > cursor:
                    kept.append(SpeechRegion(cursor, cut_s))
                cursor = cut_e
        i = j
    if duration_ms > cursor:
        kept.append(SpeechRegion(cursor, duration_ms))
    return VadResult(tuple(kept), threshold, noise_floor)


def _active_runs(active: np.ndarray, frame_ms: int, duration_ms: int) -> list[SpeechRegion]:
    runs: list[SpeechRegion] = []
    run_start: int | None = None
    for frame_index, is_active in enumerate(active.tolist()):
        if is_active and run_start is None:
            run_start = frame_index
        elif not is_active and run_start is not None:
            runs.append(SpeechRegion(run_start * frame_ms, min(frame_index * frame_ms, duration_ms)))
            run_start = None
    if run_start is not None:
        runs.append(SpeechRegion(run_start * frame_ms, duration_ms))
    return [run for run in runs if run.end_ms > run.start_ms]


def _merge_regions(regions: Sequence[SpeechRegion], merge_if_gap_below_ms: int) -> list[SpeechRegion]:
    merged: list[SpeechRegion] = []
    for region in regions:
        if merged and region.start_ms - merged[-1].end_ms < merge_if_gap_below_ms:
            previous = merged[-1]
            merged[-1] = SpeechRegion(previous.start_ms, max(previous.end_ms, region.end_ms))
        else:
            merged.append(region)
    return merged


@dataclass(frozen=True)
class ChunkPlan:
    index: int
    start_ms: int
    end_ms: int

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


def plan_chunks(regions: Sequence[SpeechRegion], max_chunk_ms: int) -> list[ChunkPlan]:
    """Splits each region into near-equal contiguous chunks no longer than max_chunk_ms."""
    plans: list[ChunkPlan] = []
    for region in regions:
        length = region.end_ms - region.start_ms
        piece_count = max(1, math.ceil(length / max_chunk_ms))
        piece_length = math.ceil(length / piece_count)
        start = region.start_ms
        while start < region.end_ms:
            end = min(start + piece_length, region.end_ms)
            plans.append(ChunkPlan(index=len(plans), start_ms=start, end_ms=end))
            start = end
    return plans


def chunk_offset_to_original_ms(chunk_start_ms: int, chunk_end_ms: int, chunk_relative_ms: int) -> int:
    """Maps a provider timestamp (relative to the chunk) to the original timeline, clamped to the chunk."""
    return min(max(chunk_start_ms + chunk_relative_ms, chunk_start_ms), chunk_end_ms)


def write_wav_slice(path: Path, pcm: PcmAudio, start_ms: int, end_ms: int) -> int:
    """Writes [start_ms, end_ms) of the PCM as a private 16-bit mono WAV file and returns its size."""
    first_sample = start_ms * pcm.sample_rate // 1000
    last_sample = end_ms * pcm.sample_rate // 1000
    payload = pcm.samples[first_sample:last_sample].astype("<i2").tobytes()
    file_descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(file_descriptor, "wb") as raw_file:
        with wave.open(raw_file, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(pcm.sample_rate)
            wav_file.writeframes(payload)
    return path.stat().st_size
