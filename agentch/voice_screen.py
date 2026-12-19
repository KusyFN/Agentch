"""Conservative, offline query gate for a single bounded comparison span.

Rejection affects only the optional speaker suggestion. Never trim or discard
recording data, change transcription, or treat a passing screen as proof of identity.
The signal heuristics are provisional, not an SNR or calibrated overlap estimate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from agentch.audio import PcmAudio, TARGET_SAMPLE_RATE
from agentch.diarization import (
    MAX_DIARIZATION_TURNS, MAX_RAW_SPEAKER_INDEX, MIN_SPEAKER_COVERAGE, DiarizationError,
    DiarizationTurn, normalize_pcm,
)
from agentch.voice_embedding import FRAME_MS, MAX_SPAN_MS, MIN_SPAN_MS, SILENCE_DBFS
from agentch.voice_match_preview import MIN_SPEECH_MS, SpanQuality

# Abstain on sustained clipping, a high noise floor relative to speech, or predominantly
# rapid sign changes. A clean but very uniform signal may also be held for review.
_MAX_CLIPPED_FRACTION = 0.005
_MAX_FLOOR_RATIO = 0.20
_MAX_ACTIVE_CROSSING_RATE = 0.30
_FRAME_SAMPLES = TARGET_SAMPLE_RATE * FRAME_MS // 1000

ScreenCode = Literal[
    "eligible", "invalid_audio", "clipped", "insufficient_speech", "noisy", "detector_failed",
    "invalid_turns", "overlap", "multiple_speakers",
]


class TurnDetector(Protocol):
    """One local call. Times are half-open milliseconds relative to the input waveform."""

    def detect(self, pcm: PcmAudio) -> Sequence[DiarizationTurn]: ...


@dataclass(frozen=True)
class VoiceScreen:
    code: ScreenCode
    quality: SpanQuality | None = None


def _signal(samples: np.ndarray) -> ScreenCode:
    if np.count_nonzero(np.abs(samples) >= 0.999) > len(samples) * _MAX_CLIPPED_FRACTION:
        return "clipped"
    frames = samples[:len(samples) // _FRAME_SAMPLES * _FRAME_SAMPLES].reshape(-1, _FRAME_SAMPLES)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    active = rms >= 10 ** (SILENCE_DBFS / 20)
    if np.count_nonzero(active) * FRAME_MS < MIN_SPEECH_MS:
        return "insufficient_speech"
    floor, high = np.quantile(rms, [0.10, 0.90])
    crossings = np.mean(np.diff(np.signbit(frames[active]), axis=1), axis=1)
    if floor >= high * _MAX_FLOOR_RATIO or np.median(crossings) >= _MAX_ACTIVE_CROSSING_RATE:
        return "noisy"
    return "eligible"


def screen_span(pcm: PcmAudio, detector: TurnDetector) -> VoiceScreen:
    """Check 3–15 seconds of 16 kHz mono PCM before opening any reference vectors."""
    try:
        samples = normalize_pcm(pcm, max_samples=MAX_SPAN_MS * TARGET_SAMPLE_RATE // 1000)
    except DiarizationError:
        return VoiceScreen("invalid_audio")
    duration = pcm.duration_ms
    if duration < MIN_SPAN_MS:
        return VoiceScreen("invalid_audio")
    decision = _signal(samples)
    if decision != "eligible":
        return VoiceScreen(decision)
    try:
        turns = detector.detect(pcm)
    except DiarizationError:
        return VoiceScreen("detector_failed")
    if not isinstance(turns, Sequence) or len(turns) > MAX_DIARIZATION_TURNS:
        return VoiceScreen("invalid_turns")
    last_start = last_end = speech_ms = 0
    speaker = None
    for turn in turns:
        if (not isinstance(turn, DiarizationTurn)
                or any(type(v) is not int for v in (turn.start_ms, turn.end_ms, turn.speaker))
                or not 0 <= turn.speaker <= MAX_RAW_SPEAKER_INDEX
                or not last_start <= turn.start_ms < turn.end_ms <= duration):
            return VoiceScreen("invalid_turns")
        if turn.start_ms < last_end:
            return VoiceScreen("overlap")
        if speaker is not None and speaker != turn.speaker:
            return VoiceScreen("multiple_speakers")
        last_start, last_end, speaker = turn.start_ms, turn.end_ms, turn.speaker
        speech_ms += last_end - last_start
    if speech_ms < max(MIN_SPEECH_MS, MIN_SPEAKER_COVERAGE * duration):
        return VoiceScreen("insufficient_speech")
    return VoiceScreen("eligible", SpanQuality(speech_ms=speech_ms, overlap=False, noisy=False))
