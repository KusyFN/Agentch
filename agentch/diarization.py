"""Pluggable speaker diarization.

The default is no diarizer: every segment keeps speaker_label NULL ("unknown")
and the recording's diarization_status is 'not_attempted'. The optional local
diarizer (agentch.diarizer_sherpa, AGENTCH_DIARIZER=sherpa-onnx) is limited to
short recordings. A diarizer only groups segments into anonymous clusters; it
never produces names, identities or stored embeddings. Clusters become immutable
labels A, B, ... in order of first appearance within one recording.

Alignment is conservative (align_turns_to_spans): a transcript segment gets a
speaker only when exactly one detected speaker intersects it and covers most of
it. Silence, low coverage, overlapping speech or any second speaker in the
segment (even a brief interjection) leave it unknown. Labels are anonymous
clusters, not inferred real-world identities. Segments are never split by text: a provider that returns one segment
per chunk therefore leaves most multi-speaker chunks unknown.
"""

from __future__ import annotations

import math
import secrets
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from agentch.audio import TARGET_SAMPLE_RATE, PcmAudio
# Defined in config (Settings validates it) and re-exported here; avoids an import cycle.
from agentch.config import DIARIZER_MAX_AUDIO_SECONDS_CEILING  # noqa: F401

MAX_SPEAKER_LABELS = 26
SPEAKER_ID_PATTERN = r"^spk_[0-9a-f]{32}$"
# Upper bound on diarizer output for one (<= 300 s) recording; more means a malformed result.
MAX_DIARIZATION_TURNS = 2000
# Raw speaker indices must be small non-negative integers (cluster numbers, not identities).
MAX_RAW_SPEAKER_INDEX = 999
# A turn may end slightly after the decoded audio (model frame rounding); more is malformed.
TURN_END_TOLERANCE_MS = 500
# A segment is labeled only if it intersects exactly one detected speaker, who covers at
# least this share of it. Any second speaker intersecting it, however briefly, means unknown.
MIN_SPEAKER_COVERAGE = 0.6


def new_speaker_id() -> str:
    """Random opaque id for one recording-local speaker slot. Carries no audio or name data."""
    return "spk_" + secrets.token_hex(16)


@dataclass(frozen=True)
class SegmentSpan:
    segment_id: int
    start_ms: int  # original timeline
    end_ms: int


class DiarizationError(Exception):
    pass


class Diarizer(Protocol):
    """name identifies the implementation. An implementation may also define
    max_audio_seconds (int): the worker then skips recordings whose measured length
    exceeds it before decoding anything for diarization."""

    name: str

    def assign(self, pcm: PcmAudio, segments: Sequence[SegmentSpan]) -> Sequence[Hashable | None]:
        """Returns one anonymous cluster key per segment, or None when that segment's speaker is unknown."""
        ...


def assign_stable_labels(cluster_keys: Sequence[Hashable | None]) -> tuple[list[str | None], list[str]]:
    """Maps cluster keys to labels A, B, ... by first appearance. Returns (per-segment labels, used labels)."""
    label_by_key: dict[Hashable, str] = {}
    labels: list[str | None] = []
    for key in cluster_keys:
        if key is None:
            labels.append(None)
            continue
        if key not in label_by_key:
            if len(label_by_key) >= MAX_SPEAKER_LABELS:
                raise DiarizationError(f"more than {MAX_SPEAKER_LABELS} speaker clusters in one recording")
            label_by_key[key] = chr(ord("A") + len(label_by_key))
        labels.append(label_by_key[key])
    return labels, list(label_by_key.values())


@dataclass(frozen=True)
class DiarizationTurn:
    """One diarized speech turn on the original timeline. speaker is an anonymous cluster index."""

    start_ms: int
    end_ms: int
    speaker: int


def normalize_pcm(pcm: PcmAudio, *, max_samples: int) -> np.ndarray:
    """Returns mono 16 kHz float32 samples in [-1, 1) for local inference, after strict checks."""
    samples = pcm.samples
    if pcm.sample_rate != TARGET_SAMPLE_RATE:
        raise DiarizationError(f"diarizer input must be {TARGET_SAMPLE_RATE} Hz")
    if not isinstance(samples, np.ndarray) or samples.ndim != 1 or samples.dtype != np.int16:
        raise DiarizationError("diarizer input must be mono int16 PCM")
    if samples.size == 0:
        raise DiarizationError("diarizer input contains no samples")
    if samples.size > max_samples:
        raise DiarizationError("diarizer input is longer than the diarizer limit")
    return np.ascontiguousarray(samples.astype(np.float32) / np.float32(32768.0))


def validate_turns(
    raw_turns: Iterable[tuple[object, object, object]], *, duration_ms: int, max_turns: int = MAX_DIARIZATION_TURNS
) -> list[DiarizationTurn]:
    """Converts raw (start_s, end_s, speaker) diarizer output into turns, rejecting anything malformed.

    The whole result is rejected (DiarizationError) rather than partially used, so a
    broken model or binding can never produce plausible-looking but wrong labels.
    """
    turns: list[DiarizationTurn] = []
    speakers: set[int] = set()
    for raw in raw_turns:
        if len(turns) >= max_turns:
            raise DiarizationError(f"diarizer returned more than {max_turns} turns")
        start_s, end_s, speaker = raw
        if isinstance(speaker, bool) or not isinstance(speaker, (int, np.integer)):
            raise DiarizationError("diarizer speaker index is not an integer")
        speaker = int(speaker)
        if not 0 <= speaker <= MAX_RAW_SPEAKER_INDEX:
            raise DiarizationError("diarizer speaker index is out of range")
        if isinstance(start_s, bool) or isinstance(end_s, bool):
            raise DiarizationError("diarizer turn time is not a number")
        try:
            start_f, end_f = float(start_s), float(end_s)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raise DiarizationError("diarizer turn time is not a number") from None
        if not (math.isfinite(start_f) and math.isfinite(end_f)):
            raise DiarizationError("diarizer turn time is not finite")
        start_ms, end_ms = round(start_f * 1000), round(end_f * 1000)
        if start_ms < 0 or end_ms <= start_ms:
            raise DiarizationError("diarizer turn has a negative or empty span")
        if start_ms >= duration_ms or end_ms > duration_ms + TURN_END_TOLERANCE_MS:
            raise DiarizationError("diarizer turn lies outside the audio")
        speakers.add(speaker)
        if len(speakers) > MAX_SPEAKER_LABELS:
            raise DiarizationError(f"more than {MAX_SPEAKER_LABELS} speaker clusters in one recording")
        turns.append(DiarizationTurn(start_ms, min(end_ms, duration_ms), speaker))
    turns.sort(key=lambda turn: (turn.start_ms, turn.end_ms, turn.speaker))
    return turns


def align_turns_to_spans(turns: Sequence[DiarizationTurn], spans: Sequence[SegmentSpan]) -> list[int | None]:
    """One anonymous speaker per transcript span, or None when the evidence is not clear.

    A span is labeled only if exactly one detected speaker intersects it and covers
    >= MIN_SPEAKER_COVERAGE of it. Any intersection by a second speaker, even a brief,
    non-overlapping interjection, makes the span unknown; so does overlapping speech.
    Turns that merely touch a span boundary (zero-length intersection) do not count.
    Spans are never split: a transcript segment covering a whole multi-speaker chunk stays unknown.
    """
    keys: list[int | None] = []
    for span in spans:
        length = span.end_ms - span.start_ms
        if length <= 0:
            keys.append(None)
            continue
        clipped: dict[int, list[tuple[int, int]]] = {}
        for turn in turns:
            if turn.start_ms >= span.end_ms:
                break  # turns are sorted by start
            start, end = max(turn.start_ms, span.start_ms), min(turn.end_ms, span.end_ms)
            if end > start:
                clipped.setdefault(turn.speaker, []).append((start, end))
        if len(clipped) != 1:
            keys.append(None)  # silence (no speaker) or any second speaker, however brief
            continue
        ((speaker, intervals),) = clipped.items()
        keys.append(speaker if _union_ms(intervals) >= MIN_SPEAKER_COVERAGE * length else None)
    return keys


def _union_ms(intervals: list[tuple[int, int]]) -> int:
    """Total length of the union of [start, end) intervals (same-speaker turns may overlap)."""
    total = 0
    current_start = current_end = None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                total += current_end - current_start  # type: ignore[operator]
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end is not None:
        total += current_end - current_start  # type: ignore[operator]
    return total
