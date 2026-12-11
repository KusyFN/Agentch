"""Pluggable speaker diarization.

v0.1 ships no real diarizer. When none is configured, every segment keeps
speaker_label NULL ("unknown") and the recording's diarization_status is
'not_attempted'. A diarizer only groups segments into anonymous clusters; it
never produces names. Clusters become immutable labels A, B, ... in order of
first appearance within one recording.
"""

from __future__ import annotations

import secrets
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Protocol

from agentch.audio import PcmAudio

MAX_SPEAKER_LABELS = 26
SPEAKER_ID_PATTERN = r"^spk_[0-9a-f]{32}$"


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
