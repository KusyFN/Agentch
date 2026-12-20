"""Check a read response before using its original offsets as evidence for a quote."""

from __future__ import annotations

import re
from typing import Any

from agentch.intake import AUDAY_FILENAME_BASIS
from agentch.recording_clock import CLOCK_BASIS_ADMIN
from agentch.timeutil import parse_aware_timestamp, to_ms

_KNOWN_CLOCKS = {"device_recorded_at", CLOCK_BASIS_ADMIN, AUDAY_FILENAME_BASIS}


def _milliseconds(value: str) -> int:
    if not isinstance(value, str):
        raise ValueError("missing recording timestamp")
    moment = parse_aware_timestamp(value)
    if moment is None or moment.microsecond % 1000:
        raise ValueError("invalid recording timestamp")
    return to_ms(moment)


def checked_quote(
    item: dict[str, Any], recorded_at: str | None, *, day_bounds: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Bind current text to its revision. A cleared correction may leave history on machine text."""
    transcript = item["transcript"]
    revision = transcript["evidence_ref"]
    version = transcript["version"]
    if transcript["source"] != "current" or transcript["superseded"] is not False:
        raise ValueError("superseded transcript")
    if revision is None:
        if transcript["kind"] != "machine_transcript" or version is not None:
            raise ValueError("missing correction")
    elif (transcript["kind"] != "human_correction" or type(version) is not int or version < 1
          or type(transcript["history_version"]) is not int or transcript["history_version"] != version
          or not revision.endswith(f"/revisions/{version}")):
        raise ValueError("inconsistent correction")
    return checked_source(item["citation"], recorded_at, item, revision, day_bounds=day_bounds)


def checked_source(
    citation: dict[str, Any], recorded_at: str | None, timing: dict[str, Any], revision: str | None,
    *, day_bounds: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """The chunk can enclose a shorter segment. Its start is never a word-level timestamp."""
    rid, sid = citation["recording_id"], citation["segment_id"]
    start, end = citation["start_ms"], citation["end_ms"]
    expected = f"agentch:{rid}/segments/{sid}"
    if (not re.fullmatch("rec_[0-9a-f]{32}", rid) or type(sid) is not int or sid < 1
            or type(start) is not int or type(end) is not int or not 0 <= start < end
            or citation["ref"] != f"{expected}@{start}-{end}ms"
            or revision is not None and not re.fullmatch(rf"{expected}/revisions/[1-9][0-9]*", revision)):
        raise ValueError("invalid citation")
    window = timing["spoken_within"]
    basis = timing["time_basis"]
    if timing["time_precision"] != "chunk" or timing["spoken_at"] != window["start"]:
        raise ValueError("invalid speech precision")
    if recorded_at is None:
        if day_bounds is not None or basis != "unknown" or window["start"] is not None or window["end"] is not None:
            raise ValueError("unknown recording clock")
    else:
        if basis not in _KNOWN_CLOCKS:
            raise ValueError("inconsistent recording clock")
        origin = _milliseconds(recorded_at)
        # Older archives can lack a chunk row. Keep null times null in recording-scoped answers.
        if window["start"] is not None or window["end"] is not None:
            left, right = _milliseconds(window["start"]), _milliseconds(window["end"])
            if not left <= origin + start < origin + end <= right:
                raise ValueError("citation outside the transcription chunk")
            if day_bounds is not None and not day_bounds[0] <= left < right <= day_bounds[1]:
                raise ValueError("chunk outside requested day")
        elif day_bounds is not None:
            raise ValueError("missing chunk time for dated quote")
    return {"ref": citation["ref"], "recording_id": rid, "segment_id": sid,
            "start_ms": start, "end_ms": end, "recorded_at": recorded_at,
            "spoken_within": {"start": window["start"], "end": window["end"]},
            "time_basis": basis, "time_precision": "chunk", "evidence_ref": revision}
