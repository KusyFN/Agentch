"""Read one entire completion at a time through the separate, read-only feed.

The caller owns a dedicated HTTP client (trusted base URL, finite timeouts). Cursors
are opaque. Do not pass response bodies or credentials to a logger or an exception.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import httpx

from agentch.textutil import UNTRUSTED_CONTENT_NOTICE
from agentch.transcript_feed import (
    DEFAULT_PAGE_TEXT_BYTES, MAX_PAGE_TEXT_BYTES, MAX_VALIDITY_SOURCES, MIN_PAGE_TEXT_BYTES,
)

_PATH = "/v1/feed/transcripts"
Json = dict[str, Any]


class SyncError(Exception):
    """The read did not establish a new checkpoint. Messages contain no remote text."""


class CursorLost(SyncError):
    """The server explicitly rejected the identity or position of an old event."""


class SourceChanged(SyncError):
    """A new snapshot is needed before this source can be used."""


def _require(valid: bool) -> None:
    if not valid:
        raise SyncError("inconsistent feed response")


def _status(row: Json) -> None:
    _require(bool(re.fullmatch(r"tfe_[0-9a-f]{32}", row["source_id"])))
    if row["state"] == "available":
        _require(bool(re.fullmatch(r"tfv_[0-9a-f]{32}", row["source_version"])))
    else:
        _require(row["state"] in {"erased", "unavailable", "unknown"} and row["source_version"] is None)


def _fields(row: Json, keys: str) -> Json:
    """Copy only documented scalar fields. Future server extensions need an explicit review."""
    result = {key: row[key] for key in keys.split()}
    _require(all(value is None or isinstance(value, (str, int)) for value in result.values()))
    return result


def _speaker(row: Json) -> Json:
    return _fields(row, "label display_name status speaker_id relation_to_owner")


def _person(row: Json) -> Json | None:
    person = row["confirmed_person"]
    return None if person is None else _fields(person, "kind person_id display_name")


def _recording(row: Json) -> Json:
    return {
        **_fields(row, "source status received_at transcribed_at duration_ms speech_ms time_basis "
                       "clock_revision diarization_status segment_count segments_erased_individually"),
        "recording_time": _fields(row["recording_time"], "source_start source_end source_end_basis "
                                  "end_input_basis source_utc_offset trust basis received_at measured_duration_ms"),
        "transcription": _fields(row["transcription"], "provider model"),
        "transcript_erasure": _fields(row["transcript_erasure"], "erased erased_at"),
        "speakers": [{**_speaker(slot), "confirmed_person": _person(slot)} for slot in row["speakers"]],
    }


def _segment(part: Json) -> Json:
    timing, hint = part["speech_time"], part["chunk_speaker"]
    return {
        **_fields(part, "segment_id chunk_index start_ms end_ms"),
        "speech_time": {
            **_fields(timing, "spoken_at time_basis time_precision"),
            "spoken_within": _fields(timing["spoken_within"], "start end"),
        },
        "speaker": _speaker(part["speaker"]),
        "confirmed_person": _person(part),
        "chunk_speaker": None if hint is None else _fields(hint, "scope chunk_index ordinal key source identity"),
        "transcript": _fields(part["transcript"], "kind source version corrected_at evidence_ref "
                              "superseded history_version"),
    }


@dataclass(frozen=True)
class Completion:
    source_id: str
    recording_id: str = field(repr=False)
    version: str | None
    state: str
    replay_cursor: str
    position: str
    payload: Json | None = field(repr=False)


class FeedClient:
    def __init__(self, client: httpx.Client, token: str, max_text_bytes: int = DEFAULT_PAGE_TEXT_BYTES):
        if not MIN_PAGE_TEXT_BYTES <= max_text_bytes <= MAX_PAGE_TEXT_BYTES:
            raise ValueError("invalid page budget")
        self._client = client
        self._token = token
        self._budget = max_text_bytes

    def _read(self, suffix: str, **params: Any) -> Json:
        try:
            response = self._client.get(
                _PATH + suffix, headers={"Authorization": f"Bearer {self._token}"},
                params=params, follow_redirects=False,
            )
            if response.status_code == 409 and response.json()["detail"]["code"] in {
                "cursor_ahead_of_feed", "cursor_event_mismatch",
            }:
                raise CursorLost("feed checkpoint no longer present")
            if response.status_code != 200:
                raise SyncError(f"feed read failed (HTTP {response.status_code})")
            result = response.json()
            _require(isinstance(result, dict))
            return result
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            raise SyncError("feed request or decoding failed") from None

    def head(self) -> Json:
        head = self._read("/head")
        _require(bool(re.fullmatch(r"tff_[0-9a-f]{32}", head["feed_id"])))
        _require(all(isinstance(head[k], str) and head[k] for k in ("activation_cursor", "head_cursor")))
        _require(type(head["events_since_activation"]) is int and head["events_since_activation"] >= 0)
        return head

    def validity(self, feed_id: str, ids: list[str]) -> list[Json]:
        _require(1 <= len(ids) <= MAX_VALIDITY_SOURCES)
        body = self._read("/validity", source_ids=",".join(ids))
        rows = body["sources"]
        _require(body["feed_id"] == feed_id and [s["source_id"] for s in rows] == ids)
        for row in rows:
            _status(row)
        return rows

    def completion(self, feed_id: str, start: str) -> Completion:
        """If a correction races pagination, throw away *all* pages, including earlier segments."""
        cursor = start
        seen: set[str] = set()
        segments: list[Json] = []
        ids: set[int] = set()
        pending: list[str] = []
        chars = 0
        identity = None
        while True:
            _require(cursor not in seen)
            seen.add(cursor)
            page = self._read("", cursor=cursor, limit=1, max_text_bytes=self._budget)
            _require(page["feed_id"] == feed_id and page["cursor"] == cursor and len(page["items"]) == 1)
            item = page["items"][0]
            _status(item)
            position = item["position"]
            _require(isinstance(position, str) and bool(position) and position == page["next_cursor"])
            _require(position not in seen and item["replay_cursor"] == start)
            _require(item["continued"] is (cursor != start) and type(item["complete"]) is bool)
            _require(bool(re.fullmatch(r"rec_[0-9a-f]{32}", item["recording_id"])))
            current = item["source_id"], item["source_version"], item["recording_id"], item["state"]
            if identity is not None and current != identity:
                raise SourceChanged("source changed during pagination")
            identity = current
            if item["state"] != "available":
                _require(item["complete"] and not item["segments"] and item["state"] != "unknown")
                return Completion(item["source_id"], item["recording_id"], None, item["state"], start, position, None)
            page_bytes = 0
            for part in item["segments"]:
                segment = _segment(part)
                text = part["text"]
                _require(isinstance(text, str) and part["text_bytes"] == len(text.encode("utf-8")))
                page_bytes += part["text_bytes"]
                _require(not part["text_restarted"] and part["text_offset"] == chars)
                if not pending:
                    total = part["text_total_chars"]
                    _require(segment["segment_id"] not in ids)
                    if segments:
                        previous = segments[-1]
                        _require((previous["start_ms"], previous["segment_id"]) <
                                 (segment["start_ms"], segment["segment_id"]))
                    ids.add(segment["segment_id"])
                    segments.append(segment)
                _require(segments[-1] == segment and total == part["text_total_chars"])
                pending.append(text)
                chars += len(text)
                _require(chars <= total and part["text_final"] is (chars == total))
                if part["text_final"]:
                    segments[-1]["text"] = "".join(pending)
                    pending.clear()
                    chars = 0
            _require(page_bytes == page["page"]["text_bytes"] and page_bytes <= self._budget)
            if item["complete"]:
                break
            _require(page["has_more"] is True and bool(item["segments"]) and (not pending or page_bytes > 0))
            cursor = position
        _require(not pending and len(segments) == item["recording"]["segment_count"])
        payload = {
            **_fields(item, "source_id source_version recording_id completed_at"),
            "recording": _recording(item["recording"]),
            "segments": segments,
            "watch_marks": None,  # No raw Watch marks are stored in the archive.
            "content_notice": UNTRUSTED_CONTENT_NOTICE,
        }
        return Completion(item["source_id"], item["recording_id"], item["source_version"], item["state"],
                          start, position, payload)
