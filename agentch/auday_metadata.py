"""Read-only preflight of a deliberately reviewed local Auday metadata projection.

Scope (retrieval/verification only):
- Input is ONE local JSON file the operator produced and reviewed, shaped like the
  public auday-skill fixture record fields (our `schemaVersion` 1 and `data` list of records
  with stable `id`, `kind`, optional timezone-aware `start`/`end`, `timeZone`,
  `sourceIDs`, `status`, `revision`). That shape comes from the public skill docs and
  its synthetic fixture generator; it is NOT a verified contract for any native app
  export or device. Files without an explicit `schemaVersion` are refused.
- No network, no database, no archive access, no audio. Nothing is written.
- Bodies (text, titles, names) are never printed. Only ids, kinds, timestamps,
  source ids, status and revision of verified records, plus counts.
- `highlight` is an AI-generated record. It is never treated as, or converted into,
  a raw Watch mark. Fields that look like raw marks, speaker/voice labels, location
  or health data are refused rather than guessed at.
- Matching to an Agentch clip and applying metadata are NOT implemented. Time-only
  or filename-only matching is out of scope by design.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

SCHEMA_VERSION = 1
DEFAULT_MAX_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_RECORDS = 10_000
MAX_SOURCE_IDS = 256
KNOWN_KINDS = ("transcript", "highlight", "summary", "reflection", "memory")
SUPPORTED_KINDS = ("transcript", "highlight")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_TZ_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+-]*(/[A-Za-z0-9_+-]+){0,2}")
_NATIVE_FILENAME_RE = re.compile(
    r"auday_(?P<day>20[0-9]{2}-[0-9]{2}-[0-9]{2})_"
    r"(?P<hh>[0-9]{2})-(?P<mm>[0-9]{2})-(?P<ss>[0-9]{2})\.(?P<ms>[0-9]{3})Z_"
    r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\.wav"
)
# Refused instead of interpreted: no documented contract for these in the projection.
_REFUSED_FIELD_RE = re.compile(r"mark|tap|speaker|voice|location|latitude|longitude|gps|health|heart", re.I)


def auday_filename_time_candidate(basename: str) -> datetime | None:
    """Exact, observed Auday WAV basename recognizer. A candidate, never a trusted clock."""
    match = _NATIVE_FILENAME_RE.fullmatch(basename)
    if not match:
        return None
    fields = match.groupdict()
    try:
        instant = datetime.fromisoformat("{day}T{hh}:{mm}:{ss}.{ms}+00:00".format(**fields))
    except ValueError:
        return None
    return instant.astimezone(timezone.utc)


class PreflightAborted(Exception):
    """The whole file was refused (unreadable, too large, wrong envelope)."""


@dataclass
class PreflightReport:
    verified: dict[str, dict[str, Any]] = field(default_factory=dict)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    conflicts: set[str] = field(default_factory=set)
    duplicates: int = 0
    unsupported_kinds: dict[str, int] = field(default_factory=dict)
    records: int = 0

    @property
    def ok(self) -> bool:
        return not self.rejected and not self.conflicts

    def as_dict(self) -> dict[str, Any]:
        verified = [v for k, v in self.verified.items() if k not in self.conflicts]
        by_kind: dict[str, int] = {}
        for entry in verified:
            by_kind[entry["kind"]] = by_kind.get(entry["kind"], 0) + 1
        return {
            "source": "auday-projection",
            "schema_version": SCHEMA_VERSION,
            "stages": {"retrieval": "verified_local_projection", "matching": "not_implemented", "applying": "not_implemented"},
            "supported_kinds": list(SUPPORTED_KINDS),
            "counts": {
                "records": self.records,
                "verified_by_kind": by_kind,
                "recognized_not_supported_by_kind": self.unsupported_kinds,
                "rejected": len(self.rejected),
                "conflicting_ids": len(self.conflicts),
                "exact_duplicates": self.duplicates,
            },
            "verified": verified,
            "rejected": self.rejected,
            "conflicting_ids": sorted(self.conflicts),
            "note": (
                "Read-only preflight of a reviewed local projection; not a native export or device contract. "
                "Highlights are AI-generated, not raw Watch marks. No clip matching or applying was done."
            ),
        }


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _refuse_constant(_: str) -> Any:
    raise ValueError("non-finite number")


def load_projection(path: Path, max_bytes: int = DEFAULT_MAX_BYTES) -> Any:
    try:
        with path.open("rb") as fh:
            raw = fh.read(max_bytes + 1)
    except OSError as exc:
        raise PreflightAborted(f"input unreadable: {type(exc).__name__}") from exc
    if len(raw) > max_bytes:
        raise PreflightAborted(f"input exceeds {max_bytes} bytes")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_dup_keys, parse_constant=_refuse_constant)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise PreflightAborted(f"input is not strict JSON: {type(exc).__name__}") from exc


def _parse_time(value: Any) -> datetime:
    if not isinstance(value, str) or "T" not in value:
        raise ValueError("not_iso_datetime")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp_without_offset")
    return parsed


def _verify(record: Any) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Returns (id, reason, projection). projection is None for rejected or unsupported records."""
    if not isinstance(record, dict):
        return None, "not_object", None
    rid = record.get("id")
    if not isinstance(rid, str) or not _ID_RE.fullmatch(rid):
        return None, "invalid_id", None
    if any(_REFUSED_FIELD_RE.search(key) for key in record):
        return rid, "refused_field", None
    kind = record.get("kind")
    if not isinstance(kind, str) or kind not in KNOWN_KINDS:
        return rid, "unknown_kind", None
    if kind not in SUPPORTED_KINDS:
        return rid, None, None

    out: dict[str, Any] = {"id": rid, "kind": kind}
    try:
        start = _parse_time(record["start"]) if record.get("start") is not None else None
        end = _parse_time(record["end"]) if record.get("end") is not None else None
    except ValueError as exc:
        return rid, f"bad_time:{exc}" if str(exc) in ("not_iso_datetime", "timestamp_without_offset") else "bad_time", None
    if start and end and end < start:
        return rid, "end_before_start", None
    tz = record.get("timeZone")
    if tz is not None:
        if not isinstance(tz, str) or not _TZ_RE.fullmatch(tz):
            return rid, "invalid_time_zone", None
        try:
            zone = ZoneInfo(tz)
        except (ZoneInfoNotFoundError, ValueError):
            return rid, "unknown_time_zone", None
        for stamp in (start, end):
            if stamp is not None and stamp.astimezone(zone).utcoffset() != stamp.utcoffset():
                return rid, "offset_disagrees_with_time_zone", None
    source_ids = record.get("sourceIDs")
    if source_ids is not None:
        if (
            not isinstance(source_ids, list)
            or len(source_ids) > MAX_SOURCE_IDS
            or not all(isinstance(s, str) and _ID_RE.fullmatch(s) for s in source_ids)
            or len(set(source_ids)) != len(source_ids)
        ):
            return rid, "invalid_source_ids", None
    status = record.get("status")
    if status is not None and (not isinstance(status, str) or not _ID_RE.fullmatch(status)):
        return rid, "invalid_status", None
    revision = record.get("revision")
    if revision is not None and (isinstance(revision, bool) or not isinstance(revision, int) or revision < 0):
        return rid, "invalid_revision", None
    # Exact strings preserved; never normalized or re-zoned.
    out.update(
        start=record.get("start"), end=record.get("end"), timeZone=tz,
        sourceIDs=source_ids, status=status, revision=revision,
    )
    if kind == "highlight":
        out["evidence"] = "ai_generated_highlight_not_raw_watch_mark"
    return rid, None, out


def preflight(document: Any, max_records: int = DEFAULT_MAX_RECORDS) -> PreflightReport:
    if not isinstance(document, dict) or "schemaVersion" not in document:
        raise PreflightAborted("missing schemaVersion; unspecified native exports are not accepted")
    if document.get("projection") != "agentch-auday-metadata":
        raise PreflightAborted("missing Agentch metadata projection marker; native exports are not accepted")
    version = document["schemaVersion"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise PreflightAborted(f"unsupported schemaVersion; only {SCHEMA_VERSION} is accepted")
    data = document.get("data")
    if not isinstance(data, list):
        raise PreflightAborted("data must be a list of records")
    if len(data) > max_records:
        raise PreflightAborted(f"{len(data)} records exceeds limit {max_records}")

    report = PreflightReport(records=len(data))
    for index, record in enumerate(data):
        rid, reason, projection = _verify(record)
        if reason is not None:
            report.rejected.append({"index": index, "id": rid, "reason": reason})
            continue
        if projection is None:
            kind = record["kind"]
            report.unsupported_kinds[kind] = report.unsupported_kinds.get(kind, 0) + 1
            continue
        previous = report.verified.get(rid)
        if previous is None:
            report.verified[rid] = projection
        elif previous == projection:
            report.duplicates += 1
        else:
            report.conflicts.add(rid)  # never pick a winner
    return report
