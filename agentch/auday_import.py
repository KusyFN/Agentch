"""Fallback import of an Auday batch-export ZIP through the authenticated ingest API.

The officially documented export is a ZIP with one M4A file per hour. There is no
documented filename or metadata contract, so this importer never derives a date or
time from member names: every recording is sent without `recorded_at` (its recording
time then stays unknown; the server keeps its receive time only as `received_at`)
unless the operator supplies an explicit mapping.

Safety rules:
- The archive is never extracted with archive-controlled paths. Each accepted member
  is streamed into a fixed, generated filename inside a private (0700) temporary
  directory that is removed afterwards.
- Member count, per-member size and total decompressed size are bounded, and sizes
  are enforced on the bytes actually read, not only on the declared header sizes.
- Non-M4A members, directories, symlinks and encrypted members are skipped.
- Member names appear in the report only after sanitization.

This is a manual fallback. It is not evidence of unattended operation or of
physical-device compatibility.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import shutil
import stat
import tempfile
import unicodedata
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

DEFAULT_MAX_MEMBERS = 500
DEFAULT_MAX_MEMBER_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 8 * 1024 * 1024 * 1024
AUDIO_SUFFIXES = (".m4a",)
_CHUNK = 1024 * 1024
_MAX_REPORT_NAME = 120
_IDEMPOTENCY_PREFIX = "auday-zip:sha256:"
# Decoder failures for a corrupt member: reject that member only, keep earlier receipts.
_MEMBER_READ_ERRORS = (
    zipfile.BadZipFile,
    OSError,
    NotImplementedError,
    RuntimeError,
    zlib.error,
    EOFError,
    lzma.LZMAError,
)
_IMPORTED_STATUSES = ("uploaded", "duplicate")


class ImportAborted(Exception):
    """The whole archive was refused before any upload (limits, unreadable ZIP, bad mapping)."""


@dataclass(frozen=True)
class ImportLimits:
    max_members: int = DEFAULT_MAX_MEMBERS
    max_member_bytes: int = DEFAULT_MAX_MEMBER_BYTES
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES

    def __post_init__(self) -> None:
        if min(self.max_members, self.max_member_bytes, self.max_total_bytes) <= 0:
            raise ValueError("import limits must be positive")


@dataclass
class ImportReport:
    archive: str
    entries: list[dict[str, Any]] = field(default_factory=list)
    unused_mapping_keys: list[str] = field(default_factory=list)
    aborted: str | None = None

    def add(self, name: str, status: str, **details: Any) -> None:
        self.entries.append({"member": sanitize_name(name), "status": status, **details})

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.entries:
            counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        return counts

    @property
    def ok(self) -> bool:
        return self.aborted is None and not any(e["status"] in ("failed", "rejected") for e in self.entries)

    def as_dict(self) -> dict[str, Any]:
        return {
            "archive": sanitize_name(self.archive),
            "source": "auday",
            "summary": self.summary(),
            "entries": self.entries,
            "unused_mapping_keys": [sanitize_name(k) for k in self.unused_mapping_keys],
            "aborted": self.aborted,
            "note": (
                "Fallback import only; not evidence of unattended or physical-device compatibility. "
                "Recordings without a user-supplied mapping have unknown recording time."
            ),
        }


def sanitize_name(name: str) -> str:
    """Makes an untrusted name safe to print: no control/format/bidi characters, bounded length."""
    cleaned = "".join(
        "?" if unicodedata.category(ch).startswith(("C", "Z")) and ch != " " else ch for ch in name
    )
    if len(cleaned) > _MAX_REPORT_NAME:
        cleaned = cleaned[: _MAX_REPORT_NAME - 3] + "..."
    return cleaned or "?"


def load_timestamp_mapping(path: Path) -> dict[str, str]:
    """Reads an operator-supplied JSON object {member name: ISO 8601 timestamp with UTC offset}."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ImportAborted(f"timestamp mapping is unreadable: {type(exc).__name__}") from exc
    if not isinstance(raw, dict):
        raise ImportAborted("timestamp mapping must be a JSON object of member name -> timestamp")
    mapping: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(value, str):
            raise ImportAborted(f"timestamp for {sanitize_name(key)!r} must be a string")
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ImportAborted(f"timestamp for {sanitize_name(key)!r} is not ISO 8601") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ImportAborted(f"timestamp for {sanitize_name(key)!r} must include a UTC offset")
        mapping[key] = value
    return mapping


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    return stat.S_ISLNK(info.external_attr >> 16)


def import_auday_zip(
    zip_path: Path,
    client: httpx.Client,
    token: str,
    *,
    limits: ImportLimits = ImportLimits(),
    timestamps: dict[str, str] | None = None,
) -> ImportReport:
    """Uploads each M4A member as source=auday. `client` must already carry the API base URL."""
    timestamps = dict(timestamps or {})
    report = ImportReport(archive=zip_path.name)
    try:
        archive = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as exc:
        report.aborted = f"archive unreadable: {type(exc).__name__}"
        return report

    with archive:
        members = archive.infolist()
        if len(members) > limits.max_members:
            report.aborted = f"archive has {len(members)} entries; limit is {limits.max_members}"
            return report
        declared_total = sum(info.file_size for info in members if not info.is_dir())
        if declared_total > limits.max_total_bytes:
            report.aborted = f"declared decompressed size {declared_total} exceeds {limits.max_total_bytes} bytes"
            return report

        seen_names = {info.filename for info in members}
        report.unused_mapping_keys = sorted(k for k in timestamps if k not in seen_names)

        workdir = Path(tempfile.mkdtemp(prefix="agentch-auday-import-"))  # mode 0700
        try:
            _import_members(archive, members, workdir, client, token, limits, timestamps, report)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
    return report


def _import_members(
    archive: zipfile.ZipFile,
    members: list[zipfile.ZipInfo],
    workdir: Path,
    client: httpx.Client,
    token: str,
    limits: ImportLimits,
    timestamps: dict[str, str],
    report: ImportReport,
) -> None:
    total_read = 0
    seen_digests: dict[str, tuple[str, dict[str, Any]]] = {}  # sha256 -> (first name, its receipt)
    staged = workdir / "member.m4a"  # fixed name; archive paths never reach the filesystem
    for index, info in enumerate(members):
        name = info.filename
        if info.is_dir():
            continue
        if _is_symlink(info):
            report.add(name, "skipped", reason="symlink")
            continue
        if not name.lower().endswith(AUDIO_SUFFIXES):
            report.add(name, "skipped", reason="not_m4a")
            continue
        if info.flag_bits & 0x1:
            report.add(name, "skipped", reason="encrypted")
            continue
        if info.file_size > limits.max_member_bytes:
            report.add(name, "rejected", reason="member_too_large", bytes=info.file_size)
            continue
        if info.file_size == 0:
            report.add(name, "skipped", reason="empty")
            continue

        digest = hashlib.sha256()
        size = 0
        too_large = ""
        try:
            with archive.open(info) as source, staged.open("wb") as target:
                while chunk := source.read(_CHUNK):
                    size += len(chunk)
                    if size > limits.max_member_bytes:
                        too_large = "member_too_large"
                        break
                    if total_read + size > limits.max_total_bytes:
                        too_large = "archive_total_too_large"
                        break
                    digest.update(chunk)
                    target.write(chunk)
        except _MEMBER_READ_ERRORS as exc:
            report.add(name, "rejected", reason=f"unreadable_member:{type(exc).__name__}")
            continue
        if too_large == "archive_total_too_large":
            report.add(name, "rejected", reason=too_large)
            report.aborted = "total decompressed size limit reached; remaining members were not read"
            return
        if too_large:
            report.add(name, "rejected", reason=too_large)
            continue
        total_read += size

        sha256 = digest.hexdigest()
        if sha256 in seen_digests:
            first_name, first = seen_digests[sha256]
            first_status = first["status"]
            extra: dict[str, Any] = {}
            if name in timestamps:
                extra["mapping_applied"] = False
            if first_status in _IMPORTED_STATUSES:
                report.add(
                    name, "duplicate_in_archive", sha256=sha256, same_as=sanitize_name(first_name),
                    first_status=first_status, recording_id=first.get("recording_id"), **extra,
                )
            else:
                # The first copy was not imported (failed / unknown outcome). Do not retry the
                # same bytes in this run and do not present this member as imported.
                report.add(
                    name, "repeat_not_uploaded", sha256=sha256, same_as=sanitize_name(first_name),
                    first_status=first_status, first_reason=first.get("reason"), **extra,
                )
            continue

        _upload_member(name, index, sha256, size, staged, client, token, timestamps, report)
        seen_digests[sha256] = (name, report.entries[-1])
        if report.aborted:
            return


def _upload_member(
    name: str,
    index: int,
    sha256: str,
    size: int,
    staged: Path,
    client: httpx.Client,
    token: str,
    timestamps: dict[str, str],
    report: ImportReport,
) -> None:
    """Uploads one staged member and appends exactly one receipt entry."""
    recorded_at = timestamps.get(name)
    form = {"source": "auday", "model": "agentch-auday-zip-import"}
    if recorded_at is not None:
        form["recorded_at"] = recorded_at
    headers = {"Authorization": f"Bearer {token}", "Idempotency-Key": f"{_IDEMPOTENCY_PREFIX}{sha256}"}
    try:
        with staged.open("rb") as audio:
            response = client.post(
                "/v1/audio/transcriptions",
                data=form,
                files={"file": (f"auday-{index:04d}.m4a", audio, "audio/mp4")},
                headers=headers,
            )
    except httpx.HTTPError as exc:
        # Outcome unknown: the server may or may not have stored it.
        report.add(name, "failed", reason=f"http_error:{type(exc).__name__}", sha256=sha256)
        return
    if response.status_code in (401, 403):
        report.add(name, "failed", reason=f"auth_{response.status_code}", sha256=sha256)
        report.aborted = "ingest token was refused; remaining members were not uploaded"
        return
    if response.status_code != 202:
        report.add(name, "failed", reason=f"http_{response.status_code}:{_error_code(response)}", sha256=sha256)
        return
    try:
        job = response.json()["agentch"]
        recording_id, duplicate, status = str(job["recording_id"]), bool(job["duplicate"]), str(job["status"])
    except (ValueError, KeyError, TypeError):
        report.add(name, "failed", reason="unexpected_response", sha256=sha256)
        return
    details: dict[str, Any] = {
        "sha256": sha256,
        "bytes": size,
        "recording_id": sanitize_name(recording_id),
        "job_status": sanitize_name(status),
    }
    if duplicate:
        # The server deduplicated by Idempotency-Key and kept the existing recording's
        # metadata; a newly supplied recorded_at was NOT applied.
        details["time_basis"] = "existing_recording_unchanged"
        details["recorded_at"] = None
        if recorded_at is not None:
            details["supplied_recorded_at"] = recorded_at
            details["mapping_applied"] = False
        report.add(name, "duplicate", **details)
        return
    details["time_basis"] = "user_mapping" if recorded_at is not None else "unknown"
    details["recorded_at"] = recorded_at
    if recorded_at is not None:
        details["mapping_applied"] = True
    report.add(name, "uploaded", **details)


def _error_code(response: httpx.Response) -> str:
    try:
        return sanitize_name(str(response.json()["detail"]["code"]))
    except (ValueError, KeyError, TypeError):
        return "unknown"
