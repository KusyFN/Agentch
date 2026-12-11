"""Offline tests for `agentch import-auday`. Fixture bytes are generated placeholders, not real M4A audio."""

from __future__ import annotations

import io
import json
import stat
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentch import cli
from agentch.auday_import import ImportLimits, import_auday_zip, sanitize_name

from conftest import Harness


def placeholder(seed: int, size: int = 4096) -> bytes:
    """Fake M4A-looking bytes (ftyp header + filler). Never decoded in these tests."""
    head = b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00M4A isom"
    return head + bytes((seed * 31 + i) % 251 for i in range(size - len(head)))


def make_zip(path: Path, members: list[tuple[str, bytes]], symlink: str | None = None) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members:
            archive.writestr(name, data)
        if symlink:
            info = zipfile.ZipInfo(symlink)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, "/etc/passwd")
    return path


class FakeIngest:
    """Fake HTTP ingest endpoint that dedups by Idempotency-Key, like the real server."""

    def __init__(self, status: int = 202) -> None:
        self.status = status
        self.requests: list[dict[str, Any]] = []
        self.by_key: dict[str, str] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        key = request.headers["Idempotency-Key"]
        self.requests.append({"headers": dict(request.headers), "body": body, "path": request.url.path})
        if self.status != 202:
            return httpx.Response(self.status, json={"detail": {"code": "nope\x1b[31m", "message": "x"}})
        duplicate = key in self.by_key
        recording_id = self.by_key.setdefault(key, f"rec_{len(self.by_key)}")
        return httpx.Response(
            202, json={"agentch": {"recording_id": recording_id, "job_id": "job_x", "status": "queued", "duplicate": duplicate}}
        )


def fake_client(fake: FakeIngest) -> httpx.Client:
    return httpx.Client(base_url="http://agentch.invalid", transport=httpx.MockTransport(fake))


def test_uploads_m4a_as_auday_with_unknown_time_and_skips_other_members(tmp_path: Path) -> None:
    zip_path = make_zip(
        tmp_path / "export.zip",
        [
            ("2026-12-01_10.m4a", placeholder(1)),  # date-like name must NOT become recorded_at
            ("notes.txt", b"hello"),
            ("sub/clip.M4A", placeholder(2)),
            ("copy.m4a", placeholder(1)),
        ],
        symlink="link.m4a",
    )
    fake = FakeIngest()
    with fake_client(fake) as client:
        report = import_auday_zip(zip_path, client, "tok")

    assert len(fake.requests) == 2
    for request in fake.requests:
        assert request["path"] == "/v1/audio/transcriptions"
        assert request["headers"]["authorization"] == "Bearer tok"
        assert request["headers"]["idempotency-key"].startswith("auday-zip:sha256:")
        assert b'name="source"\r\n\r\nauday' in request["body"]
        assert b"recorded_at" not in request["body"]
        assert b"2026-12-01" not in request["body"]  # archive name never sent
    statuses = {e["member"]: (e["status"], e.get("reason")) for e in report.entries}
    assert statuses["notes.txt"] == ("skipped", "not_m4a")
    assert statuses["link.m4a"] == ("skipped", "symlink")
    assert statuses["copy.m4a"][0] == "duplicate_in_archive"
    assert all(e["time_basis"] == "unknown" for e in report.entries if e["status"] == "uploaded")
    assert report.summary() == {"uploaded": 2, "skipped": 2, "duplicate_in_archive": 1}
    assert report.ok


def test_reimport_reports_duplicates(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "e.zip", [("a.m4a", placeholder(1)), ("b.m4a", placeholder(2))])
    fake = FakeIngest()
    with fake_client(fake) as client:
        import_auday_zip(zip_path, client, "tok")
        second = import_auday_zip(zip_path, client, "tok")
    assert second.summary() == {"duplicate": 2}


def test_user_mapping_is_the_only_time_source(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "e.zip", [("a.m4a", placeholder(1)), ("b.m4a", placeholder(2))])
    fake = FakeIngest()
    with fake_client(fake) as client:
        report = import_auday_zip(
            zip_path, client, "tok", timestamps={"a.m4a": "2026-12-01T10:00:00+09:00", "missing.m4a": "2026-12-01T11:00:00+09:00"}
        )
    by_member = {e["member"]: e for e in report.entries}
    assert by_member["a.m4a"]["time_basis"] == "user_mapping"
    assert by_member["b.m4a"]["time_basis"] == "unknown"
    assert report.unused_mapping_keys == ["missing.m4a"]
    assert b"2026-12-01T10:00:00+09:00" in fake.requests[0]["body"]
    assert b"recorded_at" not in fake.requests[1]["body"]


def test_member_count_limit_aborts_before_upload(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "e.zip", [(f"{i}.m4a", placeholder(i)) for i in range(4)])
    fake = FakeIngest()
    with fake_client(fake) as client:
        report = import_auday_zip(zip_path, client, "tok", limits=ImportLimits(max_members=3))
    assert report.aborted and not fake.requests and not report.ok


def test_member_and_total_size_limits(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "e.zip", [("big.m4a", placeholder(1, 10_000)), ("ok.m4a", placeholder(2, 1000))])
    fake = FakeIngest()
    with fake_client(fake) as client:
        report = import_auday_zip(zip_path, client, "tok", limits=ImportLimits(max_member_bytes=5000))
    assert [(e["member"], e["status"]) for e in report.entries] == [("big.m4a", "rejected"), ("ok.m4a", "uploaded")]
    assert not report.ok

    with fake_client(FakeIngest()) as client:
        report = import_auday_zip(zip_path, client, "tok", limits=ImportLimits(max_total_bytes=5000))
    assert report.aborted and "decompressed" in report.aborted


def test_lying_header_size_is_enforced_on_actual_bytes(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "e.zip", [("a.m4a", placeholder(1, 8000))])
    raw = bytearray(zip_path.read_bytes())
    # Shrink the declared uncompressed size in the central directory to 100 bytes.
    cd = raw.rfind(b"PK\x01\x02")
    raw[cd + 24 : cd + 28] = (100).to_bytes(4, "little")
    zip_path.write_bytes(bytes(raw))
    fake = FakeIngest()
    with fake_client(fake) as client:
        report = import_auday_zip(zip_path, client, "tok", limits=ImportLimits(max_member_bytes=1000))
    assert report.entries[0]["status"] == "rejected"
    assert not fake.requests


def test_traversal_names_never_touch_disk_and_are_sanitized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(scratch))
    evil = "../../evil\x1b[2J‮.m4a"
    zip_path = make_zip(tmp_path / "e.zip", [(evil, placeholder(1)), ("/abs/x.m4a", placeholder(2))])
    with fake_client(FakeIngest()) as client:
        report = import_auday_zip(zip_path, client, "tok")
    assert not (tmp_path.parent / "evil\x1b[2J‮.m4a").exists()
    assert list(scratch.iterdir()) == []  # private temp dir removed
    printed = json.dumps(report.as_dict(), ensure_ascii=False)
    assert "\x1b" not in printed and "‮" not in printed
    assert sanitize_name("a\nb") == "a?b"


def test_auth_failure_stops_and_errors_are_reported(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "e.zip", [("a.m4a", placeholder(1)), ("b.m4a", placeholder(2))])
    fake = FakeIngest(status=401)
    with fake_client(fake) as client:
        report = import_auday_zip(zip_path, client, "tok")
    assert len(fake.requests) == 1 and report.aborted and not report.ok

    with fake_client(FakeIngest(status=413)) as client:
        report = import_auday_zip(zip_path, client, "tok")
    assert all(e["status"] == "failed" for e in report.entries)
    assert "\x1b" not in report.entries[0]["reason"]


def test_against_real_ingest_api_dedups_and_records_source(harness: Harness, tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "e.zip", [("h1.m4a", placeholder(1)), ("h2.m4a", placeholder(2))])
    first = import_auday_zip(zip_path, harness.client, harness.tokens["ingest"])
    assert first.summary() == {"uploaded": 2}
    second = import_auday_zip(zip_path, harness.client, harness.tokens["ingest"])
    assert second.summary() == {"duplicate": 2}
    rec = harness.get(f"/v1/recordings/{first.entries[0]['recording_id']}").json()
    assert rec["source"] == "auday"
    assert rec["time_basis"] == "server_received_at"

    refused = import_auday_zip(zip_path, harness.client, harness.tokens["read"])
    assert refused.aborted and not refused.ok


def test_cli_prints_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    zip_path = make_zip(tmp_path / "e.zip", [("a.m4a", placeholder(1))])
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"a.m4a": "2026-12-01T10:00:00"}))  # no offset -> refused
    monkeypatch.setenv("AGENTCH_INGEST_TOKEN", "tok")
    args = cli._build_parser().parse_args(["import-auday", str(zip_path), "--timestamps", str(mapping)])
    assert cli._import_auday(args, transport=httpx.MockTransport(FakeIngest())) == 2

    args = cli._build_parser().parse_args(["import-auday", str(zip_path)])
    assert cli._import_auday(args, transport=httpx.MockTransport(FakeIngest())) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "auday" and out["summary"] == {"uploaded": 1}


def test_cli_help_mentions_unknown_time() -> None:
    buffer = io.StringIO()
    parser = cli._build_parser()
    sub = parser._subparsers._group_actions[0].choices["import-auday"]  # type: ignore[union-attr]
    sub.print_help(buffer)
    assert "UNKNOWN" in buffer.getvalue() and "--timestamps" in buffer.getvalue()
