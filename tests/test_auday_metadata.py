"""Synthetic tests for the read-only Auday metadata projection preflight. No device data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentch import cli
from agentch.auday_metadata import auday_filename_time_candidate

SECRET_BODY = "SYNTHETIC-BODY-Do-Not-Print"
SECRET_NAME = "SYNTHETIC-NAME-Taro"


def _transcript(rid: str = "t-1", **extra: Any) -> dict[str, Any]:
    record = {
        "id": rid, "kind": "transcript", "start": "2026-12-01T10:00:00.250+09:00",
        "end": "2026-12-01T11:00:00+09:00", "timeZone": "Asia/Tokyo", "sourceIDs": ["rec-A", "rec-B"],
        "status": "complete", "revision": 2, "text": SECRET_BODY, "title": SECRET_NAME,
    }
    record.update(extra)
    return record


def _run(tmp_path: Path, capsys: pytest.CaptureFixture[str], document: Any, *flags: str) -> tuple[int, dict | None, str]:
    path = tmp_path / "projection.json"
    path.write_text(document if isinstance(document, str) else json.dumps(document), encoding="utf-8")
    rc = cli.main(["auday-metadata-preflight", str(path), *flags])
    captured = capsys.readouterr()
    assert SECRET_BODY not in captured.out + captured.err
    assert SECRET_NAME not in captured.out + captured.err
    return rc, (json.loads(captured.out) if captured.out else None), captured.err


def test_preserves_exact_transcript_and_highlight_metadata(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    highlight = {"id": "h-1", "kind": "highlight", "start": "2026-12-01T10:05:00+09:00", "sourceIDs": ["t-1"], "text": SECRET_BODY}
    doc = {"projection": "agentch-auday-metadata", "schemaVersion": 1, "data": [_transcript(), highlight, {"id": "s-1", "kind": "summary", "text": SECRET_BODY}]}
    rc, out, _ = _run(tmp_path, capsys, doc)
    assert rc == 0
    verified = {v["id"]: v for v in out["verified"]}
    assert verified["t-1"]["start"] == "2026-12-01T10:00:00.250+09:00"  # exact string, not re-zoned
    assert verified["t-1"]["sourceIDs"] == ["rec-A", "rec-B"]
    assert verified["h-1"]["evidence"] == "ai_generated_highlight_not_raw_watch_mark"
    assert "mark" not in verified["h-1"]["kind"]
    assert out["counts"]["recognized_not_supported_by_kind"] == {"summary": 1}
    assert out["stages"] == {"retrieval": "verified_local_projection", "matching": "not_implemented", "applying": "not_implemented"}
    assert out["supported_kinds"] == ["transcript", "highlight"]


@pytest.mark.parametrize(
    "document",
    [
        {"data": []},  # unspecified native export: no schemaVersion
        {"schemaVersion": 1, "records": [], "assets": []},  # official fixture envelope is not ours
        {"projection": "agentch-auday-metadata", "schemaVersion": 1.0, "data": []},
        {"projection": "agentch-auday-metadata", "schemaVersion": 2, "data": []},
        {"projection": "agentch-auday-metadata", "schemaVersion": True, "data": []},
        {"projection": "agentch-auday-metadata", "schemaVersion": 1, "data": {}},
        [],
        '{"projection": "agentch-auday-metadata", "schemaVersion": 1, "schemaVersion": 1, "data": []}',
        '{"projection": "agentch-auday-metadata", "schemaVersion": 1, "data": [NaN]}',
        "not json",
    ],
)
def test_refuses_whole_file(tmp_path: Path, capsys: pytest.CaptureFixture[str], document: Any) -> None:
    rc, out, err = _run(tmp_path, capsys, document)
    assert rc == 2 and out is None and "auday-metadata-preflight:" in err


def test_size_and_record_bounds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = {"projection": "agentch-auday-metadata", "schemaVersion": 1, "data": [_transcript(f"t-{i}") for i in range(3)]}
    assert _run(tmp_path, capsys, doc, "--max-records", "2")[0] == 2
    assert _run(tmp_path, capsys, doc, "--max-bytes", "50")[0] == 2


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (_transcript(start="2026-12-01T10:00:00"), "bad_time:timestamp_without_offset"),
        (_transcript(start="10:00:00+09:00"), "bad_time:not_iso_datetime"),
        (_transcript(start="2026-12-01T10:00:00Z", end="2026-12-01T09:00:00Z", timeZone=None), "end_before_start"),
        (_transcript(start="2026-12-01T10:00:00+00:00", end=None),"offset_disagrees_with_time_zone"),
        (_transcript(timeZone="Mars/Olympus"), "unknown_time_zone"),
        (_transcript(sourceIDs=["a", "a"]), "invalid_source_ids"),
        (_transcript(sourceIDs=["../etc"]), "invalid_source_ids"),
        (_transcript(sourceIDs="rec-A"), "invalid_source_ids"),
        (_transcript(revision=True), "invalid_revision"),
        (_transcript(rid="has space"), "invalid_id"),
        (_transcript(kind="mark"), "unknown_kind"),
        (_transcript(watchMarks=[{"t": 1}]), "refused_field"),
        (_transcript(rawMarkTime="2026-12-01T10:00:00+09:00"), "refused_field"),
        (_transcript(speakerName=SECRET_NAME), "refused_field"),
        (_transcript(voiceProfile="x"), "refused_field"),
        (_transcript(location={"lat": 1}), "refused_field"),
        (_transcript(heartRate=60), "refused_field"),
    ],
)
def test_rejects_untrusted_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], record: dict[str, Any], reason: str
) -> None:
    rc, out, _ = _run(tmp_path, capsys, {"projection": "agentch-auday-metadata", "schemaVersion": 1, "data": [record]})
    assert rc == 1
    assert out["verified"] == []
    assert out["rejected"][0]["reason"] == reason


def test_time_only_record_has_no_match_or_apply(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, out, _ = _run(tmp_path, capsys, {"projection": "agentch-auday-metadata", "schemaVersion": 1, "data": [{"id": "t-9", "kind": "transcript"}]})
    assert rc == 0
    assert out["verified"][0]["start"] is None and out["verified"][0]["sourceIDs"] is None
    assert "recording_id" not in out["verified"][0]


def test_dedup_and_conflict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = {
        "projection": "agentch-auday-metadata",
        "schemaVersion": 1,
        "data": [
            _transcript("t-1"), _transcript("t-1", text="different body is ignored"),
            _transcript("t-2"), _transcript("t-2", revision=3),
        ],
    }
    rc, out, _ = _run(tmp_path, capsys, doc)
    assert rc == 1
    assert out["counts"]["exact_duplicates"] == 1
    assert out["conflicting_ids"] == ["t-2"]
    assert [v["id"] for v in out["verified"]] == ["t-1"]  # no winner picked for t-2


def test_counts_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, out, _ = _run(tmp_path, capsys, {"projection": "agentch-auday-metadata", "schemaVersion": 1, "data": [_transcript()]}, "--counts-only")
    assert rc == 0 and "verified" not in out
    assert out["counts"]["verified_by_kind"] == {"transcript": 1}


def test_help_mentions_boundaries(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["auday-metadata-preflight", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "not raw Watch marks" in text and "not implemented" in text



def test_filename_clock_candidate_exact_utc(tmp_path):
    basename = "auday_2026-12-01_06-09-14.106Z_2e6581ec-ccbf-4bbb-8a3c-2f9e8062cafe.wav"
    assert auday_filename_time_candidate(basename).isoformat() == "2026-12-01T06:09:14.106000+00:00"
    for untrusted in (str(tmp_path / basename), "../" + basename, basename.replace("Z_", "_"),
                      basename.replace("12-01", "02-30"), basename.replace(".wav", ".flac"),
                      basename.replace("auday_", "manual_"), basename + ".other"):
        assert auday_filename_time_candidate(untrusted) is None
