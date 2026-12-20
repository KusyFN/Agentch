"""The sync-side cache lives in disposable directories. The read API decides every answer."""

from contextlib import closing
import json
import os
import sqlite3

import httpx
import pytest
from test_daily_memory import call
from test_daily_recall import PATH, TODAY, shop
from test_feed_reader import _copy_archive
from test_intake_status import _local_clients
from test_transcript_feed import (
    _activate, _correct_segment, _erase_transcript, _segment_ids, _transcribe, feed,
)

from agentch.cli import main
from agentch.mcp_server import McpServer


@pytest.fixture
def example(harness, feed, tmp_path, monkeypatch):
    token = _activate(harness)
    _local_clients(harness, feed, monkeypatch, token)
    rid = _transcribe(harness, ["ソラマートで牛乳を買った。", "次の予定です。"], seed=1800, recorded_at=TODAY)
    _transcribe(harness, ["昨日の予定です。", "昨日の報告です。"], seed=1801)
    private = tmp_path / "private"
    return rid, private, ["sync-once", "--reader-dir", str(private), "--refresh-summaries"]


def server(harness, private):
    return McpServer(harness.client, harness.tokens["read"], summary_dir=private / "summaries")


def test_relative_brief_also_answers_a_follow_up_with_the_returned_iso_day(harness, shop):
    reader = McpServer(harness.client, harness.tokens["read"])
    first = call(reader, day="今日", view="brief")
    result = call(reader, day=first["day"], q="牛乳")
    assert result["retrieval"] == "saved"
    assert [s["match"] for s in result["results"]] == ["literal", "context"]
    assert [s["citation"] for s in result["results"]] == [s["citation"] for s in first["results"]]
    assert call(reader, day="2026-11-30", q="牛乳")["results"] == []


def test_hourly_refresh_is_optional_and_restart_uses_only_current_cited_text(harness, example, capsys):
    rid, private, cmd = example
    assert main(cmd[:-1]) == 0
    assert "summaries" not in json.loads(capsys.readouterr().out)
    directory = private / "summaries"
    assert not directory.exists()
    assert main(cmd) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["summaries"] == {"saved": 2, "validated": 0, "uncacheable": 0}
    assert all(key not in out.out + out.err for key in (rid, "ソラマート", "昨日の予定", harness.tokens["read"]))
    path = directory / "summaries.sqlite3"
    assert directory.stat().st_mode & 0o077 == path.stat().st_mode & 0o077 == 0
    assert harness.tokens["read"].encode() not in path.read_bytes()
    assert os.environ["AGENTCH_FEED_TOKEN"].encode() not in path.read_bytes()
    assert main(cmd) == 0
    assert json.loads(capsys.readouterr().out)["summaries"]["validated"] == 2
    restarted = server(harness, private)
    today = call(restarted, view="brief")
    assert today["retrieval"] == call(restarted, day="昨日", view="brief")["retrieval"] == "saved"
    assert call(server(harness, private), day=today["day"], q="牛乳")["retrieval"] == "saved"
    assert call(restarted, day=today["day"], q="議事録")["retrieval"] == "search"
    assert call(restarted, recording_id=rid, view="brief")["retrieval"] == "overview"
    sid = _segment_ids(harness, rid)[0]
    _correct_segment(harness, rid, sid, "牛乳は買えなかった。")
    corrected = call(server(harness, private), view="brief")
    assert "ソラマート" not in str(corrected)
    assert corrected["results"][0]["transcript"]["evidence_ref"].endswith("/revisions/1")
    assert main(cmd) == 0
    assert json.loads(capsys.readouterr().out)["summaries"]["validated"] == 1
    assert "ソラマート".encode() not in path.read_bytes()
    assert call(restarted, view="brief")["retrieval"] == "saved"
    _erase_transcript(harness, rid)
    assert call(server(harness, private), view="brief")["results"] == []
    assert main(cmd) == 0
    assert "買えなかった".encode() not in path.read_bytes()


def test_half_refresh_cannot_commit_and_sync_failure_is_reported_separately(
    harness, example, capsys, monkeypatch,
):
    rid, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    path = private / "summaries" / "summaries.sqlite3"
    with closing(sqlite3.connect(path)) as conn:
        before = conn.execute("SELECT payload,tag FROM snapshot").fetchone()
        assert conn.execute("SELECT COUNT(*) FROM retired").fetchone() == (0,)
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "新しい発言")
    get = harness.client.get

    def fail_second(path, **kwargs):
        if path == PATH and kwargs["params"].get("day") == "昨日":
            raise httpx.ReadTimeout("PRIVATE-DO-NOT-PRINT")
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", fail_second)
    assert main(cmd) == 1
    result = capsys.readouterr()
    body = json.loads(result.out)
    assert body["updated"] == 1 and body["summaries"] is None
    assert not any(word in result.err + result.out for word in ["PRIVATE", "ソラマート", "新しい発言", rid])
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT payload,tag FROM snapshot").fetchone() == before
        assert conn.execute("SELECT COUNT(*) FROM retired").fetchone() == (1,)
    assert "ソラマート" not in str(call(server(harness, private), view="brief"))
    monkeypatch.setattr(harness.client, "get", get)
    assert main(cmd) == 0
    assert json.loads(capsys.readouterr().out)["updated"] == 0


@pytest.mark.parametrize("fault", ["edited_page", "changed_token", "unavailable"])
def test_damaged_or_unauthorized_cache_is_never_quoted(harness, example, capsys, monkeypatch, fault):
    rid, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    if fault == "edited_page":
        with closing(sqlite3.connect(private / "summaries" / "summaries.sqlite3")) as conn:
            conn.execute("UPDATE snapshot SET payload = replace(payload, 'ソラマート', '古い内容')")
            conn.commit()
    elif fault == "changed_token":
        monkeypatch.setitem(harness.tokens, "read", "invalid-read")
    else:
        def offline(*args, **kwargs):
            raise httpx.ConnectError("PRIVATE")
        monkeypatch.setattr(harness.client, "get", offline)
    result = server(harness, private).handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "recall_day", "arguments": {"view": "brief"}},
    })["result"]
    assert result["isError"]
    assert all(word not in str(result) for word in ("ソラマート", "古い内容", rid, "PRIVATE"))


def test_reading_a_missing_or_unsafe_directory_cannot_create_or_write_it(harness, tmp_path):
    directory = tmp_path / "bad-dir"
    reader = McpServer(harness.client, harness.tokens["read"], summary_dir=directory)

    def failing_read():
        result = reader.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": "recall_day", "arguments": {"view": "brief"}}})
        assert result["result"]["isError"] and "bad-dir" not in str(result)

    failing_read()
    assert not directory.exists()
    directory.mkdir()
    directory.chmod(0o755)
    failing_read()
    assert not list(directory.iterdir())


def test_refresh_restarts_at_midnight_and_uses_the_new_pair(harness, example, monkeypatch, capsys):
    _, private, cmd = example
    get = harness.client.get
    days = []

    def change_day(path, **kwargs):
        response = get(path, **kwargs)
        if path == PATH:
            days.append(response.json()["day"])
            if len(days) == 1:
                harness.clock.advance(hours=12)
        return response

    monkeypatch.setattr(harness.client, "get", change_day)
    assert main(cmd) == 0
    assert json.loads(capsys.readouterr().out)["summaries"]["saved"] == 2
    assert days == ["2026-12-01", "2026-12-01", "2026-12-02", "2026-12-01"]
    next_day = call(server(harness, private), day="今日", view="brief")
    assert next_day["retrieval"] == "saved" and next_day["results"] == []
    assert "ソラマート" in str(call(server(harness, private), day="昨日", view="brief"))


@pytest.mark.parametrize("unexpected", ["field", "speaker_extension", "audio_object", "missing_id"])
def test_refresh_never_saves_unrecognized_or_incomplete_evidence(
    harness, example, monkeypatch, capsys, unexpected,
):
    _, private, cmd = example
    get = harness.client.get

    def extend(path, **kwargs):
        res = get(path, **kwargs)
        if path != PATH:
            return res
        payload = res.json()
        item = payload["results"][0]
        if unexpected == "field":
            payload["unexpected"] = "private-data"
        elif unexpected == "speaker_extension":
            item["speaker"]["voiceprint"] = "private-data"
        elif unexpected == "audio_object":
            item["snippet"] = {"url": "private-data"}
        else:
            del item["citation"]["segment_id"]
        return httpx.Response(200, json=payload)

    monkeypatch.setattr(harness.client, "get", extend)
    assert main(cmd) == 1
    output = capsys.readouterr()
    assert json.loads(output.out)["summaries"] is None and "private-data" not in output.out + output.err
    path = private / "summaries" / "summaries.sqlite3"
    assert b"private-data" not in path.read_bytes()


def test_day_without_versions_must_be_read_live(harness, example, monkeypatch, capsys):
    _, private, cmd = example
    get = harness.client.get

    def unversioned(path, **kwargs):
        res = get(path, **kwargs)
        if path == PATH and kwargs["params"]["day"] == "今日":
            return httpx.Response(200, json={**res.json(), "version": None}, request=res.request)
        return res

    monkeypatch.setattr(harness.client, "get", unversioned)
    assert main(cmd) == 0
    status = json.loads(capsys.readouterr().out)["summaries"]
    assert status == {"saved": 1, "uncacheable": 1, "validated": 0}
    assert "ソラマート".encode() not in (private / "summaries" / "summaries.sqlite3").read_bytes()
    reader = server(harness, private)
    assert call(reader, day="今日", view="brief")["retrieval"] == "overview"
    assert call(reader, day="昨日", view="brief")["retrieval"] == "saved"


@pytest.mark.parametrize("erase", [True, False])
def test_server_rollback_cannot_revive_a_known_retired_quote(harness, example, capsys, tmp_path, erase):
    rid, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    backup = tmp_path / "pre-edit.db"
    _copy_archive(harness.settings.db_path, backup)
    first = call(server(harness, private), view="brief")
    assert "ソラマート" in str(first)
    if erase:
        _erase_transcript(harness, rid)
    else:
        _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "訂正された別の内容です。")
    assert main(cmd) == 0
    capsys.readouterr()
    reader = server(harness, private)
    assert "ソラマート" not in str(call(reader, view="brief"))

    # The server has lost the edit but the independent reader has seen it.
    _copy_archive(backup, harness.settings.db_path)
    for client in (reader, server(harness, private)):
        for params in ({"view": "brief"}, {"q": "ソラマート"}, {"recording_id": rid}):
            result = client.handle_message({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "recall_day", "arguments": params},
            })["result"]
            assert result["isError"]
            assert "ソラマート" not in str(result)
    assert main(cmd) == 1
    report = capsys.readouterr()
    assert json.loads(report.out)["summaries"] is None
    assert "ソラマート" not in report.out + report.err
    assert "ソラマート".encode() not in (private / "summaries" / "summaries.sqlite3").read_bytes()
    assert call(reader, day="昨日", view="brief")["results"][0]["snippet"] == "昨日の予定です。"


def test_even_a_matching_overview_must_reject_a_retired_source_after_a_failed_refresh(
    harness, example, tmp_path, monkeypatch, capsys,
):
    rid, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    reader = server(harness, private)
    original = call(reader, view="brief")
    backup = tmp_path / "earlier.db"
    _copy_archive(harness.settings.db_path, backup)
    _erase_transcript(harness, rid)
    get = harness.client.get

    def unavailable(path, **kwargs):
        if path == PATH:
            raise httpx.ReadTimeout("failed after feed commit")
        return get(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(harness.client, "get", unavailable)
        assert main(cmd) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["removed"] == 1 and report["summaries"] is None
    _copy_archive(backup, harness.settings.db_path)
    # The remote validation alone is no longer sufficient.
    assert harness.get(PATH, view="brief", known_version=original["version"]).json()["unchanged"]
    for client in (reader, server(harness, private)):
        result = client.handle_message({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "recall_day", "arguments": {"view": "brief"}},
        })["result"]
        assert result["isError"] and "ソラマート" not in str(result)


def test_missing_retirement_index_or_unrecognized_server_requires_operator_action(
    harness, example, monkeypatch, capsys,
):
    _, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    path = private / "summaries" / "summaries.sqlite3"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DROP TABLE retired")
    result = server(harness, private).handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "recall_day", "arguments": {"view": "brief"}},
    })["result"]
    assert result["isError"] and "ソラマート" not in str(result)
    assert main(cmd) == 0
    get = harness.client.get

    def legacy(path, **kwargs):
        res = get(path, **kwargs)
        if path != PATH:
            return res
        payload = res.json()
        for item in payload.get("results", []):
            del item["source_version"]
        return httpx.Response(200, json=payload, request=res.request)

    monkeypatch.setattr(harness.client, "get", legacy)
    result = server(harness, private).handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "recall_day", "arguments": {"q": "ソラマート", "recording_id": example[0]}},
    })["result"]
    assert result["isError"] and "ソラマート" not in str(result)
