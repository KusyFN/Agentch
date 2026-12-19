"""A surviving private reader must not quote a known withdrawn recording through a second tool."""

import json

import httpx
import pytest
from test_confirmed_people import _create, _link
from test_feed_reader import _copy_archive
from test_personal_tasks import accept, mark, mine, record
from test_saved_briefs import example, server
from test_transcript_feed import _correct_segment, _erase_transcript, _segment_ids, feed

from agentch.api import read
from agentch.cli import main
from agentch.mcp_server import McpServer


def _invoke(reader, name, **arguments):
    result = reader.handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments},
    })["result"]
    return result["isError"], result["content"][0]["text"]


@pytest.mark.parametrize("erase", [True, False])
def test_restored_transcript_and_task_reads_are_held_across_restarts(harness, example, tmp_path, erase):
    _, private, cmd = example
    rid = record(harness, "私が明日までに回覧票を送ります。私が備品を確認します。", "もう一つの議題です。")
    mark(harness, rid)
    person_id = _create(harness, "試験役")["person_id"]
    assert _link(harness, rid, "A", person_id).status_code == 200
    first, second = _segment_ids(harness, rid)
    _correct_segment(harness, rid, second, "回覧票の枚数です。")
    reviewed, pending = mine(harness)["needs_review"]
    accept(harness, reviewed["task_id"])
    assert main(cmd) == 0
    backup = tmp_path / "server-before-withdrawal.db"
    _copy_archive(harness.settings.db_path, backup)
    reader = server(harness, private)
    cases = [
        ("search_transcripts", {"query": "回覧票"}),
        ("search_confirmed_person", {"query": "回覧票", "person_id": person_id}),
        ("get_transcript", {"recording_id": rid}),
        ("get_segment_context", {"recording_id": rid, "segment_id": first}),
        ("get_segment_revision", {"recording_id": rid, "segment_id": second, "version": 1}),
        ("list_my_tasks", {}),
        ("list_my_tasks", {"task_id": pending["task_id"]}),
        ("list_confirmed_open_tasks", {}),
        ("list_task_candidates", {"recording_id": rid}),
        ("list_follow_ups", {}),
    ]
    for name, args in cases:
        error, body = _invoke(reader, name, **args)
        assert not error and ("回覧票" in body or "備品" in body), (name, body)
        assert "source_versions" not in json.loads(body)

    if erase:
        _erase_transcript(harness, rid)
    else:
        _correct_segment(harness, rid, first, "引き受けた作業はありません。")
    assert main(cmd) == 0
    assert json.loads(_invoke(reader, "list_my_tasks")[1])["confirmed"] == []
    _copy_archive(backup, harness.settings.db_path)

    # The restored source is still live according to the API alone.
    assert mine(harness)["confirmed"]
    for client in (reader, server(harness, private)):
        leaked = []
        for name, args in cases:
            error, body = _invoke(client, name, **args)
            if not error or "回覧票" in body or "備品" in body:
                leaked.append(name)
        assert not leaked
        # Other evidence is unaffected.
        assert "ソラマート" in _invoke(client, "search_transcripts", query="ソラマート")[1]


@pytest.mark.parametrize("fault", ["missing", "empty", "extra", "invalid"])
def test_unknown_version_contract_withholds_the_whole_result(harness, example, monkeypatch, fault):
    rid, private, cmd = example
    assert main(cmd) == 0
    get = harness.client.get

    def incomplete(path, **kwargs):
        response = get(path, **kwargs)
        page = response.json()
        versions = page.setdefault("source_versions", {})
        if fault == "missing":
            del page["source_versions"]
        elif fault == "empty":
            versions.clear()
        elif fault == "extra":
            versions["unrequested"] = None
        else:
            versions[rid] = "invalid"
        return httpx.Response(200, json=page, request=response.request)

    monkeypatch.setattr(harness.client, "get", incomplete)
    error, text = _invoke(server(harness, private), "search_transcripts", query="ソラマート")
    assert error and "ソラマート" not in text


def test_default_http_and_mcp_shapes_stay_unchanged(harness, example):
    rid, private, cmd = example
    assert main(cmd) == 0
    query = {"q": "ソラマート"}
    default = harness.get("/v1/search", **query).json()
    snapshot = harness.get("/v1/search", include_source_versions=True, **query).json()
    versions = snapshot.pop("source_versions")
    assert versions == {rid: harness.get("/v1/recall", **query).json()["results"][0]["source_version"]}
    assert default == snapshot
    for client in (McpServer(harness.client, harness.tokens["read"]), server(harness, private)):
        error, body = _invoke(client, "search_transcripts", query="ソラマート")
        assert not error and json.loads(body) == default


def test_a_correction_between_text_and_version_reads_cannot_relabel_old_text(harness, example, monkeypatch):
    rid, _, _ = example
    sid = _segment_ids(harness, rid)[0]
    version = harness.get("/v1/recall", q="ソラマート").json()["results"][0]["source_version"]
    original = read._source_versions

    def edit_during_read(conn, enabled, recording_ids):
        _correct_segment(harness, rid, sid, "別の店に訂正しました。")
        return original(conn, enabled, recording_ids)

    monkeypatch.setattr(read, "_source_versions", edit_during_read)
    payload = harness.get("/v1/search", q="ソラマート", include_source_versions=True).json()
    assert "ソラマート" in payload["results"][0]["snippet"]
    assert payload["source_versions"] == {rid: version}
    assert harness.get("/v1/recall", q="別の店").json()["results"][0]["source_version"] != version


@pytest.mark.parametrize("name", ["get_transcript", "get_segment_context", "get_segment_revision"])
def test_nested_citations_must_be_covered_by_the_requested_recording(harness, example, monkeypatch, name):
    rid, private, cmd = example
    sid = _segment_ids(harness, rid)[0]
    _correct_segment(harness, rid, sid, "訂正された文章です。")
    assert main(cmd) == 0
    get = harness.client.get

    def mixed(path, **kwargs):
        response = get(path, **kwargs)
        payload = response.json()
        if name == "get_transcript":
            citation = payload["segments"][0]["citation"]
        elif name == "get_segment_context":
            citation = payload["context"]["after"][0]["citation"]
        else:
            citation = payload["citation"]
        citation["recording_id"] = "rec_" + "d" * 32
        return httpx.Response(200, json=payload, request=response.request)

    monkeypatch.setattr(harness.client, "get", mixed)
    args = {"recording_id": rid}
    if name != "get_transcript":
        args["segment_id"] = sid
    if name == "get_segment_revision":
        args["version"] = 1
    error, text = _invoke(server(harness, private), name, **args)
    assert error and "訂正された文章" not in text
