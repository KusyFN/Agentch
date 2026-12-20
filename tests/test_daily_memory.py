"""Saved daily extracts are hints until the read service validates them."""

import json

import httpx
import pytest
from conftest import Harness
from test_daily_recall import PATH, TODAY, shop
from test_transcript_feed import _correct_segment, _erase_segment, _erase_transcript, _transcribe

from agentch.daily_memory import DailyMemory
from agentch.mcp_server import McpServer


def call(server: McpServer, **args) -> dict:
    response = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                      "params": {"name": "recall_day", "arguments": args}})
    result = response["result"]
    assert not result["isError"], result
    return json.loads(result["content"][0]["text"])


def test_reuse_validated_complete_summary_without_searching_again(harness: Harness, shop: str, monkeypatch) -> None:
    server = McpServer(harness.client, harness.tokens["read"])
    requests = []
    get = harness.client.get

    def track(path, **kwargs):
        if path == PATH:
            requests.append(kwargs["params"])
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", track)
    first = call(server, day="今日")
    second = call(server, day="今日", q="ソラマード")
    assert first["retrieval"] == "overview"
    assert second["retrieval"] == "saved"
    assert [s["match"] for s in second["results"]] == ["variant", "context"]
    assert second["results"] == harness.get(PATH, day="今日", q="ソラマード").json()["results"]
    assert requests[1]["known_version"] == first["version"] and "q" not in requests[1]
    assert call(server)["results"] == first["results"]
    assert call(server, q="対象外")["retrieval"] == "search"


def test_correction_and_erasure_cannot_be_resurrected_from_saved_overview(harness: Harness, shop: str) -> None:
    server = McpServer(harness.client, harness.tokens["read"])
    first = call(server)
    sid = first["results"][0]["citation"]["segment_id"]
    _correct_segment(harness, shop, sid, "訂正後の内容です。")
    assert call(server, q="ソラマート")["results"] == []
    assert "訂正後" in str(call(server))
    _erase_segment(harness, shop, sid)
    assert "訂正後" not in str(call(server))
    _erase_transcript(harness, shop)
    assert call(server)["results"] == []
    _transcribe(harness, ["遅れた追加分"], seed=765, recorded_at=TODAY)
    assert "遅れた追加分" in str(call(server))


def test_incomplete_summary_falls_back_and_rejects_invalid_parameters(harness: Harness, shop: str) -> None:
    _transcribe(harness, ["長い会話。" * 100 + "発注票は明日です。"], seed=766, recorded_at=TODAY)
    server = McpServer(harness.client, harness.tokens["read"])
    assert call(server, limit=1)["next_offset"] == 1
    assert call(server, q="買った", limit=1)["retrieval"] == "search"
    assert any(r["snippet_truncated"] for r in call(server)["results"])
    assert call(server, q="発注票")["retrieval"] == "search"
    assert "発注票" in call(server, q="発注票")["results"][0]["snippet"]
    assert call(server, recording_id=shop)["retrieval"] == "overview"
    assert call(server, recording_id=shop, offset=1)["retrieval"] == "overview"
    for params in [{"q": "牛乳" * 101}, {"q": "　"}, {"limit": 0}, {"day": "2026-02-31"}]:
        response = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                          "params": {"name": "recall_day", "arguments": params}})
        assert response["result"]["isError"]


@pytest.mark.parametrize("fault", ["offline", "denied", "invalid", "mismatch"])
def test_failed_validation_never_returns_saved_quotes(harness: Harness, shop: str, monkeypatch, fault: str) -> None:
    server = McpServer(harness.client, harness.tokens["read"])
    assert "ソラマート" in str(call(server))

    def broken(path, **kwargs):
        request = httpx.Request("GET", "http://testserver/v1/recall")
        if fault == "offline":
            raise httpx.ReadTimeout("never echo this detail")
        if fault == "denied":
            return httpx.Response(403, json={"detail": {"code": "insufficient_scope"}}, request=request)
        payload = [] if fault == "invalid" else {"unchanged": True, "version": "0" * 64, "day": "2026-12-01"}
        return httpx.Response(200, json=payload, request=request)

    monkeypatch.setattr(harness.client, "get", broken)
    response = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                      "params": {"name": "recall_day", "arguments": {}}})
    assert response["result"]["isError"]
    assert "ソラマート" not in str(response) and "never echo" not in str(response)


def test_restart_and_day_rollover_in_a_connector_owned_store(harness: Harness, shop: str) -> None:
    saved = {}
    queries = []

    def read(params):
        queries.append(params)
        return harness.get(PATH, **params).json()

    first = DailyMemory(saved).recall(read, {"day": "今日"})
    restarted = DailyMemory(saved)
    assert restarted.recall(read, {"q": "牛乳"})["retrieval"] == "saved"
    assert queries[-1] == {"known_version": first["version"]}
    assert harness.tokens["read"] not in str(saved)
    harness.clock.advance(hours=12)
    assert restarted.recall(read, {"q": "牛乳"})["results"] == []
    assert queries[-1] == {"day": "2026-12-02", "q": "牛乳"}
    assert "ソラマート" not in str(saved)
    assert restarted.recall(read, {"day": "昨日"})["results"] == first["results"]


def test_bounded_store_and_damaged_cache_fall_back_to_the_server(harness: Harness, shop: str) -> None:
    saved = {}
    reader = DailyMemory(saved)

    def read(params):
        return harness.get(PATH, **params).json()

    reader.recall(read, {})
    saved[next(iter(saved))] = "{"
    assert reader.recall(read, {})["retrieval"] == "overview"
    for i in range(1, 10):
        reader.recall(read, {"day": f"2026-11-{i:02d}"})
    assert len(saved) == 7
    assert "牛乳" not in str(saved)


def test_missing_citation_cannot_be_supplied_by_a_valid_version(harness: Harness, shop: str) -> None:
    saved = {}
    memory = DailyMemory(saved)

    def read(params):
        return harness.get(PATH, **params).json()

    first = memory.recall(read, {})
    key = next(iter(saved))
    damaged = json.loads(saved[key])
    del damaged["results"][0]["citation"]["ref"]
    saved[key] = json.dumps(damaged)
    refreshed = memory.recall(read, {})
    assert refreshed["retrieval"] == "overview"
    assert refreshed["results"] == first["results"]
