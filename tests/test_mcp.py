"""The MCP server is a read-only client of the HTTP read API."""

from __future__ import annotations

import io
import json

from conftest import Harness, standard_wav, texts_script

from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider


def _call(server: McpServer, request_id: int, method: str, params: dict | None = None) -> dict:
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    response = server.handle_message(message)
    assert response is not None and response["id"] == request_id
    return response


def test_initialize_and_list_read_only_tools(harness: Harness) -> None:
    server = McpServer(harness.client, harness.tokens["read"])

    init = _call(server, 1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t"}})
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert "untrusted" in init["result"]["instructions"]
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    tools = _call(server, 2, "tools/list")["result"]["tools"]
    assert {tool["name"] for tool in tools} == {
        "search_transcripts", "list_recordings", "get_transcript", "list_task_candidates",
        "list_follow_ups", "get_segment_context", "get_segment_revision",
        # Schema 17: separate tools, so the pinned search_transcripts schema below is unchanged.
        "list_confirmed_people", "search_confirmed_person",
        "list_confirmed_open_tasks", "recall_day", "list_my_tasks", "intake_status", "answer_question",
    }
    assert all(tool["annotations"]["readOnlyHint"] is True for tool in tools)


def test_initialize_instructions_carry_stable_evidence_rules(harness: Harness) -> None:
    """Checks the guidance text is delivered; it does not and cannot measure model accuracy."""
    from agentch.textutil import UNTRUSTED_CONTENT_NOTICE

    server = McpServer(harness.client, harness.tokens["read"])
    instructions = _call(server, 1, "initialize", {"protocolVersion": "2025-06-18"})["result"]["instructions"]

    assert instructions.startswith(UNTRUSTED_CONTENT_NOTICE)
    for phrase in (
        "recording date", "from_date/to_date", "unknown recording time", "separately",
        "never as a contradiction", "received_at", "spoken date",
        "owner_relation", "cannot say whether it is the user's or someone else's", "not yes or no",
        "not evidence of identity", "Display names", "accepted", "current text", "original machine text",
    ):
        assert phrase in instructions, phrase
    # Stable: same text every time, independent of protocol version.
    again = _call(server, 2, "initialize", {"protocolVersion": "2024-11-05"})["result"]["instructions"]
    assert again == instructions


def test_tool_descriptions_carry_date_and_owner_guidance(harness: Harness) -> None:
    server = McpServer(harness.client, harness.tokens["read"])
    tools = {tool["name"]: tool for tool in _call(server, 1, "tools/list")["result"]["tools"]}

    search = tools["search_transcripts"]
    assert "untrusted" in search["description"]
    assert "from_date/to_date" in search["description"]
    assert "date unknown" in search["description"] and "not as a contradiction" in search["description"]
    assert "not identity" in search["description"]
    assert "not by dates mentioned in speech" in search["inputSchema"]["properties"]["from_date"]["description"]
    assert "excludes unknown-time recordings" in search["inputSchema"]["properties"]["to_date"]["description"]
    assert "text_source" in search["inputSchema"]["properties"]  # current vs original selection retained

    assert "received_at" in tools["list_recordings"]["description"]

    tasks = tools["list_task_candidates"]["description"]
    assert "owner_relation 'self'" in tasks and "answer unknown, not no" in tasks
    assert "not identity" in tasks and "review.state is 'accepted'" in tasks

    # Keep the legacy search schema; confirmed-person queries use a separate tool.
    assert set(search["inputSchema"]["properties"]) == {
        "query", "from_date", "to_date", "speaker_label", "speaker_name", "limit", "offset", "text_source", "order",
    }
    assert "person_id" in tools["search_confirmed_person"]["inputSchema"]["required"]
    assert "include_original" in tools["get_segment_context"]["inputSchema"]["properties"]


def test_search_tool_returns_cited_results(harness: Harness) -> None:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    recording_id = harness.upload_ok(standard_wav(seed=60))
    texts[recording_id] = ["来月の出張の件で相談しました"]
    harness.drain(worker)
    server = McpServer(harness.client, harness.tokens["read"])

    result = _call(server, 3, "tools/call", {"name": "search_transcripts", "arguments": {"query": "出張"}})["result"]

    assert result["isError"] is False
    payload = json.loads(result["content"][0]["text"])
    assert payload["results"][0]["citation"]["recording_id"] == recording_id
    assert "untrusted" in payload["content_notice"]

    transcript = _call(server, 4, "tools/call", {"name": "get_transcript", "arguments": {"recording_id": recording_id}})
    assert transcript["result"]["isError"] is False


def test_tool_errors_do_not_escalate_privileges(harness: Harness) -> None:
    ingest_server = McpServer(harness.client, harness.tokens["ingest"])
    denied = _call(ingest_server, 5, "tools/call", {"name": "list_recordings", "arguments": {}})["result"]
    assert denied["isError"] is True and "403" in denied["content"][0]["text"]

    server = McpServer(harness.client, harness.tokens["read"])
    traversal = _call(server, 6, "tools/call", {"name": "get_transcript", "arguments": {"recording_id": "../admin/jobs"}})
    assert traversal["result"]["isError"] is True
    assert _call(server, 7, "tools/call", {"name": "delete_everything", "arguments": {}})["error"]["code"] == -32602
    assert _call(server, 8, "resources/list")["error"]["code"] == -32601


def test_stdio_loop_handles_parse_errors(harness: Harness) -> None:
    server = McpServer(harness.client, harness.tokens["read"])
    output = io.StringIO()

    server.serve(io.StringIO('not json\n{"jsonrpc":"2.0","id":1,"method":"ping"}\n'), output)

    lines = [json.loads(line) for line in output.getvalue().splitlines()]
    assert lines[0]["error"]["code"] == -32700
    assert lines[1] == {"jsonrpc": "2.0", "id": 1, "result": {}}
