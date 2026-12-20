"""Requests may carry search terms or replay cursors. No real socket or credential."""

import io
import json
import logging
import sys

import httpx
import pytest

from agentch.cli import main


@pytest.mark.parametrize("command", ["serve", "serve-feed"])
def test_api_and_feed_disable_the_server_access_log_without_silencing_errors(harness, monkeypatch, command):
    monkeypatch.setenv("AGENTCH_DATA_DIR", str(harness.settings.data_dir))
    monkeypatch.setenv("AGENTCH_TRANSCRIPT_FEED_ENABLED", "true")
    monkeypatch.setenv("AGENTCH_TRANSCRIPTION_PROVIDER", "fake")
    calls = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: calls.append(kwargs))
    assert main([command]) == 0
    kwargs, = calls
    assert kwargs.get("access_log", True) is False
    assert "log_level" not in kwargs and "log_config" not in kwargs


@pytest.mark.parametrize("status", [200, 403])
def test_stdio_does_not_log_queries_on_success_or_failure_and_restores_logging(
    monkeypatch, capsys, status,
):
    marker = "SYNTHETIC-PRIVATE-QUERY"
    result = {
        "unchanged": False, "day": "2026-12-01", "results": [], "timezone": "Asia/Tokyo",
        "start": "2026-11-30T15:00:00.000Z", "end_exclusive": "2026-12-01T15:00:00.000Z",
    }
    calls = []

    def reply(request: httpx.Request):
        calls.append(request.url.params["q"])
        return httpx.Response(status, json=result if status == 200 else {"detail": {"code": "insufficient_scope"}})

    # Keep the real HTTPX client and logger, replacing only network I/O.
    client = httpx.Client(base_url="http://synthetic.invalid", transport=httpx.MockTransport(reply))
    monkeypatch.setattr("agentch.cli.httpx.Client", lambda **kwargs: client)
    monkeypatch.setenv("AGENTCH_READ_TOKEN", "synthetic-read")
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "recall_day", "arguments": {"q": marker}}}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(message) + "\n"))
    logger = logging.getLogger("httpx")
    previous = logger.level
    root = logging.getLogger()
    handlers = list(root.handlers)
    try:
        logger.setLevel(logging.INFO)
        assert main(["mcp"]) == 0
        assert logger.level == logging.INFO
        assert root.handlers == handlers
    finally:
        root.handlers[:] = handlers
        logger.setLevel(previous)
    output = capsys.readouterr()
    assert calls == [marker]
    assert json.loads(output.out)["result"]["isError"] is (status != 200)
    assert marker not in output.err + output.out
    assert "synthetic-read" not in output.err + output.out
