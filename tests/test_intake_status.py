"""Separate receipt counts, worker state and the consumer's own sync outcome."""

from contextlib import nullcontext
import json
import logging

import httpx
import pytest
from conftest import standard_wav
from test_mcp import _call
from test_transcript_feed import _activate, _transcribe, feed

from agentch.cli import main
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider, TranscriptionError

PATH = "/v1/intake/status"


def status(harness, **kwargs):
    response = harness.get(PATH, **kwargs)
    assert response.status_code == 200
    assert "no-store" in response.headers["cache-control"]
    return response.json()


def test_zero_is_not_evidence_of_an_expected_upload_or_a_device_fault(harness):
    assert status(harness)["missing"] is None
    assert status(harness, expected=1)["missing"] == 1
    harness.upload_ok(standard_wav(7200), source="manual")
    assert status(harness, expected=1)["missing"] == 1
    assert status(harness, source="manual", expected=1)["missing"] == 0
    rid = harness.upload_ok(standard_wav(7201), recorded_at="2026-11-30T09:30:00+09:00")
    assert harness.upload_ok(standard_wav(7201)) == rid
    data = status(harness, expected=2)
    assert data["received"] == 1 and data["missing"] == 1
    assert data["counts"] == {"queued": 1, "processing": 0, "transcribed": 0, "failed": 0}
    assert rid not in json.dumps(data)
    harness.clock.advance(minutes=60)
    expired = status(harness)
    assert expired["received"] == 0 and expired["older"]["queued"] == 1
    assert expired["since_exclusive"] == data["through"]
    assert status(harness, minutes=61)["received"] == 1


def test_worker_processing_failure_and_late_completion_are_distinct(harness):
    seen = []

    def fail(context):
        seen.append(status(harness)["counts"])
        raise TranscriptionError("synthetic private failure detail", retryable=False)

    harness.upload_ok(standard_wav(7202))
    harness.drain(harness.make_worker(FakeTranscriptionProvider(script=fail)))
    assert seen[0]["processing"] == 1 and seen[0]["failed"] == 0
    assert status(harness)["counts"]["failed"] == 1
    assert "private" not in json.dumps(status(harness))
    harness.clock.advance(hours=2)
    _transcribe(harness, ["遅れた録音", "本文は出さない"], seed=7203, recorded_at=None)
    data = status(harness, expected=1)
    assert data["counts"]["transcribed"] == 1 and data["counts"]["failed"] == 0
    assert data["older"]["failed"] == 1 and data["missing"] == 0
    assert "録音" not in json.dumps(data, ensure_ascii=False)


def test_arrival_today_is_not_a_conversation_today_and_expired_attempt_is_not_a_receipt(harness):
    expired = harness.upload(standard_wav(7206), recorded_at="2026-11-01T09:30:00+09:00")
    assert expired.status_code == 422 and expired.json()["detail"]["code"] == "recording_already_expired"
    assert status(harness)["received"] == 0
    rid = _transcribe(harness, ["昨日の会話", "その続き"], seed=7207, recorded_at="2026-11-30T09:30:00+09:00")
    assert status(harness)["received"] == 1
    assert not harness.get("/v1/recall", day="今日", recording_id=rid).json()["results"]
    assert len(harness.get("/v1/recall", day="昨日", recording_id=rid).json()["results"]) == 2


def test_intake_status_is_read_only_bounded_and_shared_by_mcp(harness):
    for scope in ("ingest", "admin"):
        assert harness.get(PATH, scope=scope).status_code == 403
    assert harness.client.get(PATH).status_code == 401
    for params in ({"minutes": 0}, {"minutes": 1441}, {"source": "watch"}, {"expected": -1}):
        assert harness.get(PATH, **params).status_code == 422
    server = McpServer(harness.client, harness.tokens["read"])
    params = {"minutes": 30, "source": "auday", "expected": 2}
    result = _call(server, 1, "tools/call", {"name": "intake_status", "arguments": params})["result"]
    assert not result["isError"] and json.loads(result["content"][0]["text"]) == status(harness, **params)


def _local_clients(harness, feed, monkeypatch, token):
    monkeypatch.setenv("AGENTCH_READ_TOKEN", harness.tokens["read"])
    monkeypatch.setenv("AGENTCH_FEED_TOKEN", token)
    monkeypatch.setenv("HTTP_PROXY", "http://invalid.invalid")
    monkeypatch.setenv("AGENTCH_API_URL", "http://invalid.invalid")

    def client(*, base_url, trust_env, timeout):
        assert trust_env is False and timeout > 0
        return nullcontext({"http://127.0.0.1:8080": harness.client, "http://127.0.0.1:8090": feed}[base_url])

    monkeypatch.setattr("agentch.cli.httpx.Client", client)


def test_one_shot_cli_never_equates_failure_with_zero_or_prints_content(
    harness, feed, tmp_path, monkeypatch, capsys, caplog,
):
    token = _activate(harness)
    _local_clients(harness, feed, monkeypatch, token)
    cmd = ["sync-once", "--reader-dir", str(tmp_path / "private"), "--expected", "1"]
    assert main(cmd) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["sync"] == "no_new" and data["intake"]["missing"] == 1
    rid = _transcribe(harness, ["絶対に表示しない", "合成の本文"], seed=7204)
    with caplog.at_level(logging.INFO, logger="httpx"):
        caplog.clear()
        assert main(cmd) == 0
    output = capsys.readouterr()
    assert all(s not in output.out + output.err + caplog.text
               for s in (rid, token, "tfe_", "tfc2_", "合成", harness.tokens["read"]))
    data = json.loads(output.out)
    assert data["sync"] == "new" and data["added"] == 1 and data["intake"]["missing"] == 0
    assert main(cmd) == 0
    assert json.loads(capsys.readouterr().out)["sync"] == "no_new"
    monkeypatch.setenv("AGENTCH_FEED_TOKEN", token + "-revoked")
    assert main(cmd) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["sync"] == "sync_failed" and data["added"] is None and data["intake"]["received"] == 1


@pytest.mark.parametrize("failure", ["timeout", "bad_shape", "redirect"])
def test_receipt_status_outage_does_not_undo_a_successful_poll(
    harness, feed, tmp_path, monkeypatch, capsys, failure,
):
    token = _activate(harness)
    _local_clients(harness, feed, monkeypatch, token)
    _transcribe(harness, ["同期は続ける", "合成の本文"], seed=7205)

    def broken(*args, **kwargs):
        assert kwargs["follow_redirects"] is False
        if failure == "timeout":
            raise httpx.ReadTimeout("unreachable")
        return httpx.Response(307 if failure == "redirect" else 200, json={"token": "unprintable"})

    monkeypatch.setattr(harness.client, "get", broken)
    assert main(["sync-once", "--reader-dir", str(tmp_path / "private")]) == 1
    output = capsys.readouterr()
    assert "unprintable" not in output.out
    data = json.loads(output.out)
    assert data["intake"] is None and data["sync"] == "new" and data["added"] == 1


def test_missing_credentials_are_a_configuration_error_without_opening_state(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("AGENTCH_FEED_TOKEN", raising=False)
    monkeypatch.delenv("AGENTCH_READ_TOKEN", raising=False)
    path = tmp_path / "private"
    assert main(["sync-once", "--reader-dir", str(path)]) == 2
    assert not path.exists()
    assert "configuration error" in capsys.readouterr().err


@pytest.mark.parametrize("options", [
    ["--minutes", "0"], ["--minutes", "1441"], ["--expected", "-1"], ["--feed-port", "8080"],
    ["--api-port", "0"], ["--feed-port", "65536"],
])
def test_invalid_parameters_do_not_open_connections(monkeypatch, tmp_path, options):
    monkeypatch.setenv("AGENTCH_READ_TOKEN", "dummy-read")
    monkeypatch.setenv("AGENTCH_FEED_TOKEN", "dummy-feed")
    monkeypatch.setattr("agentch.cli.httpx.Client", lambda **kwargs: pytest.fail("unexpected connection"))
    assert main(["sync-once", "--reader-dir", str(tmp_path / "private"), *options]) == 2
