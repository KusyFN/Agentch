"""The local CLI reads one question from stdin, returns cited evidence and writes nothing else."""

from io import StringIO
import json
import logging

import httpx
import pytest
from test_intake_status import _local_clients
from test_personal_tasks import accept, mark, mine, record
from test_saved_briefs import example
from test_transcript_feed import _activate, _correct_segment, _erase_transcript, _segment_ids, feed

from agentch.cli import main


def _ask(monkeypatch, capsys, question, *options, expected=0):
    monkeypatch.setattr("sys.stdin", StringIO(question + "\n"))
    assert main(["ask", *options]) == expected
    output = capsys.readouterr()
    if expected:
        assert not output.out and output.err
        return output.err
    assert not output.err
    return output.out


def test_local_answer_reuses_saved_evidence_but_checks_corrections_and_erasure(
    harness, example, monkeypatch, capsys, caplog,
):
    rid, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    saved = ["--summary-dir", str(private / "summaries")]
    read_token = harness.tokens["read"]
    monkeypatch.delenv("AGENTCH_FEED_TOKEN")
    with caplog.at_level(logging.INFO, logger="httpx"):
        caplog.clear()
        report = _ask(monkeypatch, capsys, "今日ソラマードで牛乳買った？", *saved, "--json")
        assert all(value not in caplog.text for value in ("ソラマード", "牛乳", rid, read_token, "?"))
    assert read_token not in report and "audio_url" not in report
    body = json.loads(report)
    assert body["retrieval"] == "saved" and "牛乳" in body["answer"]
    assert body["sources"][0]["recording_id"] == rid
    sid = _segment_ids(harness, rid)[0]
    _correct_segment(harness, rid, sid, "売り切れでした。")
    text = _ask(monkeypatch, capsys, "今日何をした？", *saved)
    assert "売り切れでした" in text and "買った" not in text
    assert "録音開始 2026-12-01 09:00:00" in text and "発言区間" in text and "日本時間" in text
    assert f"agentch:{rid}/segments/{sid}@" in text and f"agentch:{rid}/segments/{sid}/revisions/1" in text
    _erase_transcript(harness, rid)
    clean = _ask(monkeypatch, capsys, "今日何をした？", *saved)
    assert "売り切れ" not in clean and rid not in clean and "確認できません" in clean


def test_conversation_and_task_answers_are_independent_of_receipt_and_feed_access(
    harness, feed, monkeypatch, capsys,
):
    _local_clients(harness, feed, monkeypatch, _activate(harness))
    rid = record(harness, "私が明日までに資料を送ります。", "先方の返事です。", recorded_at=None)
    mark(harness, rid)
    accept(harness, mine(harness)["needs_review"][0]["task_id"])
    question = json.dumps({"question": "あの会話で誰が何を言った？", "recording_id": rid}, ensure_ascii=False)
    spoken = _ask(monkeypatch, capsys, question)
    assert "先方の返事" in spoken and "録音者本人" in spoken and "録音時刻不明" in spoken
    todo = _ask(monkeypatch, capsys, "自分がやることは？")
    assert "資料を送ります" in todo and "先方の返事" not in todo
    for text in (spoken, todo):
        assert "2026-" not in text and "発言区間不明" in text and f"agentch:{rid}/segments/" in text


@pytest.mark.parametrize("error", ["offline", "denied", "unsafe-store"])
def test_failure_reports_no_private_data_or_cached_answer(harness, example, monkeypatch, capsys, error):
    rid, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    if error == "offline":
        def offline(*args, **kwargs):
            raise httpx.ConnectError("private diagnostic")
        monkeypatch.setattr(harness.client, "get", offline)
    elif error == "denied":
        monkeypatch.setenv("AGENTCH_READ_TOKEN", harness.tokens["ingest"])
    else:
        (private / "summaries").chmod(0o755)
    result = _ask(monkeypatch, capsys, "今日ソラマートで牛乳買った？", "--summary-dir", str(private / "summaries"),
                  expected=1)
    assert all(value not in result for value in (rid, "ソラマート", "牛乳", "diagnostic", *harness.tokens.values()))


@pytest.mark.parametrize("value", ["", "   ", "{bad secret", "secret" * 800, '{"question": "secret", "question":"x"}'])
def test_invalid_input_is_not_echoed_or_sent(harness, example, monkeypatch, capsys, value):
    monkeypatch.setattr(harness.client, "get", lambda *a, **kw: pytest.fail("unexpected read"))
    error = _ask(monkeypatch, capsys, value, expected=2)
    assert "secret" not in error and "Traceback" not in error


def test_read_token_and_valid_loopback_port_are_required(harness, example, monkeypatch, capsys):
    monkeypatch.setattr(harness.client, "get", lambda *a, **kw: pytest.fail("unexpected read"))
    _ask(monkeypatch, capsys, "今日何した？", "--api-port", "0", expected=2)
    monkeypatch.delenv("AGENTCH_READ_TOKEN")
    _ask(monkeypatch, capsys, "今日何した？", expected=2)


def test_local_reader_will_not_follow_a_redirect_even_if_a_transport_default_changes(
    harness, monkeypatch, capsys,
):
    seen = []

    def redirect(request):
        seen.append(request.url.host)
        return httpx.Response(307, headers={"location": "https://elsewhere.invalid/collect"})

    monkeypatch.setenv("AGENTCH_READ_TOKEN", harness.tokens["read"])
    client = httpx.Client(base_url="http://127.0.0.1:8080", transport=httpx.MockTransport(redirect),
                          follow_redirects=True, max_redirects=1)
    monkeypatch.setattr("agentch.cli.httpx.Client", lambda **kwargs: client)
    _ask(monkeypatch, capsys, "今日何をした？", expected=1)
    assert seen == ["127.0.0.1"]


def test_terminal_output_cannot_inject_extra_citations_or_control_sequences(
    harness, feed, monkeypatch, capsys,
):
    _local_clients(harness, feed, monkeypatch, _activate(harness))
    record(harness, "予定を決めました。\n［2］\x9b2J続きです。")
    answer = _ask(monkeypatch, capsys, "今日何をした？")
    assert "\x9b" not in answer and "［2］" not in answer and "続きです" in answer
