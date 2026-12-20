"""Optional brief and preview settings can change from one poll to the next."""

import json
from contextlib import closing
import sqlite3

import httpx
import pytest
from test_feed_reader import _copy_archive
from test_reminder_preview import owner_task
from test_restored_evidence import _invoke
from test_saved_briefs import example, server
from test_task_history import _close
from test_task_progress import PATH
from test_transcript_feed import _correct_segment, _erase_segment, _erase_transcript, _segment_ids, feed

from agentch.cli import main


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("change", ["update", "erase_one", "erase_all"])
def test_a_poll_without_new_briefs_must_still_withdraw_the_old_evidence(
    harness, example, tmp_path, capsys, monkeypatch, preview, change,
):
    rid, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    assistant = server(harness, private)
    assert "ソラマート" in _invoke(assistant, "recall_day", view="brief")[1]
    original = tmp_path / "original.db"
    _copy_archive(harness.settings.db_path, original)
    sid = _segment_ids(harness, rid)[0]
    if change == "erase_all":
        _erase_transcript(harness, rid)
    elif change == "erase_one":
        _erase_segment(harness, rid, sid)
    else:
        _correct_segment(harness, rid, sid, "購入は取り消し。")
    get = harness.client.get
    reads = []

    def counted(path, **kwargs):
        reads.append(path)
        return get(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(harness.client, "get", counted)
        assert main([*cmd[:-1], "--preview-reminders"] if preview else cmd[:-1]) == 0
    result = json.loads(capsys.readouterr().out)
    assert "summaries" not in result and "/v1/recall" not in reads
    saved = (private / "summaries" / "summaries.sqlite3").read_bytes()
    assert "ソラマート".encode() not in saved and "昨日の予定".encode() in saved
    _copy_archive(original, harness.settings.db_path)
    for client in (assistant, server(harness, private)):
        for name, arguments in [("recall_day", {"view": "brief"}), ("search_transcripts", {"query": "ソラマート"})]:
            failed, text = _invoke(client, name, **arguments)
            assert failed and "ソラマート" not in text
        assert "昨日の予定" in _invoke(client, "recall_day", day="昨日")[1]
    assert reads.count(PATH) == 1


@pytest.mark.parametrize("first", ["summary", "preview"])
def test_a_plain_poll_remembers_a_cancellation_even_if_neither_option_was_requested(
    harness, example, tmp_path, monkeypatch, capsys, first,
):
    _, private, cmd = example
    monkeypatch.setattr("agentch.cli.utc_now", harness.clock)
    _, tid = owner_task(harness)
    before = tmp_path / "open.db"
    _copy_archive(harness.settings.db_path, before)
    if first == "preview":
        assert main([*cmd[:-1], "--preview-reminders"]) == 0
    else:
        assert main(cmd) == 0
    capsys.readouterr()
    _close(harness, tid, "cancel")
    assert main(cmd[:-1]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["sync"] == "no_new" and "summaries" not in report and "preview" not in report
    _copy_archive(before, harness.settings.db_path)
    if first == "summary":
        failed, text = _invoke(server(harness, private), "list_my_tasks")
        assert failed and "資料" not in text
    else:
        assert not (private / "summaries" / "summaries.sqlite3").exists()
    assert main([*cmd[:-1], "--preview-reminders"]) == 1
    assert json.loads(capsys.readouterr().out)["preview"] is None


def test_task_outage_does_not_undo_withdrawals_or_report_a_successful_plain_poll(
    harness, example, tmp_path, capsys, monkeypatch,
):
    rid, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    old = tmp_path / "old.db"
    _copy_archive(harness.settings.db_path, old)
    _erase_transcript(harness, rid)
    get = harness.client.get

    def broken(path, **kwargs):
        if path == PATH:
            raise httpx.ReadTimeout("秘密の入力")
        return get(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(harness.client, "get", broken)
        assert main(cmd[:-1]) == 1
    result = capsys.readouterr()
    report = json.loads(result.out)
    assert report["removed"] == 1 and report["history"] == "failed"
    assert all(v not in result.err + result.out for v in ("秘密の入力", rid, *harness.tokens.values()))
    _copy_archive(old, harness.settings.db_path)
    assert _invoke(server(harness, private), "recall_day", view="brief")[0]


@pytest.mark.parametrize("target", ["summaries.sqlite3", "task-progress.sqlite3"])
def test_unsafe_existing_database_prevents_preview_and_is_never_overwritten(
    harness, example, tmp_path, capsys, target,
):
    _, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    original = private / "summaries" / target
    moved = original.rename(tmp_path / target)
    original.symlink_to(moved)
    before = moved.read_bytes()
    assert main([*cmd[:-1], "--preview-reminders"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["preview"] is None and result["history"] == "failed"
    assert not (private / "preview").exists() and moved.read_bytes() == before


def test_fresh_plain_poll_does_not_opt_in_or_request_progress(harness, example, monkeypatch):
    _, private, cmd = example
    get = harness.client.get

    def avoid_optional_reads(path, **kwargs):
        assert path not in (PATH, "/v1/recall", "/v1/tasks/mine")
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", avoid_optional_reads)
    assert main(cmd[:-1]) == 0
    assert not (private / "summaries").exists()
    with closing(sqlite3.connect(private / "transcripts.sqlite3")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sources").fetchone() == (2,)


def test_missing_task_history_beside_saved_quotes_requires_reconciliation(harness, example, capsys):
    _, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    lost = private / "summaries" / "task-progress.sqlite3"
    lost.rename(private / "saved-history.db")
    for args in [cmd[:-1], [*cmd[:-1], "--preview-reminders"]]:
        assert main(args) == 1
        output = capsys.readouterr()
        assert json.loads(output.out)["history"] == "failed" and "reconcile" in output.err
        assert not lost.exists() and not (private / "preview").exists()
    (private / "saved-history.db").rename(lost)
    assert main(cmd[:-1]) == 0


def test_plain_poll_cannot_bind_old_quotes_to_a_changed_credential(harness, example, capsys):
    _, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    db = private / "summaries" / "summaries.sqlite3"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE snapshot SET tag=?", (b"invalid",))
        conn.commit()
    assert main(cmd[:-1]) == 1
    report = capsys.readouterr()
    assert json.loads(report.out)["history"] == "failed"
    assert "ソラマート" not in report.out + report.err
    assert _invoke(server(harness, private), "recall_day", view="brief")[0]
    assert main(cmd) == 0
    assert "ソラマート" in _invoke(server(harness, private), "recall_day", view="brief")[1]
