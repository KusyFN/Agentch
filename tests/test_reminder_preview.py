"""Read-only candidate checks and a local mock recipient. Never sends a message."""

from contextlib import closing
import json
import sqlite3

import httpx
import pytest
from test_intake_status import _local_clients
from test_personal_tasks import accept, mark, mine, record
from test_transcript_feed import (
    _activate, _admin, _copy_archive, _correct_segment, _erase_transcript, _segment_ids, feed,
)

from agentch import reminder_preview
from agentch.cli import main
from agentch.feed_reader import FeedReader, SyncError


def owner_task(harness, *, seed=7400, text="私が明日までに資料を提出します。", reviewed=True, **params):
    rid = record(harness, text, "聞きました。", seed=seed, **params)
    mark(harness, rid)
    tasks = harness.get("/v1/tasks", limit=100).json()["tasks"]
    task = next(t for t in tasks if t["source"]["recording_id"] == rid)
    if reviewed:
        accept(harness, task["task_id"])
    return rid, task["task_id"]


def run(harness, feed, token, tmp_path, limit=1):
    reader = FeedReader(feed, token, tmp_path / "reader")
    reader.sync()
    return reminder_preview.preview(
        harness.client, harness.tokens["read"], reader, tmp_path / "recipient", clock=harness.clock, limit=limit,
    )


def test_only_confirmed_near_term_owner_promises_with_live_evidence_and_feed_scope(harness, feed, tmp_path):
    owner_task(harness, seed=7401)  # Before activation, still readable on the main API.
    token = _activate(harness)
    _, pending = owner_task(harness, seed=7402, reviewed=False)
    owner_task(harness, seed=7403, text="先方が明日までに送ります。")
    owner_task(harness, seed=7404, text="動画では私が明日までに提出します。")
    owner_task(harness, seed=7405, text="私が資料を確認します。")
    owner_task(harness, seed=7406, recorded_at=None)
    owner_task(harness, seed=7407, text="私が2026-12-20までに資料を送ります。")
    owner_task(harness, seed=7408, text="私が12月2日までに資料を送ります。")  # Guessed year.
    other, _ = owner_task(harness, seed=7409)
    mark(harness, other, "B")
    rid, eligible = owner_task(harness, seed=7410)
    result = run(harness, feed, token, tmp_path)
    assert (result.recorded, result.duplicates) == (1, 0)
    result = run(harness, feed, token, tmp_path)
    assert result.duplicates == 1
    accept(harness, pending)
    # An approval is important even if the feed itself had no new completion.
    again = run(harness, feed, token, tmp_path, limit=2)
    assert (again.recorded, again.duplicates) == (1, 1)
    assert mine(harness, task_id=eligible)["confirmed"][0]["reminder"]["change_key"].endswith(":2026-12-02:accepted")
    # No message, person, date, recording id or token in the fake recipient.
    for path in (tmp_path / "recipient").iterdir():
        data = path.read_bytes()
        for value in (rid, "明日", "2026-12-02", token, harness.tokens["read"]):
            assert value.encode() not in data


def test_an_adjacent_correction_can_identify_a_video_even_after_approval(harness, feed, tmp_path):
    token = _activate(harness)
    rid = record(harness, "音が聞こえます。", "私が明日までに資料を送ります。")
    mark(harness, rid, "B")
    task, = mine(harness)["needs_review"]
    accept(harness, task["task_id"])
    assert mine(harness, task_id=task["task_id"])["confirmed"]
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "これから動画を再生します。")
    assert not mine(harness, task_id=task["task_id"])["confirmed"]
    assert run(harness, feed, token, tmp_path).recorded == 0
    # Another recording with the same timestamp has its own context and remains eligible.
    owner_task(harness, seed=7490)
    assert run(harness, feed, token, tmp_path).recorded == 1


def test_japan_midnight_moves_the_window_without_double_counting_the_same_deadline(harness, feed, tmp_path):
    token = _activate(harness)
    owner_task(harness, text="私が明後日までに提出します。")
    harness.clock.advance(hours=11, minutes=59)
    result = run(harness, feed, token, tmp_path)
    assert result.recorded == 0
    harness.clock.advance(minutes=1)
    result = run(harness, feed, token, tmp_path)
    assert result.recorded == 1
    harness.clock.advance(days=1)
    result = run(harness, feed, token, tmp_path)
    assert result.duplicates == 1
    harness.clock.advance(days=1)
    result = run(harness, feed, token, tmp_path)
    assert result.recorded == result.duplicates == 0


@pytest.mark.parametrize("change", ["correct", "erase", "reassign", "cancel", "complete", "reopen"])
def test_change_between_scan_and_final_read_holds_the_reminder(harness, feed, tmp_path, monkeypatch, change):
    token = _activate(harness)
    rid, task_id = owner_task(harness)
    get = harness.client.get
    mid = False

    def edit_on_lookup(path, **kwargs):
        nonlocal mid
        assert kwargs["follow_redirects"] is False
        if kwargs["params"].get("task_id") == task_id:
            mid = True
            url = f"/v1/admin/tasks/{task_id}"
            if change == "correct":
                _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "取りやめます。")
            elif change == "erase":
                _erase_transcript(harness, rid)
            elif change == "reassign":
                mark(harness, rid, "B")
            elif change == "cancel":
                _admin(harness, "POST", url + "/cancel", json={"expected_revision": 0, "reason": "合成"})
            else:
                _admin(harness, "PUT", url + "/completion", json={})
                if change == "reopen":
                    _admin(harness, "DELETE", url + "/completion")
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", edit_on_lookup)
    result = run(harness, feed, token, tmp_path)
    assert result.recorded == 0
    assert mid


def test_response_lost_after_recipient_commit_and_reader_restore_never_duplicate(harness, feed, tmp_path, monkeypatch):
    token = _activate(harness)
    owner_task(harness, seed=7411)
    reader = FeedReader(feed, token, tmp_path / "reader")
    reader.sync()
    reader_path = tmp_path / "reader" / "transcripts.sqlite3"
    _copy_archive(reader_path, tmp_path / "reader_snapshot")
    owner_task(harness, seed=7412)
    receive = reminder_preview._receive

    def lost_response(conn, key):
        assert receive(conn, key)
        raise SyncError("lost response")

    with monkeypatch.context() as m:
        m.setattr(reminder_preview, "_receive", lost_response)
        with pytest.raises(SyncError):
            run(harness, feed, token, tmp_path)
    _copy_archive(tmp_path / "reader_snapshot", reader_path)
    result = run(harness, feed, token, tmp_path)
    assert (result.recorded, result.duplicates) == (1, 1)
    result = run(harness, feed, token, tmp_path)
    assert result.duplicates == 2


def test_reused_task_id_after_archive_restore_is_a_distinct_source(harness, feed, tmp_path):
    token = _activate(harness)
    archive = harness.settings.db_path
    _copy_archive(archive, tmp_path / "snapshot")
    rid, task = owner_task(harness, seed=7413)
    result = run(harness, feed, token, tmp_path)
    assert result.recorded == 1
    _copy_archive(tmp_path / "snapshot", archive)
    other, reused = owner_task(harness, seed=7414)
    assert task == reused and rid != other
    result = run(harness, feed, token, tmp_path)
    assert result.recorded == 1


def test_a_failed_reread_cannot_schedule_a_cached_promise(harness, feed, tmp_path, monkeypatch):
    token = _activate(harness)
    owner_task(harness)
    get = harness.client.get

    def fail_on_lookup(path, **kwargs):
        if "task_id" in kwargs["params"]:
            raise httpx.ReadTimeout("do not log this")
        return get(path, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(harness.client, "get", fail_on_lookup)
        with pytest.raises(SyncError, match="task"):
            run(harness, feed, token, tmp_path)
    result = run(harness, feed, token, tmp_path)
    assert result.recorded == 1


def test_cli_preview_is_opt_in_read_only_and_counts_only(harness, feed, tmp_path, monkeypatch, capsys):
    token = _activate(harness)
    rid, _ = owner_task(harness)
    _local_clients(harness, feed, monkeypatch, token)
    monkeypatch.setattr("agentch.cli.utc_now", harness.clock)
    directory = tmp_path / "private"
    cmd = ["sync-once", "--reader-dir", str(directory)]
    assert main(cmd) == 0
    assert "preview" not in json.loads(capsys.readouterr().out)
    assert not (directory / "preview").exists()
    for expected in (1, 0):
        assert main([*cmd, "--preview-reminders"]) == 0
        output = capsys.readouterr()
        assert rid not in output.out and "提出" not in output.out
        assert json.loads(output.out)["preview"] == {"recorded": expected, "duplicates": 1 - expected}
    with closing(sqlite3.connect(harness.settings.db_path)) as conn:
        assert conn.execute("SELECT count(*) FROM follow_up_ledger").fetchone()[0] == 0


def test_a_rename_does_not_renotify_and_an_erasure_survives_server_only_rollback(harness, feed, tmp_path):
    token = _activate(harness)
    rid, _ = owner_task(harness)
    snapshot = tmp_path / "snapshot"
    _copy_archive(harness.settings.db_path, snapshot)
    initial = run(harness, feed, token, tmp_path)
    assert initial.recorded == 1
    _admin(harness, "PUT", f"/v1/admin/recordings/{rid}/speakers/A", json={"display_name": "合成の名前"})
    renamed = run(harness, feed, token, tmp_path)
    assert renamed.recorded == 0 and renamed.duplicates == 1
    _erase_transcript(harness, rid)
    erased = run(harness, feed, token, tmp_path)
    assert erased.recorded == erased.duplicates == 0
    _copy_archive(snapshot, harness.settings.db_path)
    restored = run(harness, feed, token, tmp_path)
    assert restored.recorded == restored.duplicates == 0


def test_failed_preview_is_not_reported_as_a_zero_or_a_failed_feed_commit(harness, feed, tmp_path, monkeypatch, capsys):
    token = _activate(harness)
    owner_task(harness)
    _local_clients(harness, feed, monkeypatch, token)
    monkeypatch.setattr("agentch.cli.utc_now", harness.clock)
    get = harness.client.get

    def fail_task_read(path, **kwargs):
        if path == "/v1/tasks/mine":
            return httpx.Response(503, json={"private": "not-for-output"})
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", fail_task_read)
    args = ["sync-once", "--reader-dir", str(tmp_path / "private"), "--preview-reminders"]
    assert main(args) == 1
    output = capsys.readouterr()
    data = json.loads(output.out)
    assert data["sync"] == "new" and data["preview"] is None
    assert "not-for-output" not in output.out + output.err
    monkeypatch.setattr(harness.client, "get", get)
    monkeypatch.setenv("AGENTCH_FEED_TOKEN", "revoked_dummy")
    assert main(args) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["sync"] == "sync_failed" and data["preview"] is None
    monkeypatch.setenv("AGENTCH_FEED_TOKEN", token)
    assert main(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["sync"] == "no_new" and data["preview"]["recorded"] == 1
