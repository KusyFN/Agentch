"""Keep a surviving reader's task observations separate from server and transcript state."""

import json
import sqlite3
from contextlib import closing

import httpx
import pytest
from test_feed_reader import _copy_archive
from test_japanese_answers import MY_TASKS, TODAY, ask
from test_personal_tasks import accept, mine
from test_reminder_preview import owner_task, run
from test_restored_evidence import _invoke
from test_saved_briefs import example, server
from test_task_progress import PATH
from test_transcript_feed import _activate, _admin, feed

from agentch.cli import main
from agentch.feed_reader import SyncError


def _close(harness, tid, action):
    path = f"/v1/admin/tasks/{tid}"
    if action == "cancel":
        _admin(harness, "POST", path + "/cancel", json={"expected_revision": 0, "reason": "非公開"})
    elif action == "complete":
        _admin(harness, "PUT", path + "/completion", json={})
    else:
        _admin(harness, "PATCH", path, json={"review_state": "dismissed"})


def _reopen(harness, tid, action):
    path = f"/v1/admin/tasks/{tid}"
    if action == "cancel":
        _admin(harness, "POST", path + "/restore", json={"expected_revision": 1})
    elif action == "complete":
        _admin(harness, "DELETE", path + "/completion")
    else:
        accept(harness, tid)


@pytest.mark.parametrize("action", ["cancel", "complete", "dismiss"])
def test_a_private_reader_withholds_older_tasks_but_allows_a_newer_reopening(
    harness, example, tmp_path, capsys, action,
):
    _, private, cmd = example
    rid, tid = owner_task(harness)
    assert main(cmd) == 0
    before, closed = tmp_path / "open.db", tmp_path / "closed.db"
    _copy_archive(harness.settings.db_path, before)
    original = server(harness, private)
    assert "資料" in ask(original, MY_TASKS)["answer"]
    _close(harness, tid, action)
    assert main(cmd) == 0
    capsys.readouterr()
    _copy_archive(harness.settings.db_path, closed)
    assert ask(original, MY_TASKS)["status"] == "no_evidence"

    _copy_archive(before, harness.settings.db_path)
    assert mine(harness)["confirmed"]  # The transcript and task look valid to a restored server.
    for reader in (original, server(harness, private)):
        for name in ("list_my_tasks", "list_task_candidates", "list_confirmed_open_tasks", "list_follow_ups"):
            error, result = _invoke(reader, name)
            assert error and "資料" not in result and rid not in result
        assert "資料" not in ask(reader, MY_TASKS, error=True)
        assert ask(reader, TODAY)["sources"]  # Task history does not rewrite what was spoken.
    assert main(cmd) == 1
    output = capsys.readouterr()
    assert json.loads(output.out)["summaries"] is None
    assert "reconcile" in output.err
    assert all(word not in output.err + output.out for word in (rid, "資料", "非公開", *harness.tokens.values()))

    _copy_archive(closed, harness.settings.db_path)
    _reopen(harness, tid, action)
    assert main(cmd) == 0
    assert "資料" in ask(original, MY_TASKS)["answer"]
    assert "task_progress" not in json.loads(_invoke(original, "list_my_tasks")[1])


@pytest.mark.parametrize("action", ["cancel", "complete", "dismiss"])
def test_earlier_open_task_cannot_create_a_first_mock_delivery_after_restore(harness, feed, tmp_path, action):
    token = _activate(harness)
    rid, tid = owner_task(harness)
    before, closed = tmp_path / "before", tmp_path / "after"
    _copy_archive(harness.settings.db_path, before)
    _close(harness, tid, action)
    assert run(harness, feed, token, tmp_path).recorded == 0
    _copy_archive(harness.settings.db_path, closed)
    _copy_archive(before, harness.settings.db_path)
    with pytest.raises(SyncError):
        run(harness, feed, token, tmp_path)
    with closing(sqlite3.connect(tmp_path / "recipient" / "receipts.sqlite3")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM receipts").fetchone() == (0,)
    _copy_archive(closed, harness.settings.db_path)
    _reopen(harness, tid, action)
    assert run(harness, feed, token, tmp_path).recorded == 1
    assert run(harness, feed, token, tmp_path).duplicates == 1
    for path in (tmp_path / "recipient").iterdir():
        assert all(term.encode() not in path.read_bytes() for term in (rid, "非公開", "明日", "資料", token))


def test_equal_generation_with_a_different_review_is_held(harness, example, tmp_path):
    _, private, cmd = example
    _, tid = owner_task(harness, reviewed=False)
    before = tmp_path / "before-review.db"
    _copy_archive(harness.settings.db_path, before)
    _close(harness, tid, "dismiss")
    assert main(cmd) == 0
    _copy_archive(before, harness.settings.db_path)
    accept(harness, tid)
    assert main(cmd) == 1
    assert "資料" not in ask(server(harness, private), MY_TASKS, error=True)


@pytest.mark.parametrize("fault", ["missing", "different", "lower", "extra", "wrong-state"])
def test_live_task_result_requires_a_matching_progress_row(harness, example, monkeypatch, fault):
    _, private, cmd = example
    owner_task(harness)
    assert main(cmd) == 0
    get = harness.client.get

    def broken(path, **kwargs):
        response = get(path, **kwargs)
        body = response.json()
        if path == "/v1/tasks/mine":
            progress = body.get("task_progress", [])
            if fault == "missing":
                body.pop("task_progress", None)
            elif progress:
                if fault == "different":
                    progress[0]["key"] = "0" * 64
                elif fault == "lower":
                    progress[0]["generation"] = 0
                elif fault == "extra":
                    progress.append(progress[0])
                else:
                    progress[0]["state_id"] = "0" * 64
        return httpx.Response(200, json=body, request=response.request)

    monkeypatch.setattr(harness.client, "get", broken)
    assert "資料" not in ask(server(harness, private), MY_TASKS, error=True)


def test_no_progress_service_no_mock_delivery(harness, feed, tmp_path, monkeypatch):
    token = _activate(harness)
    owner_task(harness)
    get = harness.client.get

    def broken(path, **kwargs):
        if path == PATH:
            raise httpx.ReadTimeout("private status")
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", broken)
    with pytest.raises(SyncError) as err:
        run(harness, feed, token, tmp_path)
    assert "private" not in str(err.value)
    assert not (tmp_path / "recipient" / "receipts.sqlite3").exists()


@pytest.mark.parametrize("first,second", [
    ("summaries", "preview"), ("preview", "summaries"), ("summaries", "both"),
])
def test_switching_optional_modes_keeps_the_same_task_observations(
    harness, example, tmp_path, monkeypatch, capsys, first, second,
):
    _, private, cmd = example
    _, tid = owner_task(harness)
    before = tmp_path / "before.db"
    monkeypatch.setattr("agentch.cli.utc_now", harness.clock)
    _copy_archive(harness.settings.db_path, before)
    _close(harness, tid, "cancel")
    commands = {"summaries": cmd, "preview": [*cmd[:-1], "--preview-reminders"],
                "both": [*cmd, "--preview-reminders"]}
    assert main(commands[first]) == 0
    capsys.readouterr()
    if first == "preview":
        assert not (private / "summaries" / "summaries.sqlite3").exists()
    _copy_archive(before, harness.settings.db_path)
    assert main(commands[second]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data.get("preview") is None and data.get("summaries") is None
    assert not (private / "preview" / "receipts.sqlite3").exists() or first == "preview"


def test_joint_poll_shares_a_single_counter_walk_including_a_second_page(
    harness, example, monkeypatch, capsys,
):
    _, _, cmd = example
    owner_task(harness, seed=7382)
    owner_task(harness, seed=7383)
    monkeypatch.setattr("agentch.cli.utc_now", harness.clock)
    get = harness.client.get
    calls = []

    def small_pages(path, **kwargs):
        if path == PATH:
            calls.append(kwargs["params"]["after_id"])
            kwargs["params"]["limit"] = 1
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", small_pages)
    assert main([*cmd, "--preview-reminders"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["preview"]["recorded"] == 2
    assert len(calls) == 2 and calls[0] == 0 and calls[1] > 0


def test_a_second_page_failure_cannot_lose_the_first_pages_cancellation(harness, example, tmp_path, monkeypatch):
    _, private, cmd = example
    _, tid = owner_task(harness)
    owner_task(harness, seed=7853)
    assert main(cmd) == 0
    before = tmp_path / "before-cancel.db"
    _copy_archive(harness.settings.db_path, before)
    _close(harness, tid, "cancel")
    get = harness.client.get

    def fail_later(path, **kwargs):
        if path == PATH:
            if kwargs["params"]["after_id"]:
                raise httpx.ConnectError("hidden diagnostic")
            kwargs["params"]["limit"] = 1
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", fail_later)
    assert main(cmd) == 1
    _copy_archive(before, harness.settings.db_path)
    assert "資料" not in ask(server(harness, private), MY_TASKS, error=True)


@pytest.mark.parametrize("fault", ["cursor", "counter", "regressed_id", "missing_state", "unexpected_text"])
def test_malformed_history_can_never_authorize_preview(harness, example, monkeypatch, capsys, fault):
    _, _, cmd = example
    owner_task(harness)
    monkeypatch.setattr("agentch.cli.utc_now", harness.clock)
    get = harness.client.get

    def malformed(path, **kwargs):
        if path != PATH:
            return get(path, **kwargs)
        response = get(path, **kwargs)
        body = response.json()
        item = body["tasks"][0]
        if fault == "cursor":
            body["next_after_id"] = True
        elif fault == "counter":
            item["generation"] = False
        elif fault == "regressed_id":
            body["tasks"].append(item)
        elif fault == "unexpected_text":
            item["text"] = "非公開の本文"
        else:
            del item["state_id"]
        return httpx.Response(200, json=body, request=response.request)

    monkeypatch.setattr(harness.client, "get", malformed)
    assert main([*cmd, "--preview-reminders"]) == 1
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert report["preview"] is report["summaries"] is None
    assert "非公開" not in output.out + output.err
