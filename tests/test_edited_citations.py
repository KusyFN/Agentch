"""Validate a quoted segment against edits even when the server presents an unseen version."""

from contextlib import closing
import json
import sqlite3

import httpx
import pytest
from test_feed_reader import _copy_archive
from test_personal_tasks import accept, mark, mine, record
from test_restored_evidence import _invoke
from test_saved_briefs import example, server
from test_transcript_feed import _admin, _correct_segment, _erase_segment, _erase_transcript, _segment_ids, feed

from agentch.cli import main


@pytest.mark.parametrize("action", ["correction", "different_correction", "erase", "clock"])
def test_pre_sync_recording_version_cannot_hide_an_observed_edit_or_erasure_before_the_next_poll(
    harness, example, tmp_path, action,
):
    rid, private, cmd = example
    sid, other = _segment_ids(harness, rid)
    old = tmp_path / "before-first-poll.db"
    _copy_archive(harness.settings.db_path, old)
    if action == "erase":
        _erase_segment(harness, rid, sid)
    elif action == "clock":
        _admin(harness, "POST", f"/v1/admin/recordings/{rid}/clock-corrections",
               json={"start": "2026-12-01T09:05:00+09:00", "expected_revision": 0, "reason": "合成データの時計"})
    else:
        _correct_segment(harness, rid, sid, "現在の発言に訂正。")
    assert main(cmd) == 0
    connected = server(harness, private)
    assert not _invoke(connected, "recall_day", view="brief")[0]
    _copy_archive(old, harness.settings.db_path)
    if action == "different_correction":
        _correct_segment(harness, rid, sid, "ソラマートで違う品物を購入。")
    assert "ソラマート" in str(harness.search("ソラマート"))
    cases = [
        ("answer_question", {"question": "今日何をした？"}),
        ("answer_question", {"question": "あの会話で誰が何を言った？", "recording_id": rid}),
        ("recall_day", {"q": "ソラマート"}),
        ("search_transcripts", {"query": "ソラマート"}),
        ("get_transcript", {"recording_id": rid}),
        ("get_segment_context", {"recording_id": rid, "segment_id": other, "before": 1}),
    ]
    if action == "different_correction":
        cases.append(("get_segment_revision", {"recording_id": rid, "segment_id": sid, "version": 1}))
    for assistant in [connected, server(harness, private)]:
        for name, params in cases:
            error, text = _invoke(assistant, name, **params)
            assert error and "ソラマート" not in text, name
        assert "昨日の予定" in _invoke(assistant, "recall_day", day="昨日")[1]
        if action != "clock":
            # No expansion via daily context: this is the actual surviving sibling.
            assert "次の予定" in _invoke(assistant, "search_transcripts", query="次の予定")[1]
            assert "次の予定" in _invoke(assistant, "get_segment_context", recording_id=rid,
                                         segment_id=other, before=0, after=0)[1]


@pytest.mark.parametrize("action", ["correct", "erase"])
def test_reopened_owner_promise_does_not_return_through_a_task_or_notification_tool(
    harness, example, tmp_path, action,
):
    _, private, cmd = example
    rid = record(harness, "私が明日までに議事録を提出します。", "追加で確認します。")
    mark(harness, rid)
    task = mine(harness)["needs_review"][0]
    accept(harness, task["task_id"])
    old = tmp_path / "old-task.db"
    _copy_archive(harness.settings.db_path, old)
    first = _segment_ids(harness, rid)[0]
    if action == "correct":
        _correct_segment(harness, rid, first, "提出は取り消します。")
    else:
        _erase_segment(harness, rid, first)
    assert main(cmd) == 0
    _copy_archive(old, harness.settings.db_path)
    assert mine(harness)["confirmed"]
    for name in ["list_my_tasks", "list_confirmed_open_tasks", "list_follow_ups", "list_task_candidates"]:
        error, text = _invoke(server(harness, private), name)
        assert error and "議事録" not in text, name


def test_a_later_revision_is_searchable_but_an_unchanged_counter_with_a_new_source_needs_a_poll(
    harness, example,
):
    rid, private, cmd = example
    sid, other = _segment_ids(harness, rid)
    _correct_segment(harness, rid, sid, "最初の訂正。")
    assert main(cmd) == 0
    assistant = server(harness, private)
    _correct_segment(harness, rid, sid, "二度目の訂正。")
    assert "二度目の訂正" in _invoke(assistant, "recall_day", view="brief")[1]
    assert main(cmd) == 0
    _correct_segment(harness, rid, other, "関係のない訂正。")
    # A quote alone cannot prove whether this is another branch with an equal
    # revision. The full feed can compare the stored wording during the poll.
    assert _invoke(assistant, "search_transcripts", query="二度目")[0]
    assert "関係のない訂正" in _invoke(assistant, "search_transcripts", query="関係のない")[1]
    assert main(cmd) == 0
    assert "二度目の訂正" in _invoke(assistant, "search_transcripts", query="二度目")[1]
    _erase_transcript(harness, rid)
    assert main(cmd) == 0
    with closing(sqlite3.connect(private / "summaries" / "summaries.sqlite3")) as conn:
        assert conn.execute("SELECT count(*) FROM citation_history").fetchone() == (0,)


@pytest.mark.parametrize("fault", ["huge_revision", "boolean", "missing", "invalid_id", "no_version", "unknown_id"])
def test_invalid_citation_metadata_cannot_bypass_saved_edits(harness, example, monkeypatch, fault):
    rid, private, cmd = example
    sid = _segment_ids(harness, rid)[0]
    _correct_segment(harness, rid, sid, "現在の訂正。")
    assert main(cmd) == 0
    original = harness.client.get

    def altered(path, **kwargs):
        response = original(path, **kwargs)
        payload = response.json()
        entry = payload["results"][0]
        payload["source_versions"][rid] = "tfv_" + "e" * 32
        if fault == "huge_revision":
            entry["transcript"]["history_version"] = 2**63
        elif fault == "boolean":
            entry["transcript"]["history_version"] = True
        elif fault == "missing":
            del entry["transcript"]["history_version"]
        elif fault == "invalid_id":
            entry["citation"]["segment_id"] = True
        elif fault == "no_version":
            payload["source_versions"][rid] = None
        else:
            entry["citation"]["segment_id"] = sid + 100
        return httpx.Response(200, json=payload, request=response.request)

    monkeypatch.setattr(harness.client, "get", altered)
    error, text = _invoke(server(harness, private), "search_transcripts", query="現在の訂正")
    assert error and "現在の訂正" not in text


def test_legacy_summary_needs_upgrade_and_receives_only_publication_metadata(harness, example):
    rid, private, cmd = example
    sid, other = _segment_ids(harness, rid)
    _correct_segment(harness, rid, sid, "手動の訂正。")
    _erase_segment(harness, rid, other)
    assert main(cmd) == 0
    summaries = private / "summaries" / "summaries.sqlite3"
    with closing(sqlite3.connect(summaries)) as conn:
        conn.execute("DROP TABLE citation_history")
    assert _invoke(server(harness, private), "recall_day", view="brief")[0]
    assert main(cmd) == 0
    assert "手動の訂正" in _invoke(server(harness, private), "recall_day", view="brief")[1]
    with closing(sqlite3.connect(summaries)) as conn:
        key, version, changed, revisions = conn.execute("SELECT * FROM citation_history").fetchone()
        assert len(key) == 64 and version.startswith("tfv_") and changed == 0
        assert json.loads(revisions) == {str(sid): 1}
    with closing(sqlite3.connect(private / "transcripts.sqlite3")) as conn:
        history = json.loads(conn.execute("SELECT history FROM source_history").fetchone()[0])
        assert history[-1][str(sid)][1].encode() not in summaries.read_bytes()
