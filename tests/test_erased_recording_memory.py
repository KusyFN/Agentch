"""A whole-recording erasure applies even to versions that the reader has never seen."""

from contextlib import closing
import json
import sqlite3

import httpx
import pytest
from conftest import standard_wav, texts_script
from test_daily_recall import TODAY
from test_feed_reader import _copy_archive, reader
from test_japanese_answers import CONVERSATION
from test_restored_evidence import _invoke
from test_saved_briefs import example, server
from test_transcript_feed import _activate, _correct_segment, _erase_transcript, _segment_ids, _transcribe, feed

from agentch.cli import main
from agentch.feed_reader import SyncError
from agentch.providers import FakeTranscriptionProvider


@pytest.mark.parametrize("seen_before_erasure", [True, False])
def test_a_previously_unseen_version_is_blocked_even_before_another_poll(
    harness, example, tmp_path, seen_before_erasure, capsys,
):
    rid, private, cmd = example
    unseen = tmp_path / "unseen.db"
    _copy_archive(harness.settings.db_path, unseen)
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "別の話に訂正しました。")
    if seen_before_erasure:
        assert main(cmd) == 0
    _erase_transcript(harness, rid)
    assert main(cmd) == 0
    capsys.readouterr()
    assert "ソラマート" not in str(_invoke(server(harness, private), "recall_day", view="brief"))
    _copy_archive(unseen, harness.settings.db_path)
    assert "ソラマート" in str(harness.search("ソラマート"))
    cases = [
        ("answer_question", {"question": CONVERSATION, "recording_id": rid}),
        ("answer_question", {"question": "今日何をした？"}),
        ("recall_day", {"q": "ソラマート"}),
        ("search_transcripts", {"query": "ソラマート"}),
        ("get_transcript", {"recording_id": rid}),
    ]
    for _ in range(2):
        assistant = server(harness, private)
        leaked = []
        for name, params in cases:
            error, message = _invoke(assistant, name, **params)
            if not error or "ソラマート" in message:
                leaked.append(name)
        assert not leaked
        assert "昨日の予定" in _invoke(assistant, "recall_day", day="昨日")[1]
        assert main(cmd) == 1
        report = capsys.readouterr()
        assert json.loads(report.out)["summaries"] is None
        assert rid not in report.out + report.err
        assert "ソラマート".encode() not in (private / "summaries" / "summaries.sqlite3").read_bytes()


def test_server_restored_before_completion_cannot_reintroduce_the_erased_recording_as_a_new_source(
    harness, feed, tmp_path,
):
    token = _activate(harness)
    rid = harness.upload_ok(standard_wav(9451), recorded_at=TODAY)
    before = tmp_path / "not-yet-transcribed.db"
    _copy_archive(harness.settings.db_path, before)

    def finish():
        provider = FakeTranscriptionProvider(script=texts_script({rid: ["削除対象です。", "別の発言です。"]}))
        harness.drain(harness.make_worker(provider))

    finish()
    original, = reader(feed, token, tmp_path).sync().added
    _erase_transcript(harness, rid)
    poll = reader(feed, token, tmp_path)
    assert poll.sync().removed == (original,)
    assert poll.acknowledge(poll.pending()[0])
    _copy_archive(before, harness.settings.db_path)
    finish()
    assert "削除対象" in str(harness.search("削除対象"))
    changed = reader(feed, token, tmp_path).sync()
    assert changed.rewound and not changed.added and not changed.updated
    path = tmp_path / "private" / "transcripts.sqlite3"
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT count(*) FROM sources WHERE payload IS NOT NULL").fetchone() == (0,)
    assert "削除対象".encode() not in path.read_bytes()


def test_first_download_of_an_erasure_preserves_the_pending_removal_after_restart(harness, feed, tmp_path):
    token = _activate(harness)
    rid = _transcribe(harness, ["消去済み。"], seed=9452)
    _erase_transcript(harness, rid)
    poll = reader(feed, token, tmp_path)
    assert not poll.sync().added
    delivery, = reader(feed, token, tmp_path).pending()
    assert delivery.version is None
    assert poll.acknowledge(delivery)
    poll.sync()
    assert not poll.pending()
    assert len(list(poll.erased_recordings())) == 1
    assert rid.encode() not in (tmp_path / "private" / "transcripts.sqlite3").read_bytes()


def test_upgrade_recovers_erased_id_by_matching_replay_and_keeps_other_transcripts(
    harness, example, tmp_path, capsys,
):
    rid, private, cmd = example
    backup = tmp_path / "old.db"
    _copy_archive(harness.settings.db_path, backup)
    _erase_transcript(harness, rid)
    assert main(cmd) == 0
    # Recreate the client schema from before whole-recording guards.
    with closing(sqlite3.connect(private / "transcripts.sqlite3")) as conn:
        conn.execute("DROP TABLE source_history")
        conn.execute("DROP TABLE source_recordings")
    with closing(sqlite3.connect(private / "summaries" / "summaries.sqlite3")) as conn:
        conn.execute("DROP TABLE citation_history")
        conn.execute("DROP TABLE erased_recordings")
    assert _invoke(server(harness, private), "recall_day", view="brief")[0]
    assert main(cmd) == 0
    assert "昨日の予定" in _invoke(server(harness, private), "recall_day", day="昨日")[1]
    _copy_archive(backup, harness.settings.db_path)
    error, text = _invoke(server(harness, private), "recall_day", view="brief")
    assert error and "ソラマート" not in text
    assert main(cmd) == 1
    output = capsys.readouterr()
    assert rid not in output.out + output.err


def test_modified_recording_id_during_source_replay_does_not_rebind_an_event(
    harness, feed, tmp_path, monkeypatch,
):
    token = _activate(harness)
    rid = _transcribe(harness, ["最初の発言。"], seed=9453)
    poll = reader(feed, token, tmp_path)
    sid, = poll.sync().added
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "訂正しました。")
    get = feed.get

    def substitute(path, **kwargs):
        response = get(path, **kwargs)
        if not path.endswith("/transcripts"):
            return response
        body = response.json()
        body["items"][0]["recording_id"] = "rec_" + "0" * 32
        return httpx.Response(200, json=body, request=response.request)

    with monkeypatch.context() as patch:
        patch.setattr(feed, "get", substitute)
        with pytest.raises(SyncError):
            poll.sync()
    assert poll.sync().updated == (sid,)
    assert poll.validate_and_read(sid)["recording_id"] == rid
