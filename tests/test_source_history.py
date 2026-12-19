"""Keep observed edits, surviving segment IDs and recorded clock decisions across server restores."""

from contextlib import closing
import sqlite3

import httpx
import pytest
from test_daily_recall import TODAY
from test_feed_reader import _copy_archive, reader
from test_transcript_feed import (
    _activate, _admin, _correct_segment, _erase_segment, _erase_transcript, _segment_ids, _transcribe, feed,
)

from agentch.feed_reader import SyncError


@pytest.mark.parametrize("kind", ["correction", "other_correction", "erase_one", "other_erasure", "clock"])
@pytest.mark.parametrize("probe", [False, True])
def test_an_older_unseen_or_conflicting_edit_cannot_replace_a_healthy_reader(
    harness, feed, tmp_path, kind, probe,
):
    token = _activate(harness)
    rid = _transcribe(harness, ["最初の計画です。", "最初の結果です。"], seed=9550, recorded_at=TODAY)
    first, second = _segment_ids(harness, rid)
    live = harness.settings.db_path
    unseen, good = tmp_path / "unseen.db", tmp_path / "good.db"
    _copy_archive(live, unseen)
    if kind in {"correction", "other_correction"}:
        _correct_segment(harness, rid, first, "訂正後の計画です。")
    elif kind == "clock":
        _admin(harness, "POST", f"/v1/admin/recordings/{rid}/clock-corrections",
               json={"start": "2026-12-01T09:01:00+09:00", "expected_revision": 0, "reason": "合成時計の差"})
    else:
        _erase_segment(harness, rid, first)
    _copy_archive(live, good)
    poll = reader(feed, token, tmp_path)
    source, = poll.sync().added
    delivery, = poll.pending()
    preserved = poll.validate_and_read(source)
    assert poll.acknowledge(delivery)
    _copy_archive(unseen, live)
    if kind == "other_correction":
        _correct_segment(harness, rid, first, "復元先だけで訂正した内容です。")
    if kind == "other_erasure":
        _erase_segment(harness, rid, second)
    poll = reader(feed, token, tmp_path)
    if probe:
        with pytest.raises(SyncError, match="history") as exc:
            poll.validate_and_read(source)
        assert rid not in str(exc.value) and "計画" not in str(exc.value)
    with pytest.raises(SyncError, match="history") as exc:
        poll.sync()
    assert rid not in str(exc.value) and "計画" not in str(exc.value)
    assert not poll.pending()
    _copy_archive(good, live)
    assert not poll.sync().updated
    assert poll.validate_and_read(source) == preserved


def test_a_later_clear_or_erasure_of_a_corrected_segment_is_a_new_decision(harness, feed, tmp_path):
    token = _activate(harness)
    rid = _transcribe(harness, ["元の文です。", "後の文です。"], seed=9551, recorded_at=TODAY)
    first, second = _segment_ids(harness, rid)
    _correct_segment(harness, rid, first, "訂正内容です。")
    poll = reader(feed, token, tmp_path)
    source, = poll.sync().added
    _admin(harness, "DELETE", f"/v1/admin/recordings/{rid}/segments/{first}/correction")
    assert poll.validate_and_read(source) is None
    assert poll.sync().updated == (source,)
    part = poll.validate_and_read(source)["segments"][0]
    assert part["text"] == "元の文です。" and part["transcript"]["history_version"] == 2
    _erase_segment(harness, rid, first)
    assert poll.sync().updated == (source,)
    assert [item["segment_id"] for item in poll.validate_and_read(source)["segments"]] == [second]
    _correct_segment(harness, rid, second, "新しい結論です。")
    assert poll.sync().updated == (source,)
    _erase_transcript(harness, rid)
    assert poll.sync().removed == (source,)
    store = tmp_path / "private" / "transcripts.sqlite3"
    assert all(text.encode() not in store.read_bytes() for text in ["元の文", "訂正内容", "新しい結論"])
    with closing(sqlite3.connect(store)) as conn:
        assert conn.execute("SELECT count(*) FROM source_history").fetchone() == (0,)


@pytest.mark.parametrize("tamper", ["missing_number", "inconsistent_number", "negative", "boolean", "overflow"])
def test_invalid_history_does_not_advance_the_reader_or_disclose_text(harness, feed, tmp_path, monkeypatch, tamper):
    token = _activate(harness)
    rid = _transcribe(harness, ["訂正前。"], seed=9552)
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "非公開の発言。")
    poll = reader(feed, token, tmp_path)
    get = feed.get

    def damaged(path, **kwargs):
        response = get(path, **kwargs)
        if not path.endswith("/transcripts"):
            return response
        data = response.json()
        transcript = data["items"][0]["segments"][0]["transcript"]
        transcript["history_version"] = {"missing_number": None, "inconsistent_number": 3,
                                         "negative": -1, "boolean": True, "overflow": 2**63}[tamper]
        if tamper == "overflow":
            transcript["version"] = transcript["history_version"]
        return httpx.Response(200, json=data, request=response.request)

    with monkeypatch.context() as patch:
        patch.setattr(feed, "get", damaged)
        with pytest.raises(SyncError) as exc:
            poll.sync()
        assert "非公開" not in str(exc.value) and rid not in str(exc.value)
    assert len(poll.sync().added) == 1


def test_upgrade_preserves_existing_revision_and_later_speaker_only_changes(harness, feed, tmp_path):
    token = _activate(harness)
    rid = _transcribe(harness, ["変更前です。"], seed=9553)
    backup = tmp_path / "server.db"
    _copy_archive(harness.settings.db_path, backup)
    first = _segment_ids(harness, rid)[0]
    _correct_segment(harness, rid, first, "訂正した発言です。")
    poll = reader(feed, token, tmp_path)
    sid, = poll.sync().added
    with closing(sqlite3.connect(tmp_path / "private" / "transcripts.sqlite3")) as conn:
        conn.execute("DROP TABLE source_history")
    with pytest.raises(SyncError, match="sync before"):
        poll.validate_and_read(sid)
    assert not poll.sync().added
    _admin(harness, "PUT", f"/v1/admin/recordings/{rid}/segments/{first}/speaker", json={"label": "A"})
    assert poll.sync().updated == (sid,)
    assert poll.validate_and_read(sid)["segments"][0]["speaker"]["label"] == "A"
    _copy_archive(backup, harness.settings.db_path)
    with pytest.raises(SyncError, match="history"):
        poll.sync()


def test_bad_local_progress_never_falls_back_to_saving_a_different_version(harness, feed, tmp_path):
    token = _activate(harness)
    rid = _transcribe(harness, ["先頭の発言。"], seed=9554)
    first = _segment_ids(harness, rid)[0]
    _correct_segment(harness, rid, first, "確認済み。")
    poll = reader(feed, token, tmp_path)
    poll.sync()
    with closing(sqlite3.connect(tmp_path / "private" / "transcripts.sqlite3")) as conn:
        conn.execute("UPDATE source_history SET history='[0,[null,null],0,[],[]]'")
        conn.commit()
    _correct_segment(harness, rid, first, "確認し直しました。")
    with pytest.raises(SyncError):
        poll.sync()
