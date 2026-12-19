"""A private reader against a real, read-only TestClient feed. No live accounts or notifications."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

import httpx
import pytest
from conftest import Harness
from fastapi.testclient import TestClient
from test_transcript_feed import (
    _activate, _admin, _copy_archive, _correct_segment, _erase_segment, _erase_transcript,
    _segment_ids, _transcribe, feed,
)

from agentch.db import connect
from agentch.feed_reader import FeedReader, SyncError
from agentch.timeutil import to_ms
from agentch.transcript_feed import create_credential, revoke_credential, rotate_credential


def reader(feed, token, tmp_path):
    return FeedReader(feed, token, tmp_path / "private", max_text_bytes=4096)


def test_late_completion_full_unicode_text_real_clocks_and_no_historical_backfill(
    harness: Harness, feed: TestClient, tmp_path: Path,
):
    _transcribe(harness, ["有効化前の録音", "配信しない"], seed=6800)
    token = _activate(harness)
    poll = reader(feed, token, tmp_path)
    assert not poll.sync().added
    text = ["う\u3099🌴" * 1200, "時計は直さない"]
    rid = _transcribe(harness, text, seed=6801, recorded_at=None)
    early = _transcribe(harness, ["前の週の会議", "遅れて文字起こし"], seed=6802,
                        recorded_at="2026-11-24T12:30:00+09:00")
    first, second = poll.sync().added
    data = poll.validate_and_read(first)
    assert data["recording_id"] == rid
    assert [part["text"] for part in data["segments"]] == text
    assert data["recording"]["recording_time"]["source_start"] is None
    assert data["recording"]["received_at"] and data["completed_at"]
    assert data["watch_marks"] is None
    assert data["segments"][0]["speech_time"]["spoken_at"] is None
    assert data["segments"][0]["speaker"]["label"] is None
    other = poll.validate_and_read(second)
    assert other["recording_id"] == early
    assert other["recording"]["recording_time"]["source_start"].startswith("2026-11-24")
    assert other["segments"][0]["speech_time"]["spoken_within"]["end"]
    assert not reader(feed, token, tmp_path).sync().added
    for file in (tmp_path / "private").iterdir():
        assert file.stat().st_mode & 0o077 == 0
        assert token.encode() not in file.read_bytes()


def test_drop_previously_read_text_when_edited_even_if_there_are_no_new_completions(harness, feed, tmp_path):
    token = _activate(harness)
    rid = _transcribe(harness, ["買いに行く", "保留"], seed=6803)
    sid, tail = _segment_ids(harness, rid)
    poll = reader(feed, token, tmp_path)
    (source,) = poll.sync().added
    _correct_segment(harness, rid, sid, "もう買った")
    assert poll.validate_and_read(source) is None
    _admin(harness, "PUT", f"/v1/admin/recordings/{rid}/segments/{sid}/speaker", json={"label": "A"})
    _admin(harness, "PUT", f"/v1/admin/recordings/{rid}/self-speaker", json={"label": "A"})
    _erase_segment(harness, rid, tail)
    assert poll.sync().updated == (source,)
    (part,) = poll.validate_and_read(source)["segments"]
    assert part["text"] == "もう買った"
    assert part["transcript"]["kind"] == "human_correction" and part["transcript"]["evidence_ref"]
    assert part["speaker"]["relation_to_owner"] == "self"
    _erase_transcript(harness, rid)
    assert poll.sync().removed == (source,)
    assert poll.validate_and_read(source) is None
    assert not poll.sync().removed
    assert all("もう買った".encode() not in p.read_bytes() for p in (tmp_path / "private").iterdir())


@pytest.mark.parametrize("action", ["correct", "erase_segment", "erase_all"])
def test_never_combine_pages_from_different_versions(harness, feed, tmp_path, monkeypatch, action):
    token = _activate(harness)
    rid = _transcribe(harness, ["元" * 3000, "次の発言"], seed=6804)
    sid = _segment_ids(harness, rid)[0]
    get = feed.get
    changed = False

    def change_between_pages(path, **kwargs):
        nonlocal changed
        response = get(path, **kwargs)
        if not changed and path.endswith("/transcripts"):
            changed = True
            if action == "correct":
                _correct_segment(harness, rid, sid, "訂正した")
            elif action == "erase_segment":
                _erase_segment(harness, rid, sid)
            else:
                _erase_transcript(harness, rid)
        return response

    monkeypatch.setattr(feed, "get", change_between_pages)
    poll = reader(feed, token, tmp_path)
    result = poll.sync()
    assert changed
    if action == "erase_all":
        assert not result.added
    else:
        (source,) = result.added
        expected = ["訂正した", "次の発言"] if action == "correct" else ["次の発言"]
        assert [s["text"] for s in poll.validate_and_read(source)["segments"]] == expected


@pytest.mark.parametrize("fault", ["outage", "bad_offset", "repeated", "cut", "redirect", "bad_validity"])
def test_failed_page_does_not_commit_a_partial_batch(harness, feed, tmp_path, monkeypatch, fault):
    token = _activate(harness)
    poll = reader(feed, token, tmp_path)
    poll.sync()
    _transcribe(harness, ["一つ目", "末尾"], seed=6805)
    _transcribe(harness, ["二" * 3000, "次の発言"], seed=6806)
    get = feed.get
    pages = 0

    def damaged(path, **kwargs):
        nonlocal pages
        assert kwargs["follow_redirects"] is False
        response = get(path, **kwargs)
        if path.endswith("/validity") and fault == "bad_validity":
            return httpx.Response(200, json={**response.json(), "sources": []})
        if path.endswith("/transcripts"):
            pages += 1
        if pages != 3 or not path.endswith("/transcripts"):
            return response
        data = response.json()
        item = data["items"][0]
        if fault == "outage":
            raise httpx.ReadTimeout("Test timeout " + token)
        if fault == "redirect":
            return httpx.Response(307, headers={"location": "https://example.invalid"})
        if fault == "bad_offset":
            item["segments"][0]["text_offset"] -= 1
        if fault == "repeated":
            item["position"] = data["next_cursor"] = data["cursor"]
        if fault == "cut":
            item["complete"] = True
        return httpx.Response(200, json=data)

    with monkeypatch.context() as m:
        m.setattr(feed, "get", damaged)
        with pytest.raises(SyncError) as exc:
            poll.sync()
        assert token not in str(exc.value)
    restarted = reader(feed, token, tmp_path)
    assert len(restarted.sync().added) == 2
    assert not restarted.sync().added


@pytest.mark.parametrize("refill", [True, False])
def test_rollback_or_reused_sequence_reconciles_by_event_id(harness, feed, tmp_path, refill):
    token = _activate(harness)
    poll = reader(feed, token, tmp_path)
    _transcribe(harness, ["残る", "会話"], seed=6807)
    (kept,) = poll.sync().added
    backup = tmp_path / "snapshot.db"
    _copy_archive(harness.settings.db_path, backup)
    _transcribe(harness, ["失われた", "会話"], seed=6808)
    (lost,) = poll.sync().added
    _copy_archive(backup, harness.settings.db_path)
    if refill:
        rid = _transcribe(harness, ["復元の後", "別の録音"], seed=6809)
    result = reader(feed, token, tmp_path).sync()
    assert result.rewound and result.removed == (lost,)
    assert not result.updated
    assert poll.validate_and_read(kept)
    assert poll.validate_and_read(lost) is None
    if refill:
        (replacement,) = result.added
        assert replacement != lost and poll.validate_and_read(replacement)["recording_id"] == rid
    else:
        assert not result.added
    assert not poll.sync().added


@pytest.mark.parametrize("erase", [False, True])
def test_retired_version_cannot_reappear_after_older_server_restore(harness, feed, tmp_path, erase):
    token = _activate(harness)
    rid = _transcribe(harness, ["古い版", "会話"], seed=6810)
    poll = reader(feed, token, tmp_path)
    (source,) = poll.sync().added
    snapshot = tmp_path / "before.db"
    _copy_archive(harness.settings.db_path, snapshot)
    if erase:
        _erase_transcript(harness, rid)
    else:
        _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "現行版")
    poll.sync()
    _copy_archive(snapshot, harness.settings.db_path)
    assert poll.validate_and_read(source) is None
    result = poll.sync()
    assert not result.added and not result.updated
    assert poll.validate_and_read(source) is None


def test_rotation_keeps_scope_but_a_new_activation_needs_a_new_store(harness, feed, tmp_path):
    now = to_ms(harness.clock())
    with closing(connect(harness.settings.db_path)) as conn:
        key, token, _ = create_credential(conn, name="reader", now_ms=now)
        poll = reader(feed, token, tmp_path)
        _transcribe(harness, ["合成", "会話"], seed=6811)
        (source,) = poll.sync().added
        rotated, new_token, _ = rotate_credential(conn, key, now_ms=now)
        with pytest.raises(SyncError):
            poll.validate_and_read(source)
        assert not reader(feed, new_token, tmp_path).sync().added
        revoke_credential(conn, rotated, now_ms=now)
        _, other, _ = create_credential(conn, name="new", now_ms=now)
    with pytest.raises(SyncError, match="scope"):
        reader(feed, other, tmp_path).sync()
    assert reader(feed, other, tmp_path).validate_and_read(source) is None


def test_downstream_crash_and_late_acknowledgement_do_not_hide_a_replacement_or_a_removal(harness, feed, tmp_path):
    token = _activate(harness)
    rid = _transcribe(harness, ["一回目", "未処理"], seed=6812)
    first = reader(feed, token, tmp_path)
    (source,) = first.sync().added
    # The process dies after the local commit, before updating the external digest.
    next_reader = reader(feed, token, tmp_path)
    assert not next_reader.sync().added
    (old,) = next_reader.pending()
    assert old.source_id == source and old.version == next_reader.validate_and_read(source)["source_version"]
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "更新後")
    first.sync()
    assert not next_reader.acknowledge(old)
    (current,) = next_reader.pending()
    assert current.source_id == source and current.version != old.version
    assert next_reader.acknowledge(current)
    assert not first.pending()
    _erase_transcript(harness, rid)
    assert first.validate_and_read(source) is None
    # The observation alone triggers a purge, even without a later poll.
    (purge,) = first.pending()
    assert purge.source_id == source and purge.version is None
    assert not first.acknowledge(current)
    assert next_reader.acknowledge(purge)
    first.sync()
    assert not next_reader.pending()


def test_private_store_refuses_shared_directories_foreign_databases_and_symlinks(harness, feed, tmp_path):
    token = _activate(harness)
    directory = tmp_path / "private"
    directory.mkdir()
    directory.chmod(0o755)
    poll = reader(feed, token, tmp_path)
    with pytest.raises(SyncError):
        poll.sync()
    directory.chmod(0o700)
    path = directory / "transcripts.sqlite3"
    path.symlink_to(harness.settings.db_path)
    with pytest.raises(SyncError):
        poll.sync()
    path.unlink()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE foreign_db (id TEXT)")
        path.chmod(0o600)
        with pytest.raises(SyncError):
            poll.sync()
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == [("foreign_db",)]


def test_unexpected_fields_never_enter_reader_store(harness, feed, tmp_path, monkeypatch):
    token = _activate(harness)
    _transcribe(harness, ["合成データ", "試験中"], seed=6813)
    get = feed.get

    def extended(path, **kwargs):
        response = get(path, **kwargs)
        if not path.endswith("/transcripts"):
            return response
        body = response.json()
        item = body["items"][0]
        item["audio_url"] = "forbidden"
        item["recording"]["recording_time"]["note"] = "forbidden"
        item["segments"][0]["speaker"]["embedding"] = ["forbidden"]
        item["segments"][0]["transcript"]["reason"] = "forbidden"
        return httpx.Response(200, json=body)

    monkeypatch.setattr(feed, "get", extended)
    poll = reader(feed, token, tmp_path)
    (source,) = poll.sync().added
    assert "forbidden" not in json.dumps(poll.validate_and_read(source))
    assert all(b"forbidden" not in p.read_bytes() for p in (tmp_path / "private").iterdir())


def test_more_than_one_validity_batch_and_completion_arriving_during_poll(harness, feed, tmp_path, monkeypatch):
    token = _activate(harness)
    for seed in range(6900, 6951):
        rid = _transcribe(harness, ["合成の発言", "後半"], seed=seed)
    get = feed.get
    sizes = []
    later = None

    def complete_during_read(path, **kwargs):
        nonlocal later
        response = get(path, **kwargs)
        if path.endswith("/validity"):
            sizes.append(len(kwargs["params"]["source_ids"].split(",")))
        if path.endswith("/transcripts") and not later:
            later = _transcribe(harness, ["次の回で読む", "追加分"], seed=6951)
        return response

    monkeypatch.setattr(feed, "get", complete_during_read)
    poll = reader(feed, token, tmp_path)
    batch = poll.sync()
    assert sizes == [50, 1]
    assert len(set(batch.added)) == 51 and len(poll.pending()) == 50
    _erase_transcript(harness, rid)
    result = poll.sync()
    assert result.removed == (batch.added[-1],) and sizes == [50, 1, 50, 2]
    (source,) = result.added
    assert poll.validate_and_read(source)["recording_id"] == later
    assert not poll.sync().added


def test_unreachable_validity_does_not_fall_back_to_cached_text(harness, feed, tmp_path, monkeypatch):
    token = _activate(harness)
    _transcribe(harness, ["発言", "追加分"], seed=6952)
    poll = reader(feed, token, tmp_path)
    (source,) = poll.sync().added

    def offline(*args, **kwargs):
        raise httpx.ConnectError("unreachable")

    monkeypatch.setattr(feed, "get", offline)
    with pytest.raises(SyncError):
        poll.validate_and_read(source)
    with pytest.raises(SyncError):
        poll.sync()
