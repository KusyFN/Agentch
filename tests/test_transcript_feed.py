"""Opt-in incremental transcript feed (schema 20). Synthetic audio, text and archives only; no network."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from conftest import Harness, drop_schema_20_objects, standard_wav, texts_script
from fastapi.testclient import TestClient
from test_speakers_and_tasks import SequenceDiarizer

from agentch import transcript_feed
from agentch.api import create_app
from agentch.api import feed as feed_api
from agentch.api.feed import FEED_PATH, create_feed_app, require_loopback_host
from agentch.auth import SCOPES
from agentch.cli import main
from agentch.config import ConfigError
from agentch.db import SCHEMA_VERSION, connect, connect_readonly, init_db, transaction
from agentch.providers import (
    ChunkContext,
    FakeTranscriptionProvider,
    TranscriptionError,
    TranscriptionResult,
    TranscriptSegment,
)
from agentch.timeutil import iso_from_ms, to_ms
from agentch.transcript_feed import (
    FEED_TOKEN_PREFIX,
    FeedCredentialError,
    FeedError,
    create_credential,
    revoke_credential,
    rotate_credential,
)

_RECENT = "2026-11-30T10:00:00+09:00"
# Recorded a week before the fixture clock (2026-12-01) but completed after the recording above.
_EARLIER = "2026-11-24T09:00:00+09:00"
_CORRECTED_START = "2026-11-20T08:30:00+09:00"
# Synthetic private values that must never reach the feed.
_PRIVATE_FILENAME = "synthetic-private-filename-4900.wav"
_PRIVATE_NOTE = "合成の非公開メモ"
_PRIVATE_REASON = "合成テストの時刻訂正理由"
_ITEM_KEYS = {
    "event_seq", "source_id", "source_version", "replay_cursor", "recording_id", "completed_at", "continued",
    "recording", "state", "complete", "segments", "position",
}
_RECORDING_KEYS = {
    "source", "status", "received_at", "transcribed_at", "duration_ms", "speech_ms", "time_basis",
    "recording_time", "clock_revision", "diarization_status", "transcription", "segment_count",
    "transcript_erasure", "segments_erased_individually", "speakers",
}
_SEGMENT_KEYS = {
    "segment_id", "chunk_index", "start_ms", "end_ms", "speech_time", "speaker", "confirmed_person",
    "chunk_speaker", "transcript", "text", "text_bytes", "text_offset", "text_total_chars", "text_final",
    "text_restarted",
}


@pytest.fixture
def feed(harness: Harness) -> Iterator[TestClient]:
    app = create_feed_app(replace(harness.settings, transcript_feed_enabled=True))
    with TestClient(app) as client:
        yield client


def _transcribe(harness: Harness, texts_for: list[str], *, seed: int, recorded_at: str | None = _RECENT,
                provider: FakeTranscriptionProvider | None = None) -> str:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(provider or FakeTranscriptionProvider(script=texts_script(texts)))
    recording_id = harness.upload_ok(standard_wav(seed=seed), recorded_at=recorded_at)
    texts[recording_id] = texts_for
    harness.drain(worker)
    return recording_id


def _activate(harness: Harness) -> str:
    conn = connect(harness.settings.db_path)
    try:
        return create_credential(conn, name="synthetic-dot", now_ms=to_ms(harness.clock()))[1]
    finally:
        conn.close()


def _get(feed: TestClient, token: str | None, path: str = "", **params: Any) -> Any:
    headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
    return feed.get(FEED_PATH + path, headers=headers, params=params)


def _head(feed: TestClient, token: str) -> dict[str, Any]:
    response = _get(feed, token, "/head")
    assert response.status_code == 200, response.text
    return response.json()


def _page(feed: TestClient, token: str, cursor: str, **params: Any) -> dict[str, Any]:
    response = _get(feed, token, cursor=cursor, **params)
    assert response.status_code == 200, response.text
    return response.json()


def _read_all(feed: TestClient, token: str, cursor: str, **params: Any) -> tuple[list[dict[str, Any]], str]:
    items: list[dict[str, Any]] = []
    for _ in range(50):
        page = _page(feed, token, cursor, **params)
        items += page["items"]
        cursor = page["next_cursor"]
        if not page["has_more"]:
            return items, cursor
    raise AssertionError("the feed did not settle")


def _feed_prefix(cursor: str) -> str:
    """'tfc2_<feed hex>' of a cursor, for building forged cursors."""
    return "_".join(cursor.split("_")[:2])


def _validity_response(feed: TestClient, token: str, *source_ids: str) -> Any:
    response = _get(feed, token, "/validity", source_ids=",".join(source_ids))
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert set(body) == {"feed_id", "sources"}
    assert all(set(entry) == {"source_id", "state", "source_version"} for entry in body["sources"])
    assert [entry["source_id"] for entry in body["sources"]] == list(source_ids)
    return response


def _validity(feed: TestClient, token: str, *source_ids: str) -> list[tuple[str, str, str | None]]:
    sources = _validity_response(feed, token, *source_ids).json()["sources"]
    return [(entry["source_id"], entry["state"], entry["source_version"]) for entry in sources]


def _texts(item: dict[str, Any]) -> list[str]:
    return [segment["text"] for segment in item["segments"]]


def _rows(harness: Harness, sql: str, *params: object) -> list[tuple]:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _event_rows(harness: Harness) -> list[tuple]:
    return _rows(harness, "SELECT * FROM transcript_feed_events ORDER BY seq")


def _admin(harness: Harness, method: str, path: str, **kwargs: Any) -> Any:
    response = harness.client.request(method, path, headers=harness.auth("admin"), **kwargs)
    assert response.status_code in (200, 201), response.text
    return response.json()


def _erase_segment(harness: Harness, recording_id: str, segment_id: int) -> None:
    url = f"/v1/admin/recordings/{recording_id}/segments/{segment_id}/erasure"
    preview = _admin(harness, "POST", url + "/preview", json={"recording_id": recording_id, "segment_id": segment_id})
    _admin(harness, "POST", url, json={"recording_id": recording_id, "segment_id": segment_id,
                                       "preview_token": preview["preview_token"], "confirm": True})


def _correct_segment(harness: Harness, recording_id: str, segment_id: int, text: str) -> None:
    _admin(harness, "POST", f"/v1/admin/recordings/{recording_id}/segments/{segment_id}/corrections",
           json={"text": text})


def _erase_transcript(harness: Harness, recording_id: str) -> None:
    url = f"/v1/admin/recordings/{recording_id}/transcript-erasure"
    preview = _admin(harness, "POST", url + "/preview", json={"recording_id": recording_id})
    _admin(harness, "POST", url, json={"recording_id": recording_id, "preview_token": preview["preview_token"],
                                       "confirm": True})


def _segment_ids(harness: Harness, recording_id: str) -> list[int]:
    return [r[0] for r in _rows(harness, "SELECT id FROM segments WHERE recording_id = ? ORDER BY start_ms, id",
                                recording_id)]


def _copy_archive(source: Any, target: Any) -> None:
    """Online SQLite backup: snapshots the archive, or restores a snapshot over it (a restored backup)."""
    source_conn, target_conn = sqlite3.connect(source), sqlite3.connect(target)
    try:
        source_conn.backup(target_conn)
    finally:
        target_conn.close()
        source_conn.close()


def test_feed_is_off_by_default_and_never_mounted_in_the_main_api(harness: Harness) -> None:
    with pytest.raises(ConfigError, match="AGENTCH_TRANSCRIPT_FEED_ENABLED"):
        create_feed_app(harness.settings)
    for scope in SCOPES:
        assert harness.client.get(FEED_PATH + "/head", headers=harness.auth(scope)).status_code == 404
    # Even with the flag on, the main API (the Compose-published surface) has no feed route.
    with TestClient(create_app(replace(harness.settings, transcript_feed_enabled=True))) as main_api:
        assert main_api.get(FEED_PATH + "/head", headers=harness.auth("read")).status_code == 404
        assert main_api.get(FEED_PATH, headers=harness.auth("read"), params={"cursor": "x"}).status_code == 404


def test_feed_app_serves_only_its_pinned_routes_with_no_docs_and_no_store(harness: Harness, feed: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json", "/v1/search", FEED_PATH + "/anything"):
        response = feed.get(path)
        assert response.status_code == 404, path
        assert response.headers["cache-control"] == "no-store", path
    token = _activate(harness)
    head = _head(feed, token)
    assert _page(feed, token, head["activation_cursor"])["items"] == []
    invalid = _get(feed, token, cursor="x" * (transcript_feed.MAX_CURSOR_LENGTH + 1))  # framework validation error
    assert invalid.status_code == 422 and invalid.headers["cache-control"] == "no-store"
    assert feed.get("/healthz").headers["cache-control"] == "no-store"
    assert feed.post(FEED_PATH + "/head", headers={"Authorization": f"Bearer {token}"}).status_code == 405


def test_feed_app_refuses_a_missing_or_outdated_archive_and_never_migrates(harness: Harness, tmp_path: Any) -> None:
    missing = replace(harness.settings, data_dir=tmp_path / "absent", transcript_feed_enabled=True)
    with pytest.raises(ConfigError, match="does not exist"):
        create_feed_app(missing)
    assert not (tmp_path / "absent").exists()
    raw = sqlite3.connect(harness.settings.db_path)
    try:
        drop_schema_20_objects(raw)
        raw.execute("UPDATE schema_meta SET version = 19")
        raw.commit()
    finally:
        raw.close()
    enabled = replace(harness.settings, transcript_feed_enabled=True)
    with pytest.raises(ConfigError, match="schema version 19"):
        create_feed_app(enabled)
    conn = connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == 19  # left untouched
    finally:
        conn.close()
    init_db(harness.settings.db_path)
    create_feed_app(enabled)


def test_feed_service_reads_through_strict_read_only_connections(
    harness: Harness, feed: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    opened: list[sqlite3.Connection] = []

    def recording_connect(path: Any) -> sqlite3.Connection:
        conn = connect_readonly(path)
        opened.append(conn)
        return conn

    monkeypatch.setattr(feed_api, "connect_readonly", recording_connect)
    token = _activate(harness)
    recording_id = _transcribe(harness, ["読み取り専用の確認", "二つ目"], seed=4051)
    start = _head(feed, token)["activation_cursor"]

    writer = connect(harness.settings.db_path)
    try:
        writer.execute("BEGIN IMMEDIATE")  # an active writer (worker or admin) does not block the WAL reader
        (item,) = _page(feed, token, start)["items"]
        writer.execute("ROLLBACK")
    finally:
        writer.close()
    assert item["recording_id"] == recording_id and _texts(item) == ["読み取り専用の確認", "二つ目"]
    assert opened
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError):  # every request connection was closed again
            conn.execute("SELECT 1")

    readonly = connect_readonly(harness.settings.db_path)
    try:
        assert readonly.execute("PRAGMA journal_mode").fetchone()[0] == "wal"  # read, not changed
        assert readonly.execute("PRAGMA foreign_keys").fetchone()[0] == 0  # no writer pragma was set
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            readonly.execute("CREATE TABLE feed_write_probe (x)")
    finally:
        readonly.close()
    with pytest.raises(sqlite3.OperationalError):
        connect_readonly(tmp_path / "absent.db")
    assert not (tmp_path / "absent.db").exists()


def test_feed_credentials_and_api_tokens_are_disjoint(harness: Harness, feed: TestClient) -> None:
    token = _activate(harness)
    assert token.startswith(FEED_TOKEN_PREFIX)
    assert _get(feed, None, "/head").json()["detail"]["code"] == "missing_token"
    for scope in SCOPES:
        response = _get(feed, harness.tokens[scope], "/head")
        assert response.status_code == 401 and response.json()["detail"]["code"] == "invalid_token"
    feed_auth = {"Authorization": f"Bearer {token}"}
    assert harness.client.get("/v1/search", headers=feed_auth, params={"q": "x"}).status_code == 401
    assert harness.client.get("/v1/admin/jobs", headers=feed_auth).status_code == 401
    assert _get(feed, token, "/head").headers["cache-control"] == "no-store"

    conn = connect(harness.settings.db_path)
    try:
        with pytest.raises(FeedCredentialError, match="still active"):
            create_credential(conn, name="second-dot", now_ms=to_ms(harness.clock()))
        (credential_id,) = conn.execute("SELECT credential_id FROM transcript_feed_credentials").fetchone()
        assert revoke_credential(conn, credential_id, to_ms(harness.clock())) is True
        assert revoke_credential(conn, credential_id, to_ms(harness.clock())) is False
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM transcript_feed_credentials")
    finally:
        conn.close()
    assert _get(feed, token, "/head").status_code == 401
    assert _get(feed, _activate(harness), "/head").status_code == 200


def test_rotation_keeps_the_activation_and_the_saved_cursor_without_skipping_pending_events(
    harness: Harness, feed: TestClient
) -> None:
    old_token = _activate(harness)
    activation = _head(feed, old_token)["activation_cursor"]
    read_before = _transcribe(harness, ["回転前に読んだ録音", "二つ目"], seed=4061)
    (item,), checkpoint = _read_all(feed, old_token, activation)
    assert item["recording_id"] == read_before
    pending = _transcribe(harness, ["回転前に完了し未読の録音", "二つ目"], seed=4062)

    conn = connect(harness.settings.db_path)
    try:
        (old_id,) = conn.execute("SELECT credential_id FROM transcript_feed_credentials").fetchone()
        new_id, new_token, baseline = rotate_credential(conn, old_id, now_ms=to_ms(harness.clock()))
        with pytest.raises(FeedCredentialError, match="not active"):
            rotate_credential(conn, old_id, now_ms=to_ms(harness.clock()))
    finally:
        conn.close()
    assert _get(feed, old_token, "/head").status_code == 401
    head = _head(feed, new_token)
    assert head["activation_cursor"] == activation and baseline == 0
    # Authentication refresh: the reader keeps its checkpoint and still gets what completed before the rotation.
    items, _ = _read_all(feed, new_token, checkpoint)
    assert [i["recording_id"] for i in items] == [pending]

    conn = connect(harness.settings.db_path)
    try:
        rows = conn.execute(
            "SELECT credential_id, baseline_seq, revoked_at_ms, rotated_from_credential_id "
            "FROM transcript_feed_credentials ORDER BY id"
        ).fetchall()
        assert [tuple(r) for r in rows] == [
            (old_id, 0, to_ms(harness.clock()), None), (new_id, 0, None, old_id),
        ]
        insert = """INSERT INTO transcript_feed_credentials (credential_id, name, token_sha256, baseline_seq,
                        created_at_ms, rotated_from_credential_id) VALUES (?, 'x', ?, 0, ?, ?)"""
        conn.execute("UPDATE transcript_feed_credentials SET revoked_at_ms = ? WHERE credential_id = ?",
                     (to_ms(harness.clock()) + 5, new_id))
        with pytest.raises(sqlite3.IntegrityError):  # the predecessor was not revoked by this rotation
            conn.execute(insert, ("tfk_" + "1" * 32, "1" * 64, to_ms(harness.clock()) + 9, new_id))
        with pytest.raises(sqlite3.IntegrityError):  # a credential is rotated at most once
            conn.execute(insert, ("tfk_" + "2" * 32, "2" * 64, to_ms(harness.clock()), old_id))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE transcript_feed_credentials SET rotated_from_credential_id = NULL")
    finally:
        conn.close()


def test_activation_never_backfills_and_late_completions_arrive_in_completion_order(
    harness: Harness, feed: TestClient
) -> None:
    before = _transcribe(harness, ["有効化より前の会話", "前の二つ目"], seed=4101)
    token = _activate(harness)
    head_response = _get(feed, token, "/head")
    head = head_response.json()
    assert set(head) == {"feed_id", "activation_cursor", "head_cursor", "events_since_activation"}
    assert head["activation_cursor"] == head["head_cursor"] and head["events_since_activation"] == 0
    assert before not in head_response.text and "会話" not in head_response.text
    empty = _page(feed, token, head["activation_cursor"])
    assert (empty["items"], empty["has_more"], empty["next_cursor"]) == ([], False, head["activation_cursor"])
    stale = _get(feed, token, cursor=_feed_prefix(head["activation_cursor"]) + "_0_0")
    assert stale.status_code == 410 and stale.json()["detail"]["code"] == "cursor_before_activation"
    # A partial checkpoint on the activation event is outside this credential's allowed history.
    within_activation = _get(feed, token, cursor=head["activation_cursor"] + "_0_1")
    assert within_activation.status_code == 410
    assert within_activation.json()["detail"]["code"] == "cursor_before_activation"

    recent = _transcribe(harness, ["最近の録音です", "最近の二つ目"], seed=4102, recorded_at=_RECENT)
    earlier = _transcribe(harness, ["一週間前の録音が遅れて完了", "遅れた二つ目"], seed=4103, recorded_at=_EARLIER)
    unknown = _transcribe(harness, ["録音時刻が不明", "不明の二つ目"], seed=4104, recorded_at=None)

    items, checkpoint = _read_all(feed, token, head["activation_cursor"])
    assert [item["recording_id"] for item in items] == [recent, earlier, unknown]
    assert [item["event_seq"] for item in items] == sorted(item["event_seq"] for item in items)
    assert _texts(items[1]) == ["一週間前の録音が遅れて完了", "遅れた二つ目"]
    # iso_from_ms always writes milliseconds, so the canonical form ends in ".000Z".
    assert items[1]["recording"]["recording_time"]["source_start"] == "2026-11-24T00:00:00.000Z"
    assert items[1]["recording"]["time_basis"] == "device_recorded_at"
    assert items[2]["recording"]["recording_time"]["source_start"] is None
    assert items[2]["recording"]["time_basis"] == "unknown"
    for item in items:
        assert set(item) == _ITEM_KEYS and set(item["recording"]) == _RECORDING_KEYS
        assert (item["state"], item["complete"], item["continued"]) == ("available", True, False)
        assert all(set(segment) == _SEGMENT_KEYS for segment in item["segments"])
        assert all(s["text_final"] and s["text_offset"] == 0 for s in item["segments"])
    assert _head(feed, token)["head_cursor"] == checkpoint
    again = _page(feed, token, checkpoint)
    assert (again["items"], again["has_more"]) == ([], False)


def test_items_carry_curated_stored_metadata_with_known_unknown_and_corrected_time(
    harness: Harness, feed: TestClient
) -> None:
    token = _activate(harness)
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(
        FakeTranscriptionProvider(script=texts_script(texts)), diarizer=SequenceDiarizer(["c1", "c2"])
    )
    known = harness.upload_ok(standard_wav(seed=4901), recorded_at=_RECENT, filename=_PRIVATE_FILENAME)
    unknown = harness.upload_ok(standard_wav(seed=4902), filename=_PRIVATE_FILENAME)
    corrected = harness.upload_ok(standard_wav(seed=4903), filename=_PRIVATE_FILENAME)
    texts[known] = ["話者甲の合成発言", "確認済み人物の合成発言"]
    texts[unknown] = ["時刻不明の合成発言", "時刻不明の二つ目"]
    texts[corrected] = ["時刻を訂正した合成発言", "訂正の二つ目"]
    harness.drain(worker)

    _admin(harness, "PUT", f"/v1/admin/recordings/{known}/speakers/A", json={"display_name": "合成の話者甲"})
    _admin(harness, "PUT", f"/v1/admin/recordings/{known}/self-speaker", json={"label": "A"})
    person = _admin(harness, "POST", "/v1/admin/people",
                    json={"display_name": "合成人物乙", "attributes": {"note": _PRIVATE_NOTE}})
    (speaker_b,) = _rows(harness, "SELECT speaker_id FROM recording_speakers WHERE recording_id = ? AND label = 'B'",
                         known)[0]
    _admin(harness, "PUT", f"/v1/admin/recordings/{known}/speakers/B/person",
           json={"person_id": person["person_id"], "speaker_id": speaker_b, "expected_person_id": None})
    _admin(harness, "POST", f"/v1/admin/recordings/{corrected}/clock-corrections",
           json={"start": _CORRECTED_START, "expected_revision": 0, "reason": _PRIVATE_REASON})
    first_segment = _rows(harness, "SELECT id FROM segments WHERE recording_id = ? ORDER BY start_ms, id", known)[0][0]
    _correct_segment(harness, known, first_segment, "話者甲の訂正後の合成発言")

    response = _get(feed, token, cursor=_head(feed, token)["activation_cursor"])
    assert response.status_code == 200
    body = response.json()
    assert body["content_notice"] and body["has_more"] is False
    by_id = {item["recording_id"]: item for item in body["items"]}
    assert set(by_id) == {known, unknown, corrected}

    stored = {
        row[0]: row[1:] for row in _rows(
            harness, "SELECT id, source, received_at_ms, transcribed_at_ms, duration_ms, speech_ms, content_sha256 "
            "FROM recordings")
    }
    for recording_id, item in by_id.items():
        source, received_ms, transcribed_ms, duration_ms, speech_ms, _ = stored[recording_id]
        rec = item["recording"]
        assert (rec["source"], rec["status"], rec["duration_ms"], rec["speech_ms"]) == (
            source, "transcribed", duration_ms, speech_ms)
        # Receipt and transcription are distinct stored server times; neither is the recording time.
        assert rec["received_at"] == iso_from_ms(received_ms) and rec["transcribed_at"] == iso_from_ms(transcribed_ms)
        assert rec["received_at"] is not None and rec["transcribed_at"] is not None
        assert rec["segment_count"] == 2 and rec["segments_erased_individually"] == 0
        assert rec["transcript_erasure"] == {"erased": False, "erased_at": None}
        assert rec["diarization_status"] == "completed"
        assert [s["chunk_index"] for s in item["segments"]] == [0, 1]
        assert all(s["chunk_speaker"] is None for s in item["segments"])  # no chunk-local provider speakers stored

    rec = by_id[known]["recording"]
    assert rec["time_basis"] == "device_recorded_at" and rec["clock_revision"] == 0
    assert rec["recording_time"]["source_start"] == "2026-11-30T01:00:00.000Z"
    assert (rec["recording_time"]["trust"], rec["recording_time"]["source_utc_offset"]) == ("trusted", "+09:00")
    assert rec["speakers"] == [
        {"label": "A", "display_name": "合成の話者甲", "status": "labeled", "speaker_id": rec["speakers"][0]["speaker_id"],
         "relation_to_owner": "self", "confirmed_person": None},
        {"label": "B", "display_name": None, "status": "labeled", "speaker_id": speaker_b,
         "relation_to_owner": "other",
         "confirmed_person": {"kind": "confirmed_person", "person_id": person["person_id"],
                              "display_name": "合成人物乙"}},
    ]
    seg_a, seg_b = by_id[known]["segments"]
    assert (seg_a["speaker"]["label"], seg_a["speaker"]["display_name"], seg_a["confirmed_person"]) == (
        "A", "合成の話者甲", None)
    assert seg_b["confirmed_person"]["display_name"] == "合成人物乙" and seg_b["speaker"]["display_name"] is None
    assert seg_a["text"] == "話者甲の訂正後の合成発言"
    assert (seg_a["transcript"]["kind"], seg_a["transcript"]["history_version"]) == ("human_correction", 1)
    assert (seg_b["transcript"]["kind"], seg_b["transcript"]["history_version"]) == ("machine_transcript", None)
    assert seg_a["speech_time"]["time_precision"] == "chunk" and seg_a["speech_time"]["spoken_at"] is not None
    assert seg_a["speech_time"]["time_basis"] == "device_recorded_at"

    rec = by_id[unknown]["recording"]
    assert rec["time_basis"] == "unknown"
    assert (rec["recording_time"]["source_start"], rec["recording_time"]["source_end"]) == (None, None)
    assert rec["recording_time"]["trust"] == "unknown"
    for segment in by_id[unknown]["segments"]:
        assert segment["speech_time"]["spoken_at"] is None
        assert segment["speech_time"]["spoken_within"] == {"start": None, "end": None}

    rec = by_id[corrected]["recording"]
    assert (rec["time_basis"], rec["clock_revision"]) == ("admin_clock_correction", 1)
    assert rec["recording_time"]["source_start"] == "2026-11-19T23:30:00.000Z"
    assert rec["recording_time"]["trust"] == "admin_corrected"
    assert by_id[corrected]["segments"][0]["speech_time"]["time_basis"] == "admin_clock_correction"

    # Leak prevention: none of the stored private or internal values appears anywhere in the response.
    forbidden = [_PRIVATE_FILENAME, "synthetic-private-filename", _PRIVATE_NOTE, _PRIVATE_REASON, "attributes",
                 "話者甲の合成発言", token, *harness.tokens.values(), ".wav", "chunks/", "file://"]
    forbidden += [values[-1] for values in stored.values()]  # content hashes
    forbidden += [row[0] for row in _rows(harness, "SELECT relative_path FROM audio_files")]
    for value in forbidden:
        assert value not in response.text, value


def test_a_recording_that_does_not_fit_is_split_deterministically_and_never_truncated(
    harness: Harness, feed: TestClient
) -> None:
    token = _activate(harness)
    first, second = "あ" * 1500, "い" * 1500  # 4,500 UTF-8 bytes each
    recording_id = _transcribe(harness, [first, second], seed=4201)
    start = _head(feed, token)["activation_cursor"]

    page_one = _page(feed, token, start, max_text_bytes=8192)
    assert page_one["has_more"] is True and page_one["page"]["text_bytes"] == 4500
    (part_one,) = page_one["items"]
    assert (part_one["recording_id"], part_one["complete"], part_one["continued"]) == (recording_id, False, False)
    assert _texts(part_one) == [first] and part_one["position"] == page_one["next_cursor"]
    assert _page(feed, token, start, max_text_bytes=8192) == page_one  # replay is stable

    page_two = _page(feed, token, page_one["next_cursor"], max_text_bytes=8192)
    (part_two,) = page_two["items"]
    assert (part_two["complete"], part_two["continued"], page_two["has_more"]) == (True, True, False)
    assert _texts(part_two) == [second]

    whole = _page(feed, token, start, max_text_bytes=16384)
    assert _texts(whole["items"][0]) == [first, second] and whole["has_more"] is False


def test_a_segment_larger_than_the_page_is_paginated_between_code_points_without_loss(
    harness: Harness, feed: TestClient
) -> None:
    token = _activate(harness)
    # 1-, 4- and 2-byte code points (plus a combining mark), so a byte cut would land inside a code point.
    big = "a😀é́" * 1100  # 1100 * 9 = 9,900 UTF-8 bytes
    recording_id = _transcribe(harness, [big, "短い発言"], seed=4301)
    ((stored_text,),) = _rows(harness, "SELECT text FROM segments WHERE recording_id = ? AND text != '短い発言'",
                              recording_id)
    assert stored_text == big  # the fixture text reached the archive unchanged
    start = _head(feed, token)["activation_cursor"]

    parts: list[dict[str, Any]] = []
    cursor = start
    for _ in range(10):
        page = _page(feed, token, cursor, max_text_bytes=4096)
        assert page["page"]["text_bytes"] <= 4096
        (item,) = page["items"]
        assert item["recording_id"] == recording_id and item["position"] == page["next_cursor"]
        parts += [s for s in item["segments"] if s["text_total_chars"] == len(big)]
        if not page["has_more"]:
            assert item["complete"] is True and item["segments"][-1]["text"] == "短い発言"
            break
        assert page["next_cursor"] != cursor  # every page advances
        assert _page(feed, token, cursor, max_text_bytes=4096) == page  # replay is stable
        cursor = page["next_cursor"]
    else:
        raise AssertionError("the segment did not finish")
    assert len(parts) == 3
    assert "".join(p["text"] for p in parts) == big  # lossless: concatenation is the exact text
    offsets = [0]
    for part in parts[:-1]:
        offsets.append(offsets[-1] + len(part["text"]))
    assert [p["text_offset"] for p in parts] == offsets
    assert [p["text_final"] for p in parts] == [False, False, True]
    assert all(p["text_bytes"] == len(p["text"].encode("utf-8")) <= 4096 for p in parts)
    assert all(not p["text_restarted"] for p in parts)


def test_a_text_continuation_restarts_after_a_correction_and_skips_an_erased_segment(
    harness: Harness, feed: TestClient
) -> None:
    token = _activate(harness)
    big = "長" * 2000  # 6,000 bytes: two parts at 4,096
    corrected_rid = _transcribe(harness, [big, "後続の発言"], seed=4351)
    erased_rid = _transcribe(harness, ["消" * 2000, "残る後続"], seed=4352)
    start = _head(feed, token)["activation_cursor"]

    first = _page(feed, token, start, max_text_bytes=4096)
    (part,) = first["items"][0]["segments"]
    assert (part["text"], part["text_final"]) == ("長" * 1365, False)
    _correct_segment(harness, corrected_rid, part["segment_id"], "訂正済みの短い文")
    resumed = _page(feed, token, first["next_cursor"], max_text_bytes=4096)
    restarted, following = resumed["items"][0]["segments"]
    assert (restarted["text"], restarted["text_offset"], restarted["text_restarted"], restarted["text_final"]) == (
        "訂正済みの短い文", 0, True, True)
    assert restarted["transcript"]["history_version"] == 1 and following["text"] == "後続の発言"

    cursor = resumed["next_cursor"]
    page = _page(feed, token, cursor, max_text_bytes=4096)
    (erased_part,) = page["items"][0]["segments"]
    assert page["items"][0]["recording_id"] == erased_rid and erased_part["text_final"] is False
    _erase_segment(harness, erased_rid, erased_part["segment_id"])
    response = _get(feed, token, cursor=page["next_cursor"], max_text_bytes=4096)
    (item,) = response.json()["items"]
    assert _texts(item) == ["残る後続"] and item["complete"] is True
    assert item["recording"]["segments_erased_individually"] == 1
    assert "消" not in response.text

    # Forged continuations fail closed instead of skipping text.
    head, *_ = page["next_cursor"].rsplit("_", 2)
    revision = page["next_cursor"].rsplit("_", 1)[1]
    assert _get(feed, token, cursor=f"{head}_0_{revision}").json()["detail"]["code"] == "invalid_cursor"


def test_a_forged_text_offset_beyond_the_text_fails_closed(harness: Harness, feed: TestClient) -> None:
    token = _activate(harness)
    _transcribe(harness, ["続" * 2000, "二つ目"], seed=4361)
    page = _page(feed, token, _head(feed, token)["activation_cursor"], max_text_bytes=4096)
    head, _, revision = page["next_cursor"].rsplit("_", 2)
    response = _get(feed, token, cursor=f"{head}_999999_{revision}", max_text_bytes=4096)
    assert response.status_code == 409 and response.json()["detail"]["code"] == "cursor_unknown_position"


def test_pages_hold_at_most_limit_recordings(harness: Harness, feed: TestClient) -> None:
    token = _activate(harness)
    ids = [_transcribe(harness, [f"会話{n}", f"続き{n}"], seed=4400 + n) for n in range(3)]
    start = _head(feed, token)["activation_cursor"]
    page_one = _page(feed, token, start, limit=2)
    assert [i["recording_id"] for i in page_one["items"]] == ids[:2] and page_one["has_more"] is True
    page_two = _page(feed, token, page_one["next_cursor"], limit=2)
    assert [i["recording_id"] for i in page_two["items"]] == ids[2:] and page_two["has_more"] is False


def test_text_is_hydrated_at_read_time_and_erased_text_never_comes_back(harness: Harness, feed: TestClient) -> None:
    token = _activate(harness)
    erased_rid = _transcribe(harness, ["元の発言です", "消える二つ目"], seed=4501)
    kept_rid = _transcribe(harness, ["残る発言", "部分的に消す発言"], seed=4502)
    start = _head(feed, token)["activation_cursor"]
    admin = harness.auth("admin")

    items, _ = _read_all(feed, token, start)
    target = items[0]["segments"][0]["segment_id"]
    _correct_segment(harness, erased_rid, target, "訂正後の発言")
    response = _get(feed, token, cursor=start)
    items = response.json()["items"]
    assert items[0]["segments"][0]["text"] == "訂正後の発言"
    assert items[0]["segments"][0]["transcript"]["history_version"] == 1
    assert "元の発言です" not in response.text  # the superseded machine text is not the current text

    _erase_segment(harness, kept_rid, items[1]["segments"][1]["segment_id"])
    wide = f"/v1/admin/recordings/{erased_rid}/transcript-erasure"
    preview = harness.client.post(wide + "/preview", headers=admin, json={"recording_id": erased_rid}).json()
    assert harness.client.post(wide, headers=admin, json={
        "recording_id": erased_rid, "preview_token": preview["preview_token"], "confirm": True}).status_code == 200

    response = _get(feed, token, cursor=start)
    erased, kept = response.json()["items"]
    assert (erased["state"], erased["segments"], erased["complete"]) == ("erased", [], True)
    assert erased["recording"]["transcript_erasure"]["erased"] is True
    assert erased["recording"]["transcript_erasure"]["erased_at"] is not None
    assert erased["recording"]["speakers"] == []
    assert (kept["state"], _texts(kept), kept["recording"]["segments_erased_individually"]) == (
        "available", ["残る発言"], 1)
    for gone in ("元の発言です", "訂正後の発言", "消える二つ目", "部分的に消す発言"):
        assert gone not in response.text
    # The feed tables never held text: ids, completion times and random values only.
    columns = [r[1] for r in _rows(harness, "PRAGMA table_info(transcript_feed_events)")]
    assert columns == ["seq", "recording_id", "completed_at_ms", "event_id"]
    columns = [r[1] for r in _rows(harness, "PRAGMA table_info(transcript_feed_source_versions)")]
    assert columns == ["recording_id", "version_id"]


def test_source_versions_change_with_every_delivered_fact_and_only_for_that_recording(
    harness: Harness, feed: TestClient
) -> None:
    token = _activate(harness)
    lines = {name: [f"{name}の合成発言一", f"{name}の合成発言二"] for name in ("訂正", "時刻", "話者", "消去")}
    ids = {name: _transcribe(harness, texts, seed=5100 + n) for n, (name, texts) in enumerate(lines.items())}
    items, _ = _read_all(feed, token, _head(feed, token)["activation_cursor"])
    by_rid = {item["recording_id"]: item for item in items}
    source = {name: by_rid[rid]["source_id"] for name, rid in ids.items()}
    current = {name: by_rid[rid]["source_version"] for name, rid in ids.items()}
    assert all(s.startswith("tfe_") and len(s) == 36 for s in source.values())
    assert all(v.startswith("tfv_") and len(v) == 36 for v in current.values())
    assert len(set(current.values())) == 4  # random per recording, not derived from anything shared
    responses: list[str] = []

    def check(changed: set[str], erased: frozenset[str] = frozenset()) -> None:
        response = _validity_response(feed, token, *source.values())
        responses.append(response.text)
        for name, entry in zip(source, response.json()["sources"], strict=True):
            if name in erased:
                assert (entry["state"], entry["source_version"]) == ("erased", None), name
                continue
            assert entry["state"] == "available", name
            assert (entry["source_version"] != current[name]) == (name in changed), name
            current[name] = entry["source_version"]

    check(set())  # nothing changed: the same versions as delivered with the text
    check(set())  # and stable on a repeated check
    _transcribe(harness, ["範囲外の新しい録音", "二つ目"], seed=5199)
    check(set())  # another recording completing changes no other source

    corrected_segment = _segment_ids(harness, ids["訂正"])[0]
    _correct_segment(harness, ids["訂正"], corrected_segment, "訂正後の合成発言")
    check({"訂正"})
    clear = f"/v1/admin/recordings/{ids['訂正']}/segments/{corrected_segment}/correction"
    _admin(harness, "DELETE", clear)
    check({"訂正"})  # clearing a correction changes the effective text back
    _admin(harness, "DELETE", clear)
    check(set())  # nothing was in force: no event, no change

    _admin(harness, "POST", f"/v1/admin/recordings/{ids['時刻']}/clock-corrections",
           json={"start": _CORRECTED_START, "expected_revision": 0, "reason": _PRIVATE_REASON})
    check({"時刻"})

    speaker_rid = ids["話者"]
    _admin(harness, "PUT", f"/v1/admin/recordings/{speaker_rid}/segments/{_segment_ids(harness, speaker_rid)[0]}"
           "/speaker", json={"label": "A"})
    check({"話者"})
    _admin(harness, "PUT", f"/v1/admin/recordings/{speaker_rid}/speakers/A", json={"display_name": "合成の話者甲"})
    check({"話者"})
    _admin(harness, "PUT", f"/v1/admin/recordings/{speaker_rid}/self-speaker", json={"label": "A"})
    check({"話者"})
    person = _admin(harness, "POST", "/v1/admin/people",
                    json={"display_name": "合成人物丙", "attributes": {"note": _PRIVATE_NOTE}})
    check(set())  # a person nobody is linked to changes no source
    ((speaker_id,),) = _rows(harness, "SELECT speaker_id FROM recording_speakers WHERE recording_id = ?", speaker_rid)
    _admin(harness, "PUT", f"/v1/admin/recordings/{speaker_rid}/speakers/A/person",
           json={"person_id": person["person_id"], "speaker_id": speaker_id, "expected_person_id": None})
    check({"話者"})
    _admin(harness, "PATCH", f"/v1/admin/people/{person['person_id']}",
           json={"display_name": "合成人物丁", "expected_revision": person["revision"]})
    check({"話者"})  # the linked person's delivered name changed

    erased_segment = _segment_ids(harness, ids["消去"])[1]
    _erase_segment(harness, ids["消去"], erased_segment)
    check({"消去"})  # still available, but what was delivered is gone

    _erase_transcript(harness, ids["訂正"])
    check(set(), erased=frozenset({"訂正"}))

    # The page and the validity check agree on the current version; the erased item has none.
    response = _get(feed, token, cursor=_head(feed, token)["activation_cursor"])
    page_items = {item["recording_id"]: item for item in response.json()["items"]}
    for name in ("時刻", "話者", "消去"):
        assert page_items[ids[name]]["source_version"] == current[name]
    assert (page_items[ids["訂正"]]["state"], page_items[ids["訂正"]]["source_version"]) == ("erased", None)
    assert _texts(page_items[ids["消去"]]) == ["消去の合成発言一"]

    # The validity path never carried text, names, recording ids, hashes or private values.
    stored_hashes = [r[0] for r in _rows(harness, "SELECT content_sha256 FROM recordings")]
    all_texts = [t for texts in lines.values() for t in texts] + ["訂正後の合成発言"]
    forbidden = [*all_texts, *ids.values(), *stored_hashes, "合成の話者甲", "合成人物丙", "合成人物丁", _PRIVATE_NOTE,
                 _PRIVATE_REASON, "text", "recording_id"]
    forbidden += [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in all_texts]
    for text in responses:
        for value in forbidden:
            assert value not in text, value


def test_validity_needs_the_feed_credential_and_reports_only_sources_after_activation(
    harness: Harness, feed: TestClient
) -> None:
    before = _transcribe(harness, ["有効化より前の検証対象", "二つ目"], seed=5201)
    ((before_source,),) = _rows(harness, "SELECT event_id FROM transcript_feed_events WHERE recording_id = ?", before)
    token = _activate(harness)
    _transcribe(harness, ["有効化の後の検証対象", "二つ目"], seed=5202)
    (item,), _ = _read_all(feed, token, _head(feed, token)["activation_cursor"])
    after_source, version = item["source_id"], item["source_version"]
    never_issued = "tfe_" + "0" * 32
    assert _validity(feed, token, before_source, after_source, never_issued, after_source) == [
        (before_source, "unknown", None),  # completed before activation: indistinguishable from never issued
        (after_source, "available", version),
        (never_issued, "unknown", None),
        (after_source, "available", version),
    ]

    params = {"source_ids": after_source}
    assert _get(feed, None, "/validity", **params).json()["detail"]["code"] == "missing_token"
    for scope in SCOPES:
        response = _get(feed, harness.tokens[scope], "/validity", **params)
        assert response.status_code == 401 and response.json()["detail"]["code"] == "invalid_token"
        main_api = harness.client.get(FEED_PATH + "/validity", headers=harness.auth(scope), params=params)
        assert main_api.status_code == 404  # never mounted in the main API
    for bad in ("tfe_xyz", after_source + ",", after_source.upper(), item["position"], before):
        response = _get(feed, token, "/validity", source_ids=bad)
        assert (response.status_code, response.json()["detail"]["code"]) == (422, "invalid_source_id"), bad
        assert response.headers["cache-control"] == "no-store"
    assert _get(feed, token, "/validity").status_code == 422
    too_many = _get(feed, token, "/validity", source_ids=",".join([after_source] * 51))
    assert too_many.status_code == 422 and too_many.headers["cache-control"] == "no-store"

    conn = connect(harness.settings.db_path)
    try:
        principal = transcript_feed.authenticate(conn, token)
        assert principal is not None
        for count in (0, transcript_feed.MAX_VALIDITY_SOURCES + 1):
            with pytest.raises(FeedError) as refused:
                transcript_feed.read_validity(conn, principal, [after_source] * count)
            assert refused.value.code == "invalid_source_count"
        (credential_id,) = conn.execute(
            "SELECT credential_id FROM transcript_feed_credentials WHERE revoked_at_ms IS NULL").fetchone()
        _, rotated, _ = rotate_credential(conn, credential_id, now_ms=to_ms(harness.clock()))
    finally:
        conn.close()
    assert _validity(feed, rotated, after_source) == [(after_source, "available", version)]  # rotation keeps scope
    assert _get(feed, token, "/validity", **params).status_code == 401

    conn = connect(harness.settings.db_path)
    try:
        (credential_id,) = conn.execute(
            "SELECT credential_id FROM transcript_feed_credentials WHERE revoked_at_ms IS NULL").fetchone()
        assert revoke_credential(conn, credential_id, to_ms(harness.clock()))
    finally:
        conn.close()
    fresh = _activate(harness)  # a new activation starts at today's head: older sources are out of its scope
    assert _validity(feed, fresh, after_source) == [(after_source, "unknown", None)]


def test_a_restored_snapshot_that_refills_a_seq_with_another_event_fails_the_stale_cursor_closed(
    harness: Harness, feed: TestClient, tmp_path: Any
) -> None:
    token = _activate(harness)
    start = _head(feed, token)["activation_cursor"]
    kept = _transcribe(harness, ["復元前に読んだ録音", "二つ目"], seed=5301)
    (kept_item,), checkpoint = _read_all(feed, token, start)
    snapshot = tmp_path / "snapshot.db"
    _copy_archive(harness.settings.db_path, snapshot)

    # 6,000 + 3,000 bytes at 4,096 per page: a text continuation, then a segment boundary, then the end.
    lost = _transcribe(harness, ["長" * 2000, "い" * 1000], seed=5302)
    within_page = _page(feed, token, checkpoint, max_text_bytes=4096)
    (lost_item,) = within_page["items"]
    assert lost_item["recording_id"] == lost and lost_item["segments"][-1]["text_final"] is False
    after_segment_page = _page(feed, token, within_page["next_cursor"], max_text_bytes=4096)
    assert after_segment_page["has_more"] is True
    done_page = _page(feed, token, after_segment_page["next_cursor"], max_text_bytes=4096)
    assert done_page["has_more"] is False and done_page["items"][0]["complete"] is True
    stale_cursors = [within_page["next_cursor"], after_segment_page["next_cursor"], done_page["next_cursor"]]
    assert {cursor.split("_")[2] for cursor in stale_cursors} == {"2"}

    # Restore the older backup; a different recording completes and receives the same seq 2.
    _copy_archive(snapshot, harness.settings.db_path)
    refill = _transcribe(harness, ["復元後に同じ番号を得た別の録音", "二つ目"], seed=5303)
    assert _rows(harness, "SELECT seq, recording_id FROM transcript_feed_events ORDER BY seq") == [
        (1, kept), (2, refill)]

    for stale in stale_cursors:  # numerically valid, but seq 2 now holds another event: refuse, never skip
        response = _get(feed, token, cursor=stale, max_text_bytes=4096)
        assert (response.status_code, response.json()["detail"]["code"]) == (409, "cursor_event_mismatch"), stale
        assert response.headers["cache-control"] == "no-store" and "復元後" not in response.text
    # The checkpoint taken before the snapshot still names its own event, so the refilled event is delivered.
    items, cursor = _read_all(feed, token, checkpoint)
    assert [(i["recording_id"], i["event_seq"]) for i in items] == [(refill, 2)]
    assert _texts(items[0]) == ["復元後に同じ番号を得た別の録音", "二つ目"]
    assert cursor == _head(feed, token)["head_cursor"] != stale_cursors[-1]
    assert cursor.split("_")[2] == "2"  # same number, different event
    # Summaries keyed to the lost source are flagged; the kept one is unchanged.
    assert _validity(feed, token, lost_item["source_id"], kept_item["source_id"]) == [
        (lost_item["source_id"], "unknown", None),
        (kept_item["source_id"], "available", kept_item["source_version"]),
    ]


def test_reads_log_no_transcript_text(harness: Harness, feed: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    token = _activate(harness)
    _transcribe(harness, ["ログに出ない合成発言", "二つ目"], seed=4551)
    with caplog.at_level(logging.DEBUG):
        _read_all(feed, token, _head(feed, token)["activation_cursor"])
    assert "ログに出ない合成発言" not in caplog.text and token not in caplog.text


def test_completion_events_commit_and_roll_back_with_finalization_and_wait_for_retries(
    harness: Harness, feed: TestClient
) -> None:
    token = _activate(harness)
    start = _head(feed, token)["activation_cursor"]
    failures = {"remaining": 1}

    def flaky(context: ChunkContext) -> TranscriptionResult:
        if context.chunk_index == 1 and failures["remaining"]:
            failures["remaining"] -= 1
            raise TranscriptionError("provider returned HTTP 503 (server_error)", retryable=True)
        return TranscriptionResult(segments=(TranscriptSegment(0, context.duration_ms, f"再試行後{context.chunk_index}"),))

    worker = harness.make_worker(FakeTranscriptionProvider(script=flaky))
    recording_id = harness.upload_ok(standard_wav(seed=4601))
    assert worker.run_once() is True
    assert harness.job_for(recording_id)["status"] == "queued"  # pending retry: nothing to deliver yet
    assert _page(feed, token, start)["items"] == [] and _event_rows(harness) == []

    conn = connect(harness.settings.db_path)
    try:
        with pytest.raises(RuntimeError, match="synthetic"):
            with transaction(conn):
                conn.execute("UPDATE recordings SET status = 'transcribed', transcribed_at_ms = 1 WHERE id = ?",
                             (recording_id,))
                raise RuntimeError("synthetic failure after the status update")
    finally:
        conn.close()
    assert _event_rows(harness) == []  # rolled back with the finalization

    harness.clock.advance(seconds=11)
    harness.drain(worker)
    ((seq, event_recording, completed_at_ms, event_id),) = _event_rows(harness)
    assert (event_recording, completed_at_ms) == (recording_id, to_ms(harness.clock()))
    assert event_id.startswith("tfe_") and len(event_id) == 36
    (item,) = _page(feed, token, start)["items"]
    assert (item["event_seq"], item["source_id"], _texts(item)) == (seq, event_id, ["再試行後0", "再試行後1"])
    assert item["replay_cursor"] == start  # the event before it is the activation position (seq 0)

    conn = connect(harness.settings.db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE transcript_feed_events SET completed_at_ms = 0")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM transcript_feed_events")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM transcript_feed_source_versions")
        with pytest.raises(sqlite3.IntegrityError):  # a version only changes to a new value
            conn.execute("UPDATE transcript_feed_source_versions SET version_id = version_id")
        with pytest.raises(sqlite3.IntegrityError):  # only recordings with a feed event have a version
            conn.execute(
                "INSERT INTO transcript_feed_source_versions VALUES ('rec_none', 'tfv_' || hex(randomblob(16)))"
            )
        with pytest.raises(sqlite3.IntegrityError):  # a credential can never start before the head (no backfill)
            conn.execute("""INSERT INTO transcript_feed_credentials (credential_id, name, token_sha256, baseline_seq,
                            created_at_ms) VALUES (?, 'x', ?, 0, 0)""", ("tfk_" + "0" * 32, "0" * 64))
    finally:
        conn.close()
    assert len(_event_rows(harness)) == 1


def test_cursor_problems_fail_closed(harness: Harness, feed: TestClient) -> None:
    token = _activate(harness)
    _transcribe(harness, ["カーソル検証", "二つ目"], seed=4701)
    head = _head(feed, token)
    start = head["activation_cursor"]
    prefix = _feed_prefix(start)
    event = head["head_cursor"].split("_")[3]  # the 32 hex event id at seq 1
    forged_event = "a" * 32 if event != "a" * 32 else "b" * 32
    cases = {
        "garbage": (422, "invalid_cursor"),
        "tfc1_" + start.removeprefix("tfc2_"): (422, "invalid_cursor"),  # the unreleased seq-only format
        "tfc2_" + "0" * 32 + "_0_0": (409, "cursor_feed_mismatch"),
        f"{prefix}_99_{forged_event}": (409, "cursor_ahead_of_feed"),
        f"{prefix}_1_{forged_event}": (409, "cursor_event_mismatch"),  # right seq, another event
        f"{prefix}_1_{forged_event}_0_1": (409, "cursor_event_mismatch"),
        f"{prefix}_1_{forged_event}_0_1_5_0": (409, "cursor_event_mismatch"),
        f"{prefix}_1": (422, "invalid_cursor"),  # no event id
        f"{prefix}_1_0": (422, "invalid_cursor"),  # seq 0's marker on a real event
        f"{prefix}_0_{event}": (422, "invalid_cursor"),  # seq 0 has no event
        f"{prefix}_0_0_0_0": (422, "invalid_cursor"),  # nothing to resume inside before the first event
        f"{prefix}_1_{event}_0_0_5": (422, "invalid_cursor"),  # a continuation needs both its offset and revision
    }
    assert _page(feed, token, f"{prefix}_1_{event}")["items"] == []  # the genuine cursor at seq 1 is accepted
    for cursor, (status, code) in cases.items():
        response = _get(feed, token, cursor=cursor)
        assert (response.status_code, response.json()["detail"]["code"]) == (status, code), cursor
    assert _get(feed, token).status_code == 422  # no implicit start position
    assert _get(feed, token, cursor=start, limit=transcript_feed.MAX_PAGE_ITEMS + 1).status_code == 422
    assert _get(feed, token, cursor=start, max_text_bytes=100).status_code == 422


def test_version_19_archive_upgrades_without_backfill(harness: Harness, feed: TestClient) -> None:
    old = _transcribe(harness, ["アップグレード前", "前の二つ目"], seed=4801)
    raw = sqlite3.connect(harness.settings.db_path)
    try:
        drop_schema_20_objects(raw)
        raw.execute("UPDATE schema_meta SET version = 19")
        raw.commit()
    finally:
        raw.close()

    init_db(harness.settings.db_path)

    conn = connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 20
        assert conn.execute("SELECT COUNT(*) FROM transcript_feed_events").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM transcript_feed_meta").fetchone()[0] == 1
        feed_id = conn.execute("SELECT feed_id FROM transcript_feed_meta").fetchone()[0]
    finally:
        conn.close()
    init_db(harness.settings.db_path)  # idempotent reopen keeps the feed id
    token = _activate(harness)
    assert _head(feed, token)["feed_id"] == feed_id
    new = _transcribe(harness, ["アップグレード後", "後の二つ目"], seed=4802)
    items, _ = _read_all(feed, token, _head(feed, token)["activation_cursor"])
    assert [item["recording_id"] for item in items] == [new] and old != new


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "::1", "localhost"])
def test_loopback_hosts_are_accepted(host: str) -> None:
    assert require_loopback_host(host) == host


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.10", "example.invalid", ""])
def test_non_loopback_hosts_are_refused(host: str) -> None:
    with pytest.raises(ConfigError, match="loopback"):
        require_loopback_host(host)


def test_feed_credential_cli_prints_the_secret_once_keeps_one_active_and_rotates(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGENTCH_DATA_DIR", str(harness.settings.data_dir))
    assert main(["feed-credential", "create", "--name", "synthetic-dot"]) == 0
    created = capsys.readouterr()
    assert created.out.strip().startswith(FEED_TOKEN_PREFIX)
    assert main(["feed-credential", "create", "--name", "another"]) == 1
    capsys.readouterr()
    assert main(["feed-credential", "list"]) == 0
    listing = capsys.readouterr().out
    assert "synthetic-dot" in listing and "active" in listing and created.out.strip() not in listing
    credential_id = listing.split("\t", 1)[0]

    assert main(["feed-credential", "rotate", credential_id]) == 0
    rotated = capsys.readouterr()
    assert rotated.out.strip().startswith(FEED_TOKEN_PREFIX) and rotated.out.strip() != created.out.strip()
    assert main(["feed-credential", "rotate", credential_id]) == 1  # already replaced
    capsys.readouterr()
    assert main(["feed-credential", "list"]) == 0
    listing = capsys.readouterr().out
    successor = listing.splitlines()[1].split("\t", 1)[0]
    assert f"rotated from {credential_id}" in listing and rotated.out.strip() not in listing

    assert main(["feed-credential", "revoke", successor]) == 0
    assert main(["feed-credential", "revoke", successor]) == 1
