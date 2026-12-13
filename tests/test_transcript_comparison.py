"""FR-03.4 comparison slice: admin-registered alternate text read side by side with a segment.

Synthetic audio, fake provider, offline. The alternate text is never a provider result, never adopted,
never searched, never cited by tasks and is erased with its segment.
"""

from __future__ import annotations

import builtins
import io
import json
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import Harness, drop_schema_14_objects, standard_wav, texts_script

from agentch import segment_erasure
from agentch.db import SCHEMA_VERSION, connect, init_db, transaction
from agentch.providers import FakeTranscriptionProvider

MARK = "ZQXCMP"  # appears only in candidate text, never in any transcript
CANDIDATE = f"資料は明後日までに{MARK}私が送ります。"


class _Recorder:
    def __init__(self) -> None:
        self.texts: dict[str, list[str]] = {}
        self.calls = 0

    def __call__(self, context: Any) -> Any:
        self.calls += 1
        return texts_script(self.texts)(context)


def _sql(harness: Harness, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
    conn = connect(harness.settings.db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def _dump(harness: Harness, *, exclude: tuple[str, ...] = ()) -> list[str]:
    conn = connect(harness.settings.db_path)
    try:
        return [line for line in conn.iterdump() if not any(f'"{t}"' in line for t in exclude)]
    finally:
        conn.close()


@pytest.fixture
def transcribed(harness: Harness) -> tuple[str, list[int], _Recorder, Any]:
    recorder = _Recorder()
    worker = harness.make_worker(FakeTranscriptionProvider(script=recorder))
    rid = harness.upload_ok(standard_wav(seed=141), recorded_at="2026-11-30T10:00:00+09:00")
    recorder.texts[rid] = ["資料は明日までに私が送ります。", "よろしくお願いします"]
    harness.drain(worker)
    segments = [r[0] for r in _sql(harness, "SELECT id FROM segments WHERE recording_id = ? ORDER BY start_ms", (rid,))]
    assert len(segments) == 2
    return rid, segments, recorder, worker


def _url(rid: str, sid: int) -> str:
    return f"/v1/admin/recordings/{rid}/segments/{sid}/comparisons"


def _post(harness: Harness, rid: str, sid: int, scope: str = "admin", **body: Any) -> Any:
    payload = {"label": "手入力の別書き起こし", "text": CANDIDATE, "expected_revision_version": 0, **body}
    return harness.client.post(_url(rid, sid), headers=harness.auth(scope), json=payload)


def _register(harness: Harness, rid: str, sid: int, **body: Any) -> dict[str, Any]:
    response = _post(harness, rid, sid, **body)
    assert response.status_code == 200, response.text
    return response.json()


def _correct(harness: Harness, rid: str, sid: int, text: str) -> None:
    response = harness.client.post(f"/v1/admin/recordings/{rid}/segments/{sid}/corrections",
                                   headers=harness.auth("admin"), json={"text": text})
    assert response.status_code == 200, response.text


def _erase_segment(harness: Harness, rid: str, sid: int) -> Any:
    admin = harness.auth("admin")
    base = f"/v1/admin/recordings/{rid}/segments/{sid}/erasure"
    preview = harness.client.post(f"{base}/preview", headers=admin, json={"recording_id": rid, "segment_id": sid})
    assert preview.status_code == 200, preview.text
    return preview.json(), lambda token: harness.client.post(base, headers=admin, json={
        "recording_id": rid, "segment_id": sid, "preview_token": token, "confirm": True})


def test_side_by_side_keeps_source_and_candidate_distinct(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    body = _register(harness, rid, first, note="社外議事録から")
    assert body["changed"] is True
    assert body["kind"] == "transcript_comparison"
    assert body["comparison_id"].startswith("tcm_") and len(body["comparison_id"]) == 36
    source, candidate = body["source"], body["candidate"]
    assert source["original"] == {"kind": "machine_transcript", "text": "資料は明日までに私が送ります。"}
    assert source["current"]["kind"] == "machine_transcript" and source["current"]["text"] == "資料は明日までに私が送ります。"
    assert source["citation"]["segment_id"] == first and source["citation"]["ref"].startswith(f"agentch:{rid}/segments/")
    assert candidate == {
        "kind": "admin_supplied_alternate_text", "label": "手入力の別書き起こし", "text": CANDIDATE,
        "note": "社外議事録から", "registered_at": "2026-12-01T03:00:00.000Z", "source_revision_version": 0,
        "source_revision_ref": None, "adopted": False,
    }
    assert body["stale"] is False and body["stale_reason"] is None
    # Nothing implies AI output, verification or an actual re-transcription.
    text = json.dumps(body, ensure_ascii=False).lower()
    for misleading in ("provider", "model", "ai_", "verified", "confidence", "retranscri", "whisper"):
        assert misleading not in text
    again = harness.get(f"/v1/admin/transcript-comparisons/{body['comparison_id']}", scope="admin")
    assert again.status_code == 200 and {**again.json(), "changed": True} == body


def test_registration_writes_only_the_artifact(
    harness: Harness, transcribed: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    rid, (first, second), recorder, worker = transcribed
    before = _dump(harness, exclude=("transcript_comparisons", "transcript_mutations", "sqlite_sequence"))
    calls = recorder.calls
    (mutations_before,) = _sql(harness, "SELECT counter FROM transcript_mutations WHERE recording_id = ?", (rid,))
    audio_root = str(harness.settings.audio_dir.resolve())
    real_open, real_io_open = builtins.open, io.open

    def guarded(real: Callable[..., Any]) -> Callable[..., Any]:
        def opener(file: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(file, (str, os.PathLike)) and str(Path(file).resolve()).startswith(audio_root):
                raise AssertionError("comparison opened audio")
            return real(file, *args, **kwargs)
        return opener

    monkeypatch.setattr(builtins, "open", guarded(real_open))
    monkeypatch.setattr(io, "open", guarded(real_io_open))
    created = _register(harness, rid, first)
    _register(harness, rid, second, label="second", text="別の書き起こし")
    harness.get(_url(rid, first), scope="admin")
    monkeypatch.undo()

    assert _dump(harness, exclude=("transcript_comparisons", "transcript_mutations", "sqlite_sequence")) == before
    assert _sql(harness, "SELECT COUNT(*) FROM transcript_comparisons")[0][0] == 2
    (mutations_after,) = _sql(harness, "SELECT counter FROM transcript_mutations WHERE recording_id = ?", (rid,))
    assert mutations_after[0] == mutations_before[0] + 2  # erasure previews go stale
    assert recorder.calls == calls and worker.run_once() is False and recorder.calls == calls
    assert created["candidate"]["text"] == CANDIDATE


def test_never_used_by_search_tasks_read_views_or_mcp(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    tasks_before = harness.get("/v1/tasks").json()
    _register(harness, rid, first)
    assert harness.search(MARK)["results"] == []
    assert harness.search("明後日")["results"] == []
    assert harness.get("/v1/tasks").json() == tasks_before
    for path in (f"/v1/recordings/{rid}", f"/v1/recordings/{rid}/segments/{first}"):
        response = harness.get(path)
        assert response.status_code == 200 and MARK not in response.text
    assert _sql(harness, "SELECT COUNT(*) FROM task_candidates WHERE text LIKE ?", (f"%{MARK}%",))[0][0] == 0
    # No read-scope or MCP code path references the artifact table.
    import agentch.api.read as read_module
    import agentch.mcp_server as mcp_module
    import agentch.queries as queries_module
    for module in (read_module, mcp_module, queries_module):
        assert "transcript_comparisons" not in Path(module.__file__).read_text(encoding="utf-8")


def test_admin_scope_and_strict_limits(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    for scope in ("read", "ingest"):
        assert _post(harness, rid, first, scope=scope).status_code == 403
        assert harness.get(_url(rid, first), scope=scope).status_code == 403
    assert harness.client.post(_url(rid, first), json={}).status_code == 401
    for bad in (
        {"label": "x" * 65}, {"text": "x" * 4001}, {"note": "x" * 501}, {"label": ""}, {"text": "   "},
        {"expected_revision_version": -1}, {"expected_revision_version": "0"}, {"expected_revision_version": None},
        {"expected_revision_version": False}, {"expected_revision_version": 0.0},
        {"adopt": True},
    ):
        assert _post(harness, rid, first, **bad).status_code == 422, bad
    missing = harness.client.post(_url(rid, first), headers=harness.auth("admin"), json={"label": "a", "text": "b"})
    assert missing.status_code == 422  # the source version is required
    assert _post(harness, "rec_" + "0" * 32, first).status_code == 404
    other = harness.upload_ok(standard_wav(seed=142))
    assert _post(harness, other, first).status_code == 404  # never another recording's segment
    assert _post(harness, rid, 10**9).status_code == 404
    assert harness.get("/v1/admin/transcript-comparisons/tcm_bad", scope="admin").status_code == 422
    assert harness.get(f"/v1/admin/transcript-comparisons/tcm_{'0' * 32}", scope="admin").status_code == 404
    assert _sql(harness, "SELECT COUNT(*) FROM transcript_comparisons")[0][0] == 0


def test_optimistic_version_and_one_comparison_per_snapshot(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    conflict = _post(harness, rid, first, expected_revision_version=1)
    assert conflict.status_code == 409 and conflict.json()["detail"]["code"] == "revision_conflict"
    created = _register(harness, rid, first)
    replay = _register(harness, rid, first)
    assert replay["changed"] is False and replay["comparison_id"] == created["comparison_id"]
    different = _post(harness, rid, first, text="違う内容")
    assert different.status_code == 409 and different.json()["detail"]["code"] == "comparison_exists"
    assert _sql(harness, "SELECT COUNT(*) FROM transcript_comparisons")[0][0] == 1


def test_source_change_marks_stale_and_keeps_everything(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    created = _register(harness, rid, first)
    _correct(harness, rid, first, "資料は明日までに私がお送りします。")
    view = harness.get(f"/v1/admin/transcript-comparisons/{created['comparison_id']}", scope="admin").json()
    assert view["stale"] is True and view["stale_reason"] == "source_revised"
    assert view["current_revision_version"] == 1
    assert view["source"]["original"]["text"] == "資料は明日までに私が送ります。"
    assert view["source"]["current"]["kind"] == "human_correction"
    assert view["source"]["current"]["text"] == "資料は明日までに私がお送りします。"
    assert view["candidate"] == created["candidate"]
    # The citation of the original segment is unchanged.
    assert view["source"]["citation"] == created["source"]["citation"]
    # The old snapshot is refused; the new one gets its own comparison.
    assert _post(harness, rid, first, expected_revision_version=0).status_code == 409
    fresh = _register(harness, rid, first, expected_revision_version=1)
    assert fresh["stale"] is False and fresh["candidate"]["source_revision_ref"].endswith("/revisions/1")
    # Clearing the correction is also a source change.
    harness.client.delete(f"/v1/admin/recordings/{rid}/segments/{first}/correction", headers=harness.auth("admin"))
    page = harness.get(_url(rid, first), scope="admin").json()
    assert [c["stale"] for c in page["comparisons"]] == [True, True]


def test_bounded_pagination(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    ids = []
    for version in range(3):
        ids.append(_register(harness, rid, first, expected_revision_version=version)["comparison_id"])
        _correct(harness, rid, first, f"訂正{version}")
    assert harness.get(_url(rid, first), scope="admin", limit=21).status_code == 422
    assert harness.get(_url(rid, first), scope="admin", limit=0).status_code == 422
    assert harness.get(_url(rid, first), scope="admin", cursor="x").status_code == 422
    page = harness.get(_url(rid, first), scope="admin", limit=2).json()
    assert [c["comparison_id"] for c in page["comparisons"]] == ids[:2] and page["next_cursor"]
    rest = harness.get(_url(rid, first), scope="admin", limit=2, cursor=page["next_cursor"]).json()
    assert [c["comparison_id"] for c in rest["comparisons"]] == ids[2:] and rest["next_cursor"] is None


def test_database_guard_refuses_unsafe_rows(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    insert = ("INSERT INTO transcript_comparisons (comparison_id, recording_id, segment_id, source_revision_version,"
              " label, text, created_at_ms) VALUES (?, ?, ?, ?, 'l', 't', 1)")
    for params in ((f"tcm_{'1' * 32}", rid, first, 1), (f"tcm_{'2' * 32}", "rec_" + "0" * 32, first, 0)):
        with pytest.raises(sqlite3.IntegrityError):
            _sql(harness, insert, params)
    created = _register(harness, rid, first)
    with pytest.raises(sqlite3.IntegrityError):
        _sql(harness, "UPDATE transcript_comparisons SET text = 'x' WHERE comparison_id = ?", (created["comparison_id"],))


def test_segment_erasure_deletes_comparisons_and_holds(harness: Harness, transcribed: Any) -> None:
    rid, (first, second), _, _ = transcribed
    created = _register(harness, rid, first, note="非公開メモ")
    kept = _register(harness, rid, second, text="残る比較")
    preview, confirm = _erase_segment(harness, rid, first)
    assert preview["comparison_artifacts"] == 1
    # A comparison registered after the preview makes it stale (mutation guard).
    _correct(harness, rid, first, "訂正")
    _register(harness, rid, first, expected_revision_version=1, text="後から")
    stale = confirm(preview["preview_token"])
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "stale_preview"
    preview, confirm = _erase_segment(harness, rid, first)
    assert preview["comparison_artifacts"] == 2
    assert confirm(preview["preview_token"]).status_code == 200

    assert _sql(harness, "SELECT COUNT(*) FROM transcript_comparisons WHERE segment_id = ?", (first,))[0][0] == 0
    dump = "\n".join(_dump(harness))
    for secret in (MARK, "非公開メモ", "後から"):
        assert secret not in dump
    gone = harness.get(f"/v1/admin/transcript-comparisons/{created['comparison_id']}", scope="admin")
    assert gone.status_code == 404
    held = _post(harness, rid, first)
    assert held.status_code == 409 and held.json()["detail"]["code"] == "segment_erased"
    assert harness.get(_url(rid, first), scope="admin").status_code == 409
    # The sibling's comparison survives untouched.
    assert harness.get(f"/v1/admin/transcript-comparisons/{kept['comparison_id']}", scope="admin").json() == {
        k: v for k, v in kept.items() if k != "changed"}
    listed = harness.get(_url(rid, second), scope="admin")
    assert [c["comparison_id"] for c in listed.json()["comparisons"]] == [kept["comparison_id"]]
    # Recording-wide hold: no new alternate text for any segment of this recording, at the API or the database.
    sibling = _post(harness, rid, second, text="新しい別案")
    assert sibling.status_code == 409 and sibling.json()["detail"]["code"] == "segment_erasure_hold"
    with pytest.raises(sqlite3.IntegrityError, match="current, unerased segment"):
        _sql(harness, "INSERT INTO transcript_comparisons (comparison_id, recording_id, segment_id,"
             " source_revision_version, label, text, created_at_ms) VALUES (?, ?, ?, 0, 'l', 't', 1)",
             (f"tcm_{'3' * 32}", rid, second))
    assert _sql(harness, "SELECT COUNT(*) FROM transcript_comparisons WHERE segment_id = ?", (second,))[0][0] == 1


def test_recording_erasure_deletes_comparisons_and_holds(harness: Harness, transcribed: Any) -> None:
    rid, (first, second), _, _ = transcribed
    _register(harness, rid, first)
    _register(harness, rid, second, text="二つ目")
    admin = harness.auth("admin")
    base = f"/v1/admin/recordings/{rid}/transcript-erasure"
    token = harness.client.post(f"{base}/preview", headers=admin, json={"recording_id": rid}).json()["preview_token"]
    assert harness.client.post(base, headers=admin, json={
        "recording_id": rid, "preview_token": token, "confirm": True}).status_code == 200
    assert _sql(harness, "SELECT COUNT(*) FROM transcript_comparisons")[0][0] == 0
    assert MARK not in "\n".join(_dump(harness))
    held = _post(harness, rid, first)
    assert held.status_code == 409 and held.json()["detail"]["code"] == "segment_erased"


def test_erasure_manifest_removes_comparisons_from_a_restored_backup(
    harness: Harness, transcribed: Any, tmp_path: Path
) -> None:
    rid, (first, _), _, _ = transcribed
    _register(harness, rid, first)
    backup = tmp_path / "backup.sqlite3"
    live = sqlite3.connect(harness.settings.db_path)
    copy = sqlite3.connect(backup)
    try:
        live.backup(copy)
    finally:
        live.close()
        copy.close()
    preview, confirm = _erase_segment(harness, rid, first)
    assert confirm(preview["preview_token"]).status_code == 200
    conn = connect(harness.settings.db_path)
    try:
        manifest = segment_erasure.export_manifest(conn)
    finally:
        conn.close()

    restored = connect(backup)
    try:
        assert restored.execute("SELECT COUNT(*) FROM transcript_comparisons").fetchone()[0] == 1
        with transaction(restored):
            report = segment_erasure.apply_manifest(restored, manifest, now_ms=1)
        assert report["segments_erased"] == [{"recording_id": rid, "segment_id": first}]
        assert restored.execute("SELECT COUNT(*) FROM transcript_comparisons").fetchone()[0] == 0
        assert MARK not in "\n".join(restored.iterdump())
    finally:
        restored.close()


def test_version_13_archive_upgrades_unchanged(harness: Harness, transcribed: Any) -> None:
    rid, _, _, _ = transcribed
    db = harness.settings.db_path
    conn = sqlite3.connect(db)
    try:
        drop_schema_14_objects(conn)
        conn.execute("UPDATE schema_meta SET version = 13")
        conn.commit()
    finally:
        conn.close()
    before = _dump(harness, exclude=("schema_meta",))
    init_db(db)
    init_db(db)  # idempotent reopen
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 20
        assert conn.execute("SELECT COUNT(*) FROM transcript_comparisons").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM auday_async_tasks").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM transcript_feed_events").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM transcript_feed_credentials").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM transcript_feed_meta").fetchone()[0] == 1
    finally:
        conn.close()
    added = ("transcript_comparisons", "auday_async_tasks", "segment_chunk_speakers",
             "CREATE TABLE people (", "TRIGGER people_", "INDEX people_", "recording_speaker_people",
             "voice_reference_intents", "chunk_block_commitments", "transcript_feed_")
    # Ignore added schema objects and the generated feed ID; existing data statements must remain byte-equal.
    after = [line for line in _dump(harness, exclude=("schema_meta",)) if not any(t in line for t in added)]
    assert after == [line for line in before if not any(t in line for t in added)]
    segments = [r[0] for r in _sql(harness, "SELECT id FROM segments WHERE recording_id = ? ORDER BY id", (rid,))]
    assert _register(harness, rid, segments[0])["changed"] is True
