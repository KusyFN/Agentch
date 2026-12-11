"""FR-03: append-only human transcript corrections and a cited, bounded segment context slice.

All audio and text are synthetic. The machine transcript (segments.text) and citation offsets
never change; corrections are history events, and tasks are never regenerated from them.
"""

from __future__ import annotations

import json
import sqlite3

import pytest
from conftest import Harness, standard_wav, texts_script
from test_task_completion_migration import _VERSION_2_DDL, RECORDING_ID

from agentch.config import Settings
from agentch.db import SCHEMA_VERSION, connect
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider

TEXTS = ["資料は明日までに私が送ります。", "確認してください。"]
CORRECTED = "資料は来週までに私が送ります。ﾃｽﾄ"  # half-width katakana must match テスト


def _process(harness: Harness, seed: int = 90) -> str:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    recording_id = harness.upload_ok(standard_wav(seed=seed), recorded_at="2026-11-30T10:00:00+09:00")
    texts[recording_id] = list(TEXTS)
    harness.drain(worker)
    return recording_id


def _segments(harness: Harness, recording_id: str) -> list[dict]:
    return harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]


def _correct(harness: Harness, recording_id: str, segment_id: int, text: str, scope: str = "admin", **extra):
    return harness.client.post(
        f"/v1/admin/recordings/{recording_id}/segments/{segment_id}/corrections",
        headers=harness.auth(scope), json={"text": text, **extra},
    )


def _clear(harness: Harness, recording_id: str, segment_id: int, scope: str = "admin"):
    return harness.client.delete(
        f"/v1/admin/recordings/{recording_id}/segments/{segment_id}/correction", headers=harness.auth(scope)
    )


def _context(harness: Harness, recording_id: str, segment_id: int, scope: str = "read", **params):
    return harness.get(f"/v1/recordings/{recording_id}/segments/{segment_id}", scope=scope, **params)


def test_correction_supersedes_search_and_keeps_citation(harness: Harness) -> None:
    recording_id = _process(harness)
    first = _segments(harness, recording_id)[0]
    segment_id = first["citation"]["segment_id"]
    assert first["transcript"]["kind"] == "machine_transcript" and first["transcript"]["version"] is None
    tasks_before = harness.get("/v1/tasks").json()["tasks"]
    tasks_count_before = len(tasks_before)
    task_before = next(t for t in tasks_before if t["kind"] == "commitment")

    response = _correct(harness, recording_id, segment_id, CORRECTED, note="聞き直し")
    assert response.status_code == 200, response.text

    # The superseded false text no longer surfaces as true by default.
    assert harness.search("明日")["results"] == []
    hit = harness.search("テスト")["results"][0]  # width-normalized match on the correction
    assert hit["citation"] == first["citation"]
    assert hit["transcript"]["kind"] == "human_correction"
    assert hit["transcript"]["version"] == 1
    assert hit["transcript"]["evidence_ref"] == f"agentch:{recording_id}/segments/{segment_id}/revisions/1"
    assert "confidence" not in json.dumps(hit)
    assert harness.search("来週")["results"][0]["snippet"] == CORRECTED

    # The original stays retrievable only as an explicitly requested, distinct source.
    original = harness.search("明日", text_source="original")
    assert original["text_source"] == "original"
    (orig_hit,) = original["results"]
    assert orig_hit["snippet"] == TEXTS[0]
    assert orig_hit["transcript"]["kind"] == "machine_transcript" and orig_hit["transcript"]["superseded"] is True
    assert orig_hit["citation"] == first["citation"]
    assert harness.search("テスト", text_source="original")["results"] == []

    listed = _segments(harness, recording_id)[0]
    assert listed["text"] == CORRECTED and listed["citation"] == first["citation"]
    assert listed["spoken_at"] == first["spoken_at"]

    # The task is not rewritten or regenerated; its evidence flags the correction.
    task = next(t for t in harness.get("/v1/tasks").json()["tasks"] if t["kind"] == "commitment")
    assert task["task_id"] == task_before["task_id"] and task["text"] == task_before["text"]
    assert task["due"] == task_before["due"] and task["review"] == task_before["review"]
    assert task["source"]["ref"] == task_before["source"]["ref"]
    assert task_before["source"]["evidence"]["segment_corrected"] is False
    assert task["source"]["evidence"] == {
        "extracted_from": "machine_transcript", "segment_corrected": True, "correction_version": 1,
        "correction_ref": f"agentch:{recording_id}/segments/{segment_id}/revisions/1",
        "latest_revision_version": 1, "latest_revision_kind": "human_correction",
        "latest_revision_ref": f"agentch:{recording_id}/segments/{segment_id}/revisions/1",
        "reviewed_revision_version": None, "needs_recheck": True, "follow_up_hold": "needs_recheck",
    }
    assert task_before["source"]["evidence"]["needs_recheck"] is False
    assert task_before["source"]["evidence"]["follow_up_hold"] is None
    assert len(harness.get("/v1/tasks").json()["tasks"]) == tasks_count_before  # nothing regenerated

    # Source row is untouched in the database.
    conn = connect(harness.settings.db_path)
    try:
        row = conn.execute("SELECT text, start_ms, end_ms FROM segments WHERE id = ?", (segment_id,)).fetchone()
    finally:
        conn.close()
    assert (row["text"], row["start_ms"], row["end_ms"]) == (
        TEXTS[0], first["citation"]["start_ms"], first["citation"]["end_ms"],
    )


def test_history_is_append_only_and_clear_restores_original(harness: Harness) -> None:
    recording_id = _process(harness, seed=91)
    segment_id = _segments(harness, recording_id)[0]["citation"]["segment_id"]

    assert _correct(harness, recording_id, segment_id, "一回目の訂正").status_code == 200
    assert _correct(harness, recording_id, segment_id, "二回目の訂正", expected_version=0).status_code == 409
    assert _correct(harness, recording_id, segment_id, "二回目の訂正", expected_version=1).status_code == 200
    assert harness.search("一回目")["results"] == []
    assert harness.search("二回目")["results"][0]["transcript"]["version"] == 2

    cleared = _clear(harness, recording_id, segment_id)
    assert cleared.status_code == 200, cleared.text
    body = cleared.json()
    assert [(h["version"], h["action"], h["text"]) for h in body["history"]] == [
        (1, "correct", "一回目の訂正"), (2, "correct", "二回目の訂正"), (3, "clear", None),
    ]
    assert body["original"]["text"] == TEXTS[0]
    assert body["segment"]["text"] == TEXTS[0]
    assert body["segment"]["transcript"]["kind"] == "machine_transcript"
    assert body["segment"]["transcript"]["history_version"] == 3
    assert _clear(harness, recording_id, segment_id).json()["history"] == body["history"]  # idempotent
    assert harness.search("明日")["results"][0]["transcript"]["kind"] == "machine_transcript"
    assert harness.search("二回目")["results"] == []
    task = next(t for t in harness.get("/v1/tasks").json()["tasks"] if t["kind"] == "commitment")
    assert task["source"]["evidence"]["segment_corrected"] is False

    conn = connect(harness.settings.db_path)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE segment_revisions SET text = 'x'")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE segments SET text = 'x' WHERE id = ?", (segment_id,))
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE segments SET start_ms = start_ms + 1 WHERE id = ?", (segment_id,))
    finally:
        conn.close()


def test_corrections_are_admin_only_and_validated(harness: Harness) -> None:
    recording_id = _process(harness, seed=92)
    segment_id = _segments(harness, recording_id)[0]["citation"]["segment_id"]
    for scope in ("read", "ingest"):
        assert _correct(harness, recording_id, segment_id, "x", scope=scope).status_code == 403
        assert _clear(harness, recording_id, segment_id, scope=scope).status_code == 403
        assert harness.get(
            f"/v1/admin/recordings/{recording_id}/segments/{segment_id}/revisions", scope=scope
        ).status_code == 403
    assert harness.client.post(
        f"/v1/admin/recordings/{recording_id}/segments/{segment_id}/corrections", json={"text": "x"}
    ).status_code == 401
    assert _correct(harness, recording_id, segment_id, "​ ").status_code == 422
    assert _correct(harness, recording_id, segment_id, "x" * 4001).status_code == 422
    assert _correct(harness, recording_id, segment_id, "x", confidence=0.9).status_code == 422  # extra forbidden
    assert _correct(harness, "rec_" + "f" * 32, segment_id, "x").status_code == 404
    assert _correct(harness, recording_id, 999_999, "x").status_code == 404
    assert _segments(harness, recording_id)[0]["transcript"]["history_version"] is None


def test_correction_after_audio_purge(harness: Harness) -> None:
    recording_id = _process(harness, seed=93)
    segment_id = _segments(harness, recording_id)[0]["citation"]["segment_id"]
    harness.clock.advance(days=400)
    assert harness.client.post("/v1/admin/retention/purge", headers=harness.auth("admin")).status_code == 200
    assert harness.get(f"/v1/recordings/{recording_id}").json()["audio_retention"]["purged"] is True

    assert _correct(harness, recording_id, segment_id, CORRECTED).status_code == 200
    hit = harness.search("来週")["results"][0]
    assert hit["transcript"]["kind"] == "human_correction"
    assert hit["transcript"]["corrected_at"] is not None


def test_segment_context_is_bounded_text_only_and_read_scoped(harness: Harness) -> None:
    recording_id = _process(harness, seed=94)
    first, second = _segments(harness, recording_id)
    first_id, second_id = first["citation"]["segment_id"], second["citation"]["segment_id"]
    assert _correct(harness, recording_id, first_id, CORRECTED).status_code == 200

    response = _context(harness, recording_id, second_id)
    assert response.status_code == 200, response.text
    body = response.json()
    assert "untrusted" in body["content_notice"]
    assert body["segment"]["citation"] == second["citation"] and body["segment"]["text"] == TEXTS[1]
    assert [s["text"] for s in body["context"]["before"]] == [CORRECTED]
    assert body["context"]["before"][0]["transcript"]["kind"] == "human_correction"
    assert body["context"]["after"] == [] and body["context"]["more_after"] is False
    assert body["context"]["max_per_side"] == 3
    serialized = json.dumps(body)
    assert all(key not in serialized for key in ('"audio_url"', '"audio_bytes"', '"download_url"', '"relative_path"'))

    no_context = _context(harness, recording_id, first_id, before=0, after=0).json()
    assert no_context["context"]["before"] == [] and no_context["context"]["after"] == []
    assert no_context["context"]["more_after"] is True
    assert "original" not in no_context["segment"]
    with_original = _context(harness, recording_id, first_id, include_original="true").json()["segment"]
    assert with_original["text"] == CORRECTED
    assert with_original["original"] == {"kind": "machine_transcript", "superseded": True, "text": TEXTS[0]}

    assert _context(harness, recording_id, first_id, before=4).status_code == 422
    assert _context(harness, recording_id, first_id, after=100).status_code == 422
    assert _context(harness, recording_id, 999_999).status_code == 404
    other = _process(harness, seed=95)
    assert _context(harness, other, first_id).status_code == 404  # segment of another recording
    assert _context(harness, recording_id, first_id, scope="ingest").status_code == 403
    assert harness.client.get(f"/v1/recordings/{recording_id}/segments/{first_id}").status_code == 401


def test_mcp_segment_context_tool(harness: Harness) -> None:
    recording_id = _process(harness, seed=96)
    segment_id = _segments(harness, recording_id)[1]["citation"]["segment_id"]
    server = McpServer(harness.client, harness.tokens["read"])

    def call(arguments: dict) -> dict:
        message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": "get_segment_context", "arguments": arguments}}
        return server.handle_message(message)["result"]

    result = call({"recording_id": recording_id, "segment_id": segment_id, "before": 1})
    assert result["isError"] is False
    payload = json.loads(result["content"][0]["text"])
    assert payload["segment"]["citation"]["segment_id"] == segment_id
    assert len(payload["context"]["before"]) == 1
    assert call({"recording_id": recording_id, "segment_id": "1/../../admin"})["isError"] is True
    assert call({"recording_id": "../admin/jobs", "segment_id": 1})["isError"] is True
    assert call({"recording_id": recording_id, "segment_id": segment_id, "before": 9})["isError"] is True
    ingest = McpServer(harness.client, harness.tokens["ingest"])
    denied = ingest.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": "get_segment_context", "arguments": {"recording_id": recording_id, "segment_id": segment_id}}})
    assert denied["result"]["isError"] is True and "403" in denied["result"]["content"][0]["text"]


@pytest.fixture
def version_5_database(settings: Settings) -> None:
    """Synthetic populated schema-5 archive (speaker ids and self marker) written before init_db."""
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.db_path)
    try:
        conn.executescript(_VERSION_2_DDL)
        conn.executescript(
            f"""
            ALTER TABLE task_candidates ADD COLUMN completed_at_ms INTEGER;
            ALTER TABLE task_candidates ADD COLUMN completion_note TEXT;
            ALTER TABLE task_candidates ADD COLUMN due_date_reference TEXT;
            ALTER TABLE recording_speakers ADD COLUMN speaker_id TEXT;
            ALTER TABLE recording_speakers ADD COLUMN is_self INTEGER NOT NULL DEFAULT 0
                CHECK (is_self IN (0, 1));
            INSERT INTO schema_meta VALUES (5);
            INSERT INTO api_tokens VALUES (1, 'old-ingest', 'ingest', '{"a" * 64}', 0, NULL);
            INSERT INTO recordings (id, source, ingest_token_id, content_sha256, byte_size, recorded_at_trusted,
                recorded_at_basis, occurred_at_ms, received_at_ms, audio_expires_at_ms, status)
                VALUES ('{RECORDING_ID}', 'manual', 1, '{"b" * 64}', 1000, 1, 'client_recorded_at',
                        1795999200000, 1795999300000, 1798591200000, 'transcribed');
            INSERT INTO audio_files VALUES (1, '{RECORDING_ID}', 'chunk', 'synthetic-a.wav',
                1000, 1795999200000, 1798591200000, NULL);
            INSERT INTO chunks VALUES (1, '{RECORDING_ID}', 0, 0, 6000, 1, 'transcribed', 1795999200000);
            INSERT INTO segments VALUES (7, '{RECORDING_ID}', 1, 1600, 3400, 'A', '見積書を送ります', '見積書を送ります');
            INSERT INTO segments VALUES (8, '{RECORDING_ID}', 1, 3400, 5000, 'B', 'ﾃｽﾄです', 'テストです');
            INSERT INTO recording_speakers VALUES ('{RECORDING_ID}', 'A', '話者甲', '話者甲', 0,
                'spk_{"1" * 32}', 1);
            INSERT INTO task_candidates (id, recording_id, segment_id, text, kind, commitment, owner_label,
                due_text, due_date, due_date_basis, review_state, review_note, reviewed_at_ms, created_at_ms,
                completed_at_ms, completion_note, due_date_reference)
                VALUES (11, '{RECORDING_ID}', 7, '見積書を送ります', 'commitment', 'explicit', 'A',
                        '12月2日', '2026-12-02', 'explicit_date', 'accepted', '確認済み', 5, 1, 9, '済', NULL);
            INSERT INTO task_candidates (id, recording_id, segment_id, text, kind, commitment, owner_label,
                due_text, due_date, due_date_basis, review_state, review_note, reviewed_at_ms, created_at_ms,
                completed_at_ms, completion_note, due_date_reference)
                VALUES (12, '{RECORDING_ID}', 8, 'テストを送ります', 'commitment', 'explicit', 'B',
                        '12月2日', '2026-12-02', 'explicit_date', 'accepted', '旧レビュー', 6, 2, NULL, NULL, NULL);
            """
        )
    finally:
        conn.close()


def test_version_5_archive_migrates_and_accepts_corrections(version_5_database: None, harness: Harness) -> None:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION
        assert conn.execute("SELECT COUNT(*) FROM segment_revisions").fetchone()[0] == 0
        assert conn.execute("SELECT speaker_id, is_self FROM recording_speakers").fetchone() == ("spk_" + "1" * 32, 1)
        # The new column is added as NULL; no existing review value is touched.
        assert conn.execute(
            "SELECT id, review_state, review_note, reviewed_at_ms, review_evidence_version FROM task_candidates ORDER BY id"
        ).fetchall() == [(11, "accepted", "確認済み", 5, None), (12, "accepted", "旧レビュー", 6, None)]
    finally:
        conn.close()

    # An old reviewed candidate without any revisions stays valid and keeps its follow-up.
    assert _follow_up_ids(harness) == [12]
    legacy = _task(harness, 12)["source"]["evidence"]
    assert legacy["reviewed_revision_version"] is None and legacy["latest_revision_version"] is None
    assert legacy["needs_recheck"] is False and legacy["follow_up_hold"] is None
    assert _correct(harness, RECORDING_ID, 8, "テストを来週送ります").status_code == 200
    assert _follow_up_ids(harness) == []
    assert _task(harness, 12)["source"]["evidence"]["needs_recheck"] is True

    recording = harness.get(f"/v1/recordings/{RECORDING_ID}").json()
    assert recording["received_at"] is not None and recording["recording_time"]["source_start"] is not None
    task_before = harness.get("/v1/tasks").json()["tasks"][0]
    assert task_before["task_id"] == 11 and task_before["completion"]["note"] == "済"
    assert task_before["owner_relation"] == "self"
    assert task_before["source"]["ref"] == f"agentch:{RECORDING_ID}/segments/7@1600-3400ms"
    assert harness.search("テスト")["results"][0]["citation"]["segment_id"] == 8  # legacy norm still matches

    assert _correct(harness, RECORDING_ID, 7, "請求書を送ります").status_code == 200
    assert harness.search("見積書")["results"] == []
    assert harness.search("請求書")["results"][0]["citation"]["ref"] == f"agentch:{RECORDING_ID}/segments/7@1600-3400ms"
    task = harness.get("/v1/tasks").json()["tasks"][0]
    assert task["text"] == "見積書を送ります" and task["source"]["evidence"]["segment_corrected"] is True
    for key in ("task_id", "due", "review", "completion", "owner"):
        assert task[key] == task_before[key]


def _review(harness: Harness, task_id: int, state: str = "accepted", scope: str = "admin", **extra):
    return harness.client.patch(
        f"/v1/admin/tasks/{task_id}", json={"review_state": state, **extra}, headers=harness.auth(scope)
    )


def _follow_up_ids(harness: Harness) -> list[int]:
    return [t["task_id"] for t in harness.get("/v1/follow-ups").json()["follow_ups"]]


def _task(harness: Harness, task_id: int) -> dict:
    return next(t for t in harness.get("/v1/tasks").json()["tasks"] if t["task_id"] == task_id)


def test_correction_holds_stale_followup_without_discarding_accepted_task(harness: Harness) -> None:
    recording_id = _process(harness, seed=97)
    first = _segments(harness, recording_id)[0]
    segment_id = first["citation"]["segment_id"]
    initial = harness.get("/v1/follow-ups").json()["follow_ups"]
    assert len(initial) == 1
    task_id = initial[0]["task_id"]
    assert _review(harness, task_id).status_code == 200
    assert _correct(harness, recording_id, segment_id, CORRECTED).status_code == 200
    assert harness.get("/v1/follow-ups").json()["follow_ups"] == []
    kept = _task(harness, task_id)
    assert kept["review"]["state"] == "accepted" and kept["source"]["evidence"]["segment_corrected"]
    # Clearing is itself a post-extraction change: the task stays held until a human reconfirms it.
    assert _clear(harness, recording_id, segment_id).status_code == 200
    assert _follow_up_ids(harness) == []
    assert _task(harness, task_id)["source"]["evidence"]["follow_up_hold"] == "needs_recheck"
    assert _review(harness, task_id, expected_revision_version=2).status_code == 200
    assert _follow_up_ids(harness) == [task_id]


def test_accept_correct_clear_rereview_flow(harness: Harness) -> None:
    recording_id = _process(harness, seed=98)
    segment_id = _segments(harness, recording_id)[0]["citation"]["segment_id"]
    (task_id,) = _follow_up_ids(harness)
    original = _task(harness, task_id)

    # 1. Accept with no revisions: valid, unchanged semantics (reviewed version null).
    accepted = _review(harness, task_id, expected_revision_version=0)
    assert accepted.status_code == 200, accepted.text
    evidence = accepted.json()["source"]["evidence"]
    assert evidence["reviewed_revision_version"] is None and evidence["latest_revision_version"] is None
    assert evidence["needs_recheck"] is False and evidence["follow_up_hold"] is None
    assert _follow_up_ids(harness) == [task_id]

    # 2. Correct: held as needing recheck; task words untouched.
    assert _correct(harness, recording_id, segment_id, CORRECTED).status_code == 200
    assert _follow_up_ids(harness) == []
    evidence = _task(harness, task_id)["source"]["evidence"]
    assert (evidence["latest_revision_version"], evidence["needs_recheck"]) == (1, True)

    # 3. Re-review while the correction is in force: recheck satisfied, but an active correction
    #    still excludes the original-text task from follow-ups. The task text is never rewritten.
    assert _review(harness, task_id, expected_revision_version=0).status_code == 409  # stale view
    rereviewed = _review(harness, task_id, expected_revision_version=1)
    assert rereviewed.status_code == 200, rereviewed.text
    body = rereviewed.json()
    assert body["text"] == original["text"] and body["due"] == original["due"] and body["owner"] == original["owner"]
    assert body["source"]["evidence"]["reviewed_revision_version"] == 1
    assert body["source"]["evidence"]["needs_recheck"] is False
    assert body["source"]["evidence"]["follow_up_hold"] == "correction_in_force"
    assert _follow_up_ids(harness) == []

    # 4. Clear: the earlier association (reviewed at v1) is stale, so the task stays held.
    assert _clear(harness, recording_id, segment_id).status_code == 200
    evidence = _task(harness, task_id)["source"]["evidence"]
    assert evidence["latest_revision_version"] == 2 and evidence["latest_revision_kind"] == "correction_cleared"
    assert evidence["reviewed_revision_version"] == 1 and evidence["needs_recheck"] is True
    assert evidence["latest_revision_ref"] == f"agentch:{recording_id}/segments/{segment_id}/revisions/2"
    assert _follow_up_ids(harness) == []

    # 5. Explicit re-review against v2 reconfirms; optimistic check rejects the stale v1 view.
    assert _review(harness, task_id, expected_revision_version=1).status_code == 409
    assert _review(harness, task_id).status_code == 409  # a client on an old view must not revive the task
    assert _task(harness, task_id)["source"]["evidence"]["reviewed_revision_version"] == 1  # 409 changed nothing
    assert _review(harness, task_id, expected_revision_version=2).status_code == 200
    assert _follow_up_ids(harness) == [task_id]
    final = _task(harness, task_id)
    assert final["text"] == original["text"] and final["source"]["ref"] == original["source"]["ref"]
    assert final["source"]["evidence"]["reviewed_revision_version"] == 2

    # A later correction again holds it, even though the task was reviewed before.
    assert _correct(harness, recording_id, segment_id, "三回目").status_code == 200
    assert _follow_up_ids(harness) == []

    # Review validation: extra fields and negative versions rejected; current version is required after edits.
    assert _review(harness, task_id, expected_revision_version=-1).status_code == 422
    assert _review(harness, task_id, confidence=1).status_code == 422
    assert harness.client.patch(f"/v1/admin/tasks/{task_id}", json={"review_state": "pending", "note": "x", "expected_revision_version": 3},
                                headers=harness.auth("admin")).status_code == 200


def test_revision_ref_resolves_for_read_scope(harness: Harness) -> None:
    recording_id = _process(harness, seed=99)
    segment = _segments(harness, recording_id)[0]
    segment_id = segment["citation"]["segment_id"]
    _correct(harness, recording_id, segment_id, CORRECTED, note="管理者メモ")
    _clear(harness, recording_id, segment_id)
    base = f"/v1/recordings/{recording_id}/segments/{segment_id}/revisions"

    first = harness.get(f"{base}/1")
    assert first.status_code == 200, first.text
    body = first.json()
    assert "untrusted" in body["content_notice"]
    assert body["citation"] == segment["citation"]
    assert body["revision"] == {
        "version": 1, "kind": "human_correction", "text": CORRECTED,
        "created_at": body["revision"]["created_at"],
        "evidence_ref": f"agentch:{recording_id}/segments/{segment_id}/revisions/1",
        "superseded": True, "latest_version": 2,
    }
    assert body["revision"]["created_at"] is not None
    serialized = json.dumps(body, ensure_ascii=False)
    assert "管理者メモ" not in serialized and "token" not in serialized and '"note"' not in serialized

    cleared = harness.get(f"{base}/2").json()["revision"]
    assert cleared["kind"] == "correction_cleared" and cleared["text"] is None
    assert cleared["superseded"] is False

    # Every ref the task evidence emits resolves.
    task = next(t for t in harness.get("/v1/tasks").json()["tasks"] if t["kind"] == "commitment")
    ref = task["source"]["evidence"]["latest_revision_ref"]
    assert ref == f"agentch:{recording_id}/segments/{segment_id}/revisions/2"
    assert harness.get("/v1/recordings/" + ref.removeprefix("agentch:")).json()["revision"] == cleared
    assert harness.get(f"{base}/3").status_code == 404
    assert harness.get(f"{base}/0").status_code == 422
    other = _process(harness, seed=100)
    assert harness.get(f"/v1/recordings/{other}/segments/{segment_id}/revisions/1").status_code == 404
    assert harness.get(f"{base}/1", scope="ingest").status_code == 403
    assert harness.client.get(f"{base}/1").status_code == 401

    server = McpServer(harness.client, harness.tokens["read"])

    def call(token_server: McpServer, arguments: dict) -> dict:
        return token_server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "get_segment_revision", "arguments": arguments}})["result"]

    result = call(server, {"recording_id": recording_id, "segment_id": segment_id, "version": 2})
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"])["revision"]["kind"] == "correction_cleared"
    for bad in ({"recording_id": recording_id, "segment_id": segment_id, "version": 0},
                {"recording_id": recording_id, "segment_id": segment_id, "version": "1/../x"},
                {"recording_id": recording_id, "segment_id": segment_id, "version": True}):
        assert call(server, bad)["isError"] is True
    denied = call(McpServer(harness.client, harness.tokens["ingest"]),
                  {"recording_id": recording_id, "segment_id": segment_id, "version": 1})
    assert denied["isError"] is True and "403" in denied["content"][0]["text"]
