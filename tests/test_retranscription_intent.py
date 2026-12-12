"""FR-03.4 intent slice: an admin records a re-transcription intent for ONE segment. Nothing runs.

Synthetic audio, fake provider, offline. Keys are synthetic placeholders. No test expects any execution:
no job, provider call, audio read or transcript/task/comparison change may follow from an intent.
"""

from __future__ import annotations

import builtins
import io
import json
import os
import sqlite3
import threading
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from conftest import Harness, drop_schema_15_objects, standard_wav, texts_script

from agentch import retranscription_intent, segment_erasure
from agentch.api import admin
from agentch.auth import revoke_token
from agentch.db import SCHEMA_VERSION, connect, init_db, transaction
from agentch.providers import FakeTranscriptionProvider
from agentch.storage import AudioStore
from agentch.timeutil import from_ms, iso_from_ms, to_ms

FIRST_TEXT = "資料は明日までに私が送ります。"


def _key(n: int) -> str:
    return f"synthetic-intent-key-{n:016d}"  # 37 chars of [A-Za-z0-9_-]; not a real credential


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
    rid = harness.upload_ok(standard_wav(seed=151), recorded_at="2026-11-30T10:00:00+09:00")
    recorder.texts[rid] = [FIRST_TEXT, "よろしくお願いします"]
    harness.drain(worker)
    segments = [r[0] for r in _sql(harness, "SELECT id FROM segments WHERE recording_id = ? ORDER BY start_ms", (rid,))]
    assert len(segments) == 2
    return rid, segments, recorder, worker


def _url(rid: str, sid: int) -> str:
    return f"/v1/admin/recordings/{rid}/segments/{sid}/retranscription-intents"


def _post(
    harness: Harness, rid: str, sid: int, *, key: str | None = _key(1), scope: str = "admin", **body: Any
) -> Any:
    payload = {"recording_id": rid, "segment_id": sid, "expected_revision": 0, **body}
    headers = harness.auth(scope)
    if key is not None:
        headers["Idempotency-Key"] = key
    return harness.client.post(_url(rid, sid), headers=headers, json=payload)


def _record(harness: Harness, rid: str, sid: int, **kwargs: Any) -> dict[str, Any]:
    response = _post(harness, rid, sid, **kwargs)
    assert response.status_code == 200, response.text
    return response.json()


def _get(harness: Harness, intent_id: str) -> Any:
    return harness.get(f"/v1/admin/retranscription-intents/{intent_id}", scope="admin")


def _code(response: Any) -> str:
    return response.json()["detail"]["code"]


def _count(harness: Harness) -> int:
    return _sql(harness, "SELECT COUNT(*) FROM retranscription_intents")[0][0]


def _expires_ms(harness: Harness, rid: str) -> int:
    return _sql(harness, "SELECT audio_expires_at_ms FROM recordings WHERE id = ?", (rid,))[0][0]


def _correct(harness: Harness, rid: str, sid: int, text: str) -> None:
    response = harness.client.post(f"/v1/admin/recordings/{rid}/segments/{sid}/corrections",
                                   headers=harness.auth("admin"), json={"text": text})
    assert response.status_code == 200, response.text


def _erase_segment(harness: Harness, rid: str, sid: int) -> tuple[dict[str, Any], Callable[[str], Any]]:
    admin = harness.auth("admin")
    base = f"/v1/admin/recordings/{rid}/segments/{sid}/erasure"
    preview = harness.client.post(f"{base}/preview", headers=admin, json={"recording_id": rid, "segment_id": sid})
    assert preview.status_code == 200, preview.text
    return preview.json(), lambda token: harness.client.post(base, headers=admin, json={
        "recording_id": rid, "segment_id": sid, "preview_token": token, "confirm": True})


# --- recording and viewing -------------------------------------------------------------------------


def test_records_pinned_evidence_and_never_claims_execution(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    body = _record(harness, rid, first)
    assert body["changed"] is True and body["kind"] == "retranscription_intent"
    assert body["intent_id"].startswith("rti_") and len(body["intent_id"]) == 36
    assert (body["execution_supported"], body["executed"], body["recheck_required"]) == (False, False, True)
    assert body["eligible_now"] is True and body["ineligible_reasons"] == []
    ((start, end, chunk_index, duration, size, sha, expires, file_id),) = _sql(harness, """
        SELECT s.start_ms, s.end_ms, c.chunk_index, r.duration_ms, r.byte_size, r.content_sha256,
               r.audio_expires_at_ms, a.id
        FROM segments AS s JOIN chunks AS c ON c.id = s.chunk_id JOIN recordings AS r ON r.id = s.recording_id
        JOIN audio_files AS a ON a.recording_id = r.id AND a.kind = 'original' WHERE s.id = ?""", (first,))
    assert 0 <= start < end <= duration and end - start <= retranscription_intent.MAX_SEGMENT_MS
    pinned = body["pinned_source"]
    assert pinned == {
        "source_revision_version": 0, "chunk_index": chunk_index, "start_ms": start, "end_ms": end,
        "recording_duration_ms": duration, "original_audio_file_id": file_id, "original_byte_size": size,
        "content_sha256_at_intake": sha, "bytes_verified": False, "audio_expires_at": iso_from_ms(expires),
    }
    # No text, paths, provider/model, raw key or approval wording.
    text = json.dumps(body, ensure_ascii=False)
    for secret in (FIRST_TEXT, "originals/", ".wav", "conversation", "fake", _key(1), "whisper", "relative_path"):
        assert secret not in text
    assert not {"approved", "authorized", "scheduled", "queued"}.intersection(body)
    assert "nothing was queued" in body["notice"].lower()
    again = _get(harness, body["intent_id"])
    assert again.status_code == 200 and {**again.json(), "changed": True} == body


def test_writes_only_the_intent_and_has_no_side_effects(
    harness: Harness, transcribed: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    rid, (first, second), recorder, worker = transcribed
    excluded = ("retranscription_intents", "transcript_mutations", "sqlite_sequence")
    before = _dump(harness, exclude=excluded)
    (mutations_before,) = _sql(harness, "SELECT counter FROM transcript_mutations WHERE recording_id = ?", (rid,))
    calls = recorder.calls
    tasks_before = harness.get("/v1/tasks").json()
    views_before = {p: harness.get(p).json() for p in (f"/v1/recordings/{rid}", f"/v1/recordings/{rid}/segments/{first}")}
    jobs_before = harness.get("/v1/admin/jobs", scope="admin").json()
    usage_before = _sql(harness, "SELECT COUNT(*) FROM usage_events")[0][0]
    original = harness.settings.audio_dir / _sql(
        harness, "SELECT relative_path FROM audio_files WHERE recording_id = ? AND kind = 'original'", (rid,))[0][0]
    stat_before = os.stat(original)
    audio_root = str(harness.settings.audio_dir.resolve())
    real_open, real_io_open = builtins.open, io.open

    def guarded(real: Callable[..., Any]) -> Callable[..., Any]:
        def opener(file: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(file, (str, os.PathLike)) and str(Path(file).resolve()).startswith(audio_root):
                raise AssertionError("intent opened audio")
            return real(file, *args, **kwargs)
        return opener

    monkeypatch.setattr(builtins, "open", guarded(real_open))
    monkeypatch.setattr(io, "open", guarded(real_io_open))
    created = _record(harness, rid, first)
    _record(harness, rid, second, key=_key(2))
    assert _record(harness, rid, first)["changed"] is False
    _get(harness, created["intent_id"])
    monkeypatch.undo()

    assert _dump(harness, exclude=excluded) == before
    assert _count(harness) == 2
    (mutations_after,) = _sql(harness, "SELECT counter FROM transcript_mutations WHERE recording_id = ?", (rid,))
    assert mutations_after[0] == mutations_before[0] + 2  # erasure previews go stale; a replay writes nothing
    assert harness.get("/v1/tasks").json() == tasks_before
    assert {p: harness.get(p).json() for p in views_before} == views_before
    assert harness.get("/v1/admin/jobs", scope="admin").json() == jobs_before
    assert _sql(harness, "SELECT COUNT(*) FROM usage_events")[0][0] == usage_before
    assert os.stat(original).st_mtime_ns == stat_before.st_mtime_ns
    assert recorder.calls == calls and worker.run_once() is False and recorder.calls == calls
    assert harness.search("明日")["results"]  # search is unchanged and still works
    # No read-scope, MCP, worker, job or provider code path references the intent table.
    import agentch.api.read as read_module
    import agentch.jobs as jobs_module
    import agentch.mcp_server as mcp_module
    import agentch.providers as providers_module
    import agentch.queries as queries_module
    import agentch.worker as worker_module
    for module in (read_module, mcp_module, queries_module, worker_module, jobs_module, providers_module):
        assert "retranscription_intent" not in Path(module.__file__).read_text(encoding="utf-8")
    # The raw key is never stored.
    assert _key(1) not in "\n".join(_dump(harness))
    ((digest,),) = _sql(harness, "SELECT key_sha256 FROM retranscription_intents WHERE intent_id = ?",
                        (created["intent_id"],))
    assert digest == retranscription_intent.key_hash(_key(1)) and _key(1) not in digest


def test_admin_scope_revoked_token_and_strict_input(harness: Harness, transcribed: Any) -> None:
    rid, (first, second), _, _ = transcribed
    for scope in ("read", "ingest"):
        assert _post(harness, rid, first, scope=scope).status_code == 403
        assert harness.get(f"/v1/admin/retranscription-intents/rti_{'0' * 32}", scope=scope).status_code == 403
    assert harness.client.post(_url(rid, first), json={}).status_code == 401
    for bad in (
        {"expected_revision": "0"}, {"expected_revision": False}, {"expected_revision": 0.0},
        {"expected_revision": None}, {"expected_revision": -1}, {"segment_id": "1"}, {"execute": True},
    ):
        assert _post(harness, rid, first, **bad).status_code == 422, bad
    assert _code(_post(harness, rid, first, segment_id=second)) == "segment_id_mismatch"
    assert _code(_post(harness, rid, first, recording_id="rec_" + "1" * 32)) == "recording_id_mismatch"
    for key in (None, "", "short", "x" * 31, "x" * 129, "has space" + "x" * 30, "a/b" + "x" * 30):
        response = _post(harness, rid, first, key=key)
        assert response.status_code == 422 and _code(response) == "invalid_idempotency_key"
        if key:
            assert key not in response.text  # never echoed
    assert _post(harness, "rec_" + "0" * 32, first, recording_id="rec_" + "0" * 32).status_code == 404
    other = harness.upload_ok(standard_wav(seed=152))
    foreign = _post(harness, other, first, recording_id=other)
    assert foreign.status_code == 409 and _code(foreign) == "retranscription_blocked"  # queued: blocked first
    assert _get(harness, "rti_bad").status_code == 422
    assert _get(harness, f"rti_{'0' * 32}").status_code == 404
    # A revoked admin token is refused before anything is read or written.
    ((token_id,),) = _sql(harness, "SELECT id FROM api_tokens WHERE scope = 'admin'")
    conn = connect(harness.settings.db_path)
    try:
        assert revoke_token(conn, token_id, to_ms(harness.clock()))
    finally:
        conn.close()
    assert _post(harness, rid, first).status_code == 401
    assert _count(harness) == 0


def test_segment_of_another_transcribed_recording_is_not_found(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), recorder, worker = transcribed
    other = harness.upload_ok(standard_wav(seed=153))
    recorder.texts[other] = ["別件"]
    harness.drain(worker)
    response = _post(harness, other, first, recording_id=other)
    assert response.status_code == 404 and _code(response) == "segment_not_found"
    assert _count(harness) == 0


# --- idempotency, one per revision, deterministic order --------------------------------------------


def test_replay_one_per_revision_and_key_conflicts(harness: Harness, transcribed: Any) -> None:
    rid, (first, second), _, _ = transcribed
    created = _record(harness, rid, first)
    replay = _record(harness, rid, first)
    assert replay["changed"] is False and replay["intent_id"] == created["intent_id"]
    # Another key for the same segment revision: at most one intent.
    other_key = _post(harness, rid, first, key=_key(2))
    assert other_key.status_code == 409 and _code(other_key) == "intent_exists"
    # The same key with a different target or payload.
    for kwargs in ({"segment_id": second}, {"expected_revision": 1}):
        sid = kwargs.get("segment_id", first)
        response = harness.client.post(_url(rid, sid), headers={**harness.auth("admin"), "Idempotency-Key": _key(1)},
                                       json={"recording_id": rid, "segment_id": first, "expected_revision": 0, **kwargs})
        assert response.status_code == 409 and _code(response) == "idempotency_key_conflict", kwargs
    assert _count(harness) == 1
    # A fresh key for the sibling works.
    assert _record(harness, rid, second, key=_key(3))["changed"] is True


def test_deterministic_order_replay_is_rechecked_first(harness: Harness, transcribed: Any) -> None:
    rid, (first, second), _, _ = transcribed
    _record(harness, rid, first)
    expires = _expires_ms(harness, rid)
    harness.clock.now = from_ms(expires)
    # 1. key conflict wins over every state check.
    conflict = _post(harness, rid, second, segment_id=second)
    assert _code(conflict) == "idempotency_key_conflict"
    # 3. an exact replay is rechecked and never returns the earlier intent once blocked.
    blocked = _post(harness, rid, first)
    assert blocked.status_code == 409 and _code(blocked) == "retranscription_blocked"
    assert blocked.json()["detail"]["blockers"] == ["audio_expired"]
    # Blockers outrank intent_exists for another key, too.
    assert _code(_post(harness, rid, first, key=_key(2))) == "retranscription_blocked"


def test_source_correction_moves_the_revision(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    created = _record(harness, rid, first)
    _correct(harness, rid, first, "資料は明日までに私がお送りします。")
    # Replay of the old revision: revision_conflict, not the stale intent.
    replay = _post(harness, rid, first)
    assert replay.status_code == 409 and _code(replay) == "revision_conflict"
    view = _get(harness, created["intent_id"]).json()
    assert view["eligible_now"] is False and view["ineligible_reasons"] == ["source_revised"]
    assert view["pinned_source"] == created["pinned_source"]  # immutable
    # The new revision gets its own intent (new key); the old key cannot be reused for it.
    assert _code(_post(harness, rid, first, expected_revision=1)) == "idempotency_key_conflict"
    fresh = _record(harness, rid, first, key=_key(2), expected_revision=1)
    assert fresh["pinned_source"]["source_revision_version"] == 1 and fresh["intent_id"] != created["intent_id"]
    # Clearing the correction is another revision.
    harness.client.delete(f"/v1/admin/recordings/{rid}/segments/{first}/correction", headers=harness.auth("admin"))
    assert _get(harness, fresh["intent_id"]).json()["ineligible_reasons"] == ["source_revised"]
    assert _count(harness) == 2


def test_changed_pinned_evidence_blocks_replay(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    created = _record(harness, rid, first)
    # Shorten the deadline consistently (as a clock correction could): everything else still passes.
    _sql(harness, "UPDATE recordings SET audio_expires_at_ms = audio_expires_at_ms - 1 WHERE id = ?", (rid,))
    _sql(harness, "UPDATE audio_files SET expires_at_ms = expires_at_ms - 1 WHERE recording_id = ?", (rid,))
    stale = _post(harness, rid, first)
    assert stale.status_code == 409 and _code(stale) == "intent_stale"
    view = _get(harness, created["intent_id"]).json()
    assert view["eligible_now"] is False and view["ineligible_reasons"] == ["pinned_evidence_changed"]


def test_two_writers_serialize_to_one_intent(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    store = AudioStore(harness.settings.audio_dir)
    writer = connect(harness.settings.db_path)
    result: dict[str, Any] = {}
    try:
        with transaction(writer):  # another process holds the write reservation and records first
            thread = threading.Thread(target=lambda: result.setdefault("r", _post(harness, rid, first, key=_key(2))))
            thread.start()
            outcome = retranscription_intent.record(
                writer, store, rid, first, expected_revision=0, idempotency_key=_key(1),
                now_ms=to_ms(harness.clock()), token_id=None,
            )
            assert outcome.changed is True
        thread.join(timeout=60)
    finally:
        writer.close()
    assert not thread.is_alive()
    assert result["r"].status_code == 409 and _code(result["r"]) == "intent_exists"
    assert _count(harness) == 1
    # The winner's key replays through the API.
    assert _record(harness, rid, first)["intent_id"] == outcome.row["intent_id"]


def test_clock_is_sampled_after_the_writer_wait(
    harness: Harness, transcribed: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deterministically cross the deadline at the transaction-acquisition boundary."""
    rid, (first, _), _, _ = transcribed
    expires = _expires_ms(harness, rid)
    harness.clock.now = from_ms(expires - 1)

    @contextmanager
    def crosses_deadline(conn):
        with transaction(conn):
            harness.clock.now = from_ms(expires)
            yield

    monkeypatch.setattr(admin, "transaction", crosses_deadline)
    response = _post(harness, rid, first)
    assert response.status_code == 409 and response.json()["detail"]["blockers"] == ["audio_expired"]
    assert _count(harness) == 0


# --- expiry, offsets, blockers ----------------------------------------------------------------------


def test_segment_outside_its_chunk_fails_closed(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    ((chunk_id, end),) = _sql(harness, "SELECT chunk_id, end_ms FROM segments WHERE id = ?", (first,))
    _sql(harness, "UPDATE chunks SET end_ms = ? WHERE id = ?", (end - 1, chunk_id))
    response = _post(harness, rid, first)
    assert response.status_code == 409 and _code(response) == "segment_offsets_unsupported"
    assert _count(harness) == 0


def test_segment_with_missing_chunk_is_not_found(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    conn = connect(harness.settings.db_path)
    try:
        # Deliberately corrupt synthetic input, bypassing normal write invariants only in this fixture.
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("DROP TRIGGER segments_source_immutable")
        conn.execute("UPDATE segments SET chunk_id = 999999 WHERE id = ?", (first,))
    finally:
        conn.close()
    response = _post(harness, rid, first)
    assert response.status_code == 404 and _code(response) == "segment_not_found"
    assert _count(harness) == 0


def test_original_evidence_fails_closed_even_without_preflight_blockers(
    harness: Harness, transcribed: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    rid, (first, _), _, _ = transcribed
    real = retranscription_intent.preflight.build
    monkeypatch.setattr(retranscription_intent.preflight, "build",
                        lambda *a, **k: {**real(*a, **k), "blockers": []})  # simulate a preflight gap
    _sql(harness, "UPDATE audio_files SET byte_size = byte_size + 1 WHERE recording_id = ? AND kind = 'original'",
         (rid,))
    response = _post(harness, rid, first)
    assert response.status_code == 409 and _code(response) == "original_evidence_unavailable"
    _sql(harness, "UPDATE audio_files SET deleted_at_ms = 1 WHERE recording_id = ? AND kind = 'original'", (rid,))
    assert _code(_post(harness, rid, first)) == "original_evidence_unavailable"
    assert _count(harness) == 0


def test_expiry_boundary_is_exact_and_rows_stay_inert(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    expires = _expires_ms(harness, rid)
    harness.clock.now = from_ms(expires - 1)
    created = _record(harness, rid, first)
    assert created["eligible_now"] is True
    harness.clock.now = from_ms(expires)
    blocked = _post(harness, rid, first)
    assert blocked.status_code == 409 and blocked.json()["detail"]["blockers"] == ["audio_expired"]
    view = _get(harness, created["intent_id"]).json()
    assert view["eligible_now"] is False and view["ineligible_reasons"] == ["audio_expired"]
    assert view["executed"] is False and _count(harness) == 1  # inert metadata; nothing persisted by the read


def test_offsets_guard(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    assert retranscription_intent.offsets_supported(0, 120_000, 120_000)
    assert not retranscription_intent.offsets_supported(0, 120_001, 200_000)
    assert not retranscription_intent.offsets_supported(5, 5, 10)
    assert not retranscription_intent.offsets_supported(-1, 5, 10)
    assert not retranscription_intent.offsets_supported(0, 11, 10)
    assert not retranscription_intent.offsets_supported(0, 5, None)
    ((end,),) = _sql(harness, "SELECT end_ms FROM segments WHERE id = ?", (first,))
    _sql(harness, "UPDATE recordings SET duration_ms = ? WHERE id = ?", (end - 1, rid))
    response = _post(harness, rid, first)
    assert response.status_code == 409 and _code(response) == "segment_offsets_unsupported"
    assert _count(harness) == 0


def test_database_guard_refuses_unsafe_rows(harness: Harness, transcribed: Any) -> None:
    rid, (first, second), _, _ = transcribed
    created = _record(harness, rid, first)
    ((row,),) = [(dict(r),) for r in _sql(harness, "SELECT * FROM retranscription_intents")]
    columns = [c for c in row if c != "id"]

    def insert(**overrides: Any) -> None:
        values = {**row, "intent_id": f"rti_{'9' * 32}", "key_sha256": "e" * 64, "segment_id": second, **overrides}
        _sql(harness, f"INSERT INTO retranscription_intents ({', '.join(columns)}) VALUES "
                      f"({', '.join('?' for _ in columns)})", tuple(values[c] for c in columns))

    ((s_start, s_end),) = _sql(harness, "SELECT start_ms, end_ms FROM segments WHERE id = ?", (second,))
    good = {"start_ms": s_start, "end_ms": s_end,
            "chunk_index": _sql(harness, "SELECT c.chunk_index FROM segments AS s JOIN chunks AS c ON c.id = s.chunk_id"
                                         " WHERE s.id = ?", (second,))[0][0]}
    for bad in (
        {**good, "start_ms": s_start + 1},  # offsets differ from the segment
        {**good, "source_revision_version": 1},  # not the current revision
        {**good, "recording_id": "rec_" + "0" * 32},
        {**good, "content_sha256": "0" * 64},
        {**good, "original_audio_file_id": 10**6},
        {**good, "created_at_ms": row["audio_expires_at_ms"]},  # at the deadline
        {**good, "segment_id": first},  # one per segment revision
        {**good, "key_sha256": row["key_sha256"]},  # one per key
    ):
        with pytest.raises(sqlite3.IntegrityError):
            insert(**bad)
    with pytest.raises(sqlite3.IntegrityError):
        _sql(harness, "UPDATE retranscription_intents SET start_ms = start_ms WHERE intent_id = ?",
             (created["intent_id"],))
    assert _count(harness) == 1


# --- erasure ----------------------------------------------------------------------------------------


def test_segment_erasure_deletes_intent_and_staleness(harness: Harness, transcribed: Any) -> None:
    rid, (first, second), _, _ = transcribed
    kept = _record(harness, rid, second, key=_key(2))
    preview, confirm = _erase_segment(harness, rid, first)
    assert preview["retranscription_intents"] == 0
    created = _record(harness, rid, first)  # recorded after the preview: the preview goes stale
    stale = confirm(preview["preview_token"])
    assert stale.status_code == 409 and _code(stale) == "stale_preview"
    preview, confirm = _erase_segment(harness, rid, first)
    assert preview["retranscription_intents"] == 1
    assert confirm(preview["preview_token"]).status_code == 200
    assert _get(harness, created["intent_id"]).status_code == 404
    assert _sql(harness, "SELECT COUNT(*) FROM retranscription_intents WHERE segment_id = ?", (first,))[0][0] == 0
    # The sibling's intent stays as inert metadata, reported ineligible (recording-wide erasure hold).
    view = _get(harness, kept["intent_id"]).json()
    assert view["eligible_now"] is False and view["ineligible_reasons"] == ["segment_erased"]
    held = _post(harness, rid, second, key=_key(3))
    assert held.status_code == 409 and held.json()["detail"]["blockers"] == ["segment_erased"]
    # The freed key of the erased intent cannot target the erased segment either.
    assert _post(harness, rid, first).status_code == 409


def test_recording_erasure_deletes_all_intents(harness: Harness, transcribed: Any) -> None:
    rid, (first, second), _, _ = transcribed
    _record(harness, rid, first)
    _record(harness, rid, second, key=_key(2))
    admin = harness.auth("admin")
    base = f"/v1/admin/recordings/{rid}/transcript-erasure"
    preview = harness.client.post(f"{base}/preview", headers=admin, json={"recording_id": rid}).json()
    assert preview["retranscription_intents"] == 2
    assert harness.client.post(base, headers=admin, json={
        "recording_id": rid, "preview_token": preview["preview_token"], "confirm": True}).status_code == 200
    assert _count(harness) == 0
    held = _post(harness, rid, first)
    assert held.status_code == 409 and held.json()["detail"]["blockers"][0] == "transcript_erased"


def test_erasure_manifest_removes_intents_from_a_restored_backup(
    harness: Harness, transcribed: Any, tmp_path: Path
) -> None:
    rid, (first, _), _, _ = transcribed
    _record(harness, rid, first)
    backup = tmp_path / "backup.sqlite3"
    live, copy = sqlite3.connect(harness.settings.db_path), sqlite3.connect(backup)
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
        assert restored.execute("SELECT COUNT(*) FROM retranscription_intents").fetchone()[0] == 1
        with transaction(restored):
            report = segment_erasure.apply_manifest(restored, manifest, now_ms=1)
        assert report["segments_erased"] == [{"recording_id": rid, "segment_id": first}]
        assert restored.execute("SELECT COUNT(*) FROM retranscription_intents").fetchone()[0] == 0
    finally:
        restored.close()


# --- migration --------------------------------------------------------------------------------------


def test_version_14_archive_upgrades_unchanged(harness: Harness, transcribed: Any) -> None:
    rid, (first, _), _, _ = transcribed
    db = harness.settings.db_path
    conn = sqlite3.connect(db)
    try:
        drop_schema_15_objects(conn)
        conn.execute("UPDATE schema_meta SET version = 14")
        conn.commit()
    finally:
        conn.close()
    before = _dump(harness, exclude=("schema_meta",))
    init_db(db)
    init_db(db)  # idempotent reopen
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 15
        assert conn.execute("SELECT COUNT(*) FROM retranscription_intents").fetchone()[0] == 0
    finally:
        conn.close()
    after = [line for line in _dump(harness, exclude=("schema_meta",)) if "retranscription_intents" not in line]
    assert after == [line for line in before if "retranscription_intents" not in line]
    assert _record(harness, rid, first)["changed"] is True
