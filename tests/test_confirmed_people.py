"""Issue #66 first slice: an admin-curated people registry and explicit slot-to-person links (schema 17).

All data is synthetic (generated tones, the fake provider, placeholder names). No embedding, voiceprint or
automatic link is created: a slot refers to a person only after an explicit admin link of that exact slot.
"""

from __future__ import annotations

import sqlite3
from typing import Any

import pytest
from conftest import Harness, drop_schema_17_objects, standard_wav, texts_script
from test_segment_erasure import _erase as erase_segment
from test_speakers_and_tasks import SequenceDiarizer
from test_transcript_erasure import _confirm as confirm_erasure
from test_transcript_erasure import _token as erasure_token

from agentch.db import SCHEMA_VERSION, init_db
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider

PRIVATE_NOTE = "private-attribute-marker-7f3"
TEXTS = ["資料は明日までに私が送ります。", "確認してください。"]
READ_PERSON_KEYS = {"kind", "person_id", "display_name"}


def _process(harness: Harness, seeds: list[int]) -> list[str]:
    """Each recording gets two segments: label A (first) and label B (second)."""
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(
        FakeTranscriptionProvider(script=texts_script(texts)), diarizer=SequenceDiarizer(["c1", "c2"])
    )
    ids = []
    for seed in seeds:
        recording_id = harness.upload_ok(standard_wav(seed=seed), recorded_at="2026-11-30T10:00:00+09:00")
        texts[recording_id] = list(TEXTS)
        ids.append(recording_id)
    harness.drain(worker)
    return ids


def _admin(harness: Harness, method: str, path: str, **kwargs: Any) -> Any:
    return harness.client.request(method, f"/v1/admin{path}", headers=harness.auth("admin"), **kwargs)


def _create(harness: Harness, name: str, attributes: dict[str, str] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"display_name": name}
    if attributes is not None:
        body["attributes"] = attributes
    response = _admin(harness, "POST", "/people", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def _speaker_id(harness: Harness, recording_id: str, label: str) -> str:
    speakers = harness.get(f"/v1/recordings/{recording_id}").json()["speakers"]
    return next(s["speaker_id"] for s in speakers if s["label"] == label)


def _link(harness: Harness, recording_id: str, label: str, person_id: str, *, expected: str | None = None,
          speaker_id: str | None = None) -> Any:
    return _admin(harness, "PUT", f"/recordings/{recording_id}/speakers/{label}/person", json={
        "person_id": person_id,
        "speaker_id": speaker_id or _speaker_id(harness, recording_id, label),
        "expected_person_id": expected,
    })


def _unlink(harness: Harness, recording_id: str, label: str, expected: str) -> Any:
    return _admin(harness, "DELETE", f"/recordings/{recording_id}/speakers/{label}/person",
                  params={"speaker_id": _speaker_id(harness, recording_id, label), "expected_person_id": expected})


def _persons_by_label(harness: Harness, **params: Any) -> list[tuple[str, str, str | None]]:
    body = harness.search("。", include_person="true", **params)
    return sorted(
        (r["citation"]["recording_id"], r["speaker"]["label"],
         r["confirmed_person"]["person_id"] if r["confirmed_person"] else None)
        for r in body["results"]
    )


def _rows(harness: Harness, sql: str, *params: object) -> list[tuple]:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def test_default_responses_are_unchanged_by_registry_and_links(harness: Harness) -> None:
    """The existing search adapter, recording views and task owners see exactly what they saw before."""
    first, second = _process(harness, [101, 102])
    before = {
        "search": harness.search("。"),
        "search_relevance": harness.search("資料 送ります", order="relevance"),
        "recording": harness.get(f"/v1/recordings/{first}").json(),
        "segments": harness.get(f"/v1/recordings/{first}/segments").json(),
        "tasks": harness.get("/v1/tasks").json(),
    }
    person = _create(harness, "Person Alpha", {"note": PRIVATE_NOTE})
    assert _link(harness, first, "A", person["person_id"]).status_code == 200
    assert _link(harness, second, "A", person["person_id"]).status_code == 200

    after = {
        "search": harness.search("。"),
        "search_relevance": harness.search("資料 送ります", order="relevance"),
        "recording": harness.get(f"/v1/recordings/{first}").json(),
        "segments": harness.get(f"/v1/recordings/{first}/segments").json(),
        "tasks": harness.get("/v1/tasks").json(),
    }
    assert after == before
    assert "confirmed_person" not in str(after) and "include_person" not in after["search"]
    # Linking never wrote the person's name into a slot (task owners are covered by the equal task list above).
    assert _rows(harness, "SELECT display_name FROM recording_speakers") == [(None,)] * 4


def test_explicit_links_are_reused_across_recordings_and_shown_only_on_opt_in(harness: Harness) -> None:
    first, second, third = _process(harness, [111, 112, 113])
    alpha = _create(harness, "Person Alpha", {"team": "fixture", "note": PRIVATE_NOTE})
    beta = _create(harness, "Person Beta")
    assert alpha["attributes"] == {"note": PRIVATE_NOTE, "team": "fixture"} and alpha["revision"] == 1

    linked = _link(harness, first, "A", alpha["person_id"])
    assert linked.status_code == 200, linked.text
    assert linked.json()["changed"] is True
    assert linked.json()["confirmed_person"] == {
        "kind": "confirmed_person", "person_id": alpha["person_id"], "display_name": "Person Alpha",
    }
    assert linked.json()["speaker"]["display_name"] is None  # the slot name is independent
    assert _link(harness, second, "B", alpha["person_id"]).status_code == 200
    assert _link(harness, second, "A", beta["person_id"]).status_code == 200

    assert _persons_by_label(harness) == sorted([
        (first, "A", alpha["person_id"]), (first, "B", None),
        (second, "A", beta["person_id"]), (second, "B", alpha["person_id"]),
        (third, "A", None), (third, "B", None),
    ])
    only_alpha = harness.search("。", person_id=alpha["person_id"])
    assert only_alpha["include_person"] is True
    assert sorted((r["citation"]["recording_id"], r["speaker"]["label"]) for r in only_alpha["results"]) == sorted(
        [(first, "A"), (second, "B")]
    )
    for result in only_alpha["results"]:
        assert set(result["confirmed_person"]) == READ_PERSON_KEYS

    # Read scope: id and name only, never private attributes or provenance.
    listed = harness.get("/v1/people")
    assert listed.status_code == 200
    assert listed.json()["people"] == [
        {"kind": "confirmed_person", "person_id": alpha["person_id"], "display_name": "Person Alpha"},
        {"kind": "confirmed_person", "person_id": beta["person_id"], "display_name": "Person Beta"},
    ]
    one = harness.get(f"/v1/people/{alpha['person_id']}")
    assert one.json() == listed.json()["people"][0]
    for response in (listed, one, harness.get("/v1/search", q="。", include_person="true")):
        assert PRIVATE_NOTE not in response.text and "fixture" not in response.text
        assert "attributes" not in response.text and "linked_at" not in response.text

    admin_view = _admin(harness, "GET", f"/people/{alpha['person_id']}").json()
    assert admin_view["attributes"]["note"] == PRIVATE_NOTE and admin_view["link_count"] == 2
    assert {(link["recording_id"], link["label"]) for link in admin_view["links"]} == {(first, "A"), (second, "B")}


def test_equal_names_and_equal_chunk_hints_never_create_a_link(harness: Harness) -> None:
    first, second = _process(harness, [121, 122])
    alpha = _create(harness, "Person Alpha")
    assert _link(harness, first, "A", alpha["person_id"]).status_code == 200
    # Same slot name as the person, in another recording: still not that person.
    renamed = _admin(harness, "PUT", f"/recordings/{second}/speakers/A", json={"display_name": "Person Alpha"})
    assert renamed.status_code == 200
    # Same chunk-local provider ordinal as the linked segment, in another recording: still not that person.
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        for recording_id in (first, second):
            segment_id, chunk_id = conn.execute(
                "SELECT id, chunk_id FROM segments WHERE recording_id = ? AND speaker_label = 'A'", (recording_id,)
            ).fetchone()
            conn.execute(
                "INSERT INTO segment_chunk_speakers (segment_id, recording_id, chunk_id, ordinal, source) "
                "VALUES (?, ?, ?, 1, 'openai_diarized_json')",
                (segment_id, recording_id, chunk_id),
            )
        conn.commit()
    finally:
        conn.close()

    assert (second, "A", None) in _persons_by_label(harness)
    only_alpha = harness.search("。", person_id=alpha["person_id"])["results"]
    assert [(r["citation"]["recording_id"], r["speaker"]["label"]) for r in only_alpha] == [(first, "A")]
    assert harness.search("。", speaker_name="Person Alpha")["results"][0]["citation"]["recording_id"] == second
    assert _rows(harness, "SELECT recording_id, label FROM recording_speaker_people") == [(first, "A")]


def test_link_requires_the_exact_slot_of_this_recording_and_a_current_expectation(harness: Harness) -> None:
    first, second = _process(harness, [131, 132])
    alpha = _create(harness, "Person Alpha")
    beta = _create(harness, "Person Beta")
    pid = alpha["person_id"]

    def code(response: Any) -> tuple[int, str]:
        return response.status_code, response.json()["detail"]["code"]

    # Another recording's slot id, another label's slot id, an unknown slot, person or recording.
    assert code(_link(harness, first, "A", pid, speaker_id=_speaker_id(harness, second, "A"))) == (
        409, "speaker_slot_mismatch")
    assert code(_link(harness, first, "A", pid, speaker_id=_speaker_id(harness, first, "B"))) == (
        409, "speaker_slot_mismatch")
    assert code(_link(harness, first, "C", pid, speaker_id="spk_" + "0" * 32)) == (404, "speaker_not_found")
    assert code(_link(harness, first, "A", "per_" + "0" * 32)) == (404, "person_not_found")
    assert code(_link(harness, "rec_" + "0" * 32, "A", pid, speaker_id="spk_" + "0" * 32)) == (
        404, "recording_not_found")
    # A stale expectation (claims a link that does not exist) is refused.
    assert code(_link(harness, first, "A", pid, expected=beta["person_id"])) == (409, "person_link_conflict")
    assert _rows(harness, "SELECT COUNT(*) FROM recording_speaker_people") == [(0,)]

    assert _link(harness, first, "A", pid).json()["changed"] is True
    assert _link(harness, first, "A", pid).json()["changed"] is False  # replay
    assert code(_link(harness, first, "B", pid)) == (409, "person_already_linked_in_recording")
    # A concurrent editor that still believes the slot is unlinked loses instead of overwriting.
    assert code(_link(harness, first, "A", beta["person_id"], expected=None)) == (409, "person_link_conflict")

    # Malformed ids and extra fields are 422; read and ingest tokens cannot link.
    bad = {"person_id": pid, "speaker_id": _speaker_id(harness, first, "B"), "expected_person_id": None}
    for change in ({"person_id": "Person Alpha"}, {"speaker_id": "spk_x"}, {"auto": True}):
        response = _admin(harness, "PUT", f"/recordings/{first}/speakers/B/person", json={**bad, **change})
        assert response.status_code == 422
    missing_expectation = {k: v for k, v in bad.items() if k != "expected_person_id"}
    assert _admin(harness, "PUT", f"/recordings/{first}/speakers/B/person", json=missing_expectation).status_code == 422
    for scope in ("read", "ingest"):
        response = harness.client.put(f"/v1/admin/recordings/{first}/speakers/B/person", headers=harness.auth(scope),
                                      json=bad)
        assert response.status_code == 403
        assert harness.client.post("/v1/admin/people", headers=harness.auth(scope),
                                   json={"display_name": "X"}).status_code == 403
    assert harness.get("/v1/people", scope="ingest").status_code == 403
    assert _rows(harness, "SELECT recording_id, label, person_id FROM recording_speaker_people") == [(first, "A", pid)]


def test_correction_and_unlink_take_effect_in_reads_at_once(harness: Harness) -> None:
    (rid,) = _process(harness, [141])
    alpha = _create(harness, "Person Alpha")
    beta = _create(harness, "Person Beta")
    assert _link(harness, rid, "A", alpha["person_id"]).status_code == 200

    corrected = _link(harness, rid, "A", beta["person_id"], expected=alpha["person_id"])
    assert corrected.status_code == 200 and corrected.json()["confirmed_person"]["person_id"] == beta["person_id"]
    assert harness.search("。", person_id=alpha["person_id"])["results"] == []
    assert (rid, "A", beta["person_id"]) in _persons_by_label(harness)

    stale = _unlink(harness, rid, "A", alpha["person_id"])
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "person_link_conflict"
    removed = _unlink(harness, rid, "A", beta["person_id"])
    assert removed.status_code == 200 and removed.json()["changed"] is True
    assert removed.json()["confirmed_person"] is None
    assert _unlink(harness, rid, "A", beta["person_id"]).json()["changed"] is False
    assert _persons_by_label(harness) == [(rid, "A", None), (rid, "B", None)]
    # Both people remain in the registry; only the link changed.
    assert len(harness.get("/v1/people").json()["people"]) == 2


def test_registry_validates_bounded_text_and_refuses_duplicates_and_stale_updates(harness: Harness) -> None:
    for body in (
        {"display_name": " ​ "},
        {"display_name": "x" * 65},
        {"display_name": "A", "attributes": {"Bad Key": "v"}},
        {"display_name": "A", "attributes": {"note": " "}},
        {"display_name": "A", "attributes": {"note": "v" * 201}},
        {"display_name": "A", "attributes": {f"k{i}": "v" for i in range(9)}},
        {"display_name": "A", "attributes": {"note": 1}},
        {"display_name": "A", "voiceprint": "x"},
    ):
        assert _admin(harness, "POST", "/people", json=body).status_code == 422, body
    assert _rows(harness, "SELECT COUNT(*) FROM people") == [(0,)]

    alpha = _create(harness, "Ｐｅｒｓｏｎ Alpha")
    # NFKC + casefold: the same name typed differently is a duplicate, not a second person.
    duplicate = _admin(harness, "POST", "/people", json={"display_name": "person alpha"})
    assert duplicate.status_code == 409 and duplicate.json()["detail"]["code"] == "person_name_taken"
    assert alpha["person_id"] in duplicate.json()["detail"]["message"]
    beta = _create(harness, "Person Beta")

    path = f"/people/{alpha['person_id']}"
    taken = _admin(harness, "PATCH", path, json={"expected_revision": 1, "display_name": "PERSON BETA"})
    assert taken.status_code == 409 and taken.json()["detail"]["code"] == "person_name_taken"
    renamed = _admin(harness, "PATCH", path, json={"expected_revision": 1, "display_name": "Person Gamma",
                                                   "attributes": {"note": PRIVATE_NOTE}})
    assert renamed.status_code == 200 and renamed.json()["revision"] == 2 and renamed.json()["changed"] is True
    stale = _admin(harness, "PATCH", path, json={"expected_revision": 1, "display_name": "Person Delta"})
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "revision_conflict"
    same = _admin(harness, "PATCH", path, json={"expected_revision": 2, "display_name": "Person Gamma"})
    assert same.json()["changed"] is False and same.json()["revision"] == 2
    assert _admin(harness, "PATCH", path, json={"expected_revision": 2, "display_name": None}).status_code == 422
    cleared = _admin(harness, "PATCH", path, json={"expected_revision": 2, "attributes": None})
    assert cleared.json()["attributes"] == {} and cleared.json()["display_name"] == "Person Gamma"
    assert harness.get(f"/v1/people/{alpha['person_id']}").json()["display_name"] == "Person Gamma"
    assert _rows(harness, "SELECT attributes_json FROM people WHERE person_id = ?", alpha["person_id"]) == [(None,)]
    assert harness.get(f"/v1/people/{beta['person_id']}").json()["display_name"] == "Person Beta"


def test_database_guards_hold_without_the_api(harness: Harness) -> None:
    """Backstops for concurrent or out-of-band writers: unique names, exact slots, immutable links."""
    (rid,) = _process(harness, [151])
    alpha = _create(harness, "Person Alpha")
    _link(harness, rid, "A", alpha["person_id"])
    conn = sqlite3.connect(harness.settings.db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO people (person_id, display_name, display_name_norm, revision, created_at_ms, updated_at_ms)"
                " VALUES (?, 'Person Alpha', 'person alpha', 1, 0, 0)", ("per_" + "1" * 32,),
            )
        with pytest.raises(sqlite3.IntegrityError, match="speaker slot"):
            conn.execute(
                "INSERT INTO recording_speaker_people (recording_id, label, speaker_id, person_id, linked_at_ms) "
                "VALUES (?, 'B', ?, ?, 0)", (rid, "spk_" + "2" * 32, alpha["person_id"]),
            )
        with pytest.raises(sqlite3.IntegrityError, match="never updated"):
            conn.execute("UPDATE recording_speaker_people SET label = 'B'")
        with pytest.raises(sqlite3.IntegrityError, match="revision"):
            conn.execute("UPDATE people SET display_name = 'X'")
        with pytest.raises(sqlite3.IntegrityError):  # a linked person cannot vanish under its links
            conn.execute("DELETE FROM people")
    finally:
        conn.rollback()
        conn.close()
    assert _rows(harness, "SELECT COUNT(*) FROM recording_speaker_people") == [(1,)]


def test_deleting_a_person_removes_its_links_and_later_reads_say_not_found(harness: Harness) -> None:
    first, second = _process(harness, [161, 162])
    alpha = _create(harness, "Person Alpha", {"note": PRIVATE_NOTE})
    beta = _create(harness, "Person Beta")
    _admin(harness, "PUT", f"/recordings/{first}/speakers/A", json={"display_name": "Slot Name"})
    _link(harness, first, "A", alpha["person_id"])
    _link(harness, second, "A", alpha["person_id"])
    _link(harness, second, "B", beta["person_id"])
    path = f"/people/{alpha['person_id']}"

    stale = _admin(harness, "DELETE", path, params={"expected_revision": 2})
    assert stale.status_code == 409 and _rows(harness, "SELECT COUNT(*) FROM people") == [(2,)]
    deleted = _admin(harness, "DELETE", path, params={"expected_revision": 1})
    assert deleted.status_code == 200 and deleted.json()["links_removed"] == 2

    assert harness.get(f"/v1/people/{alpha['person_id']}").status_code == 404
    gone = harness.get("/v1/search", q="。", person_id=alpha["person_id"])
    assert gone.status_code == 404 and gone.json()["detail"]["code"] == "person_not_found"
    assert _admin(harness, "GET", path).status_code == 404
    assert _admin(harness, "DELETE", path, params={"expected_revision": 1}).status_code == 404
    assert _persons_by_label(harness) == sorted([
        (first, "A", None), (first, "B", None), (second, "A", None), (second, "B", beta["person_id"]),
    ])
    assert PRIVATE_NOTE not in str(_rows(harness, "SELECT * FROM people"))
    # Slots, their own names and other people are untouched.
    assert _rows(harness, "SELECT display_name FROM recording_speakers WHERE recording_id = ? AND label = 'A'",
                 first) == [("Slot Name",)]
    assert _rows(harness, "SELECT COUNT(*) FROM recording_speakers") == [(4,)]


def test_transcript_erasure_removes_links_keeps_the_person_and_stale_previews_fail(harness: Harness) -> None:
    target, other = _process(harness, [171, 172])
    alpha = _create(harness, "Person Alpha")
    _link(harness, other, "A", alpha["person_id"])
    token = erasure_token(harness, target)
    _link(harness, target, "A", alpha["person_id"])  # a link made after the preview makes it stale
    stale = confirm_erasure(harness, target, token)
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "stale_preview"
    assert _rows(harness, "SELECT COUNT(*) FROM recording_speaker_people WHERE recording_id = ?", target) == [(1,)]

    erased = confirm_erasure(harness, target, erasure_token(harness, target))
    assert erased.status_code == 200, erased.text
    assert _rows(harness, "SELECT recording_id FROM recording_speaker_people") == [(other,)]
    assert harness.get(f"/v1/people/{alpha['person_id']}").status_code == 200
    only_alpha = harness.search("。", person_id=alpha["person_id"])["results"]
    assert [r["citation"]["recording_id"] for r in only_alpha] == [other]
    # The erased recording has no slot left to link.
    relink = _link(harness, target, "A", alpha["person_id"], speaker_id="spk_" + "3" * 32)
    assert relink.status_code == 404 and relink.json()["detail"]["code"] == "speaker_not_found"


def test_segment_erasure_removes_only_the_link_of_the_removed_slot(harness: Harness) -> None:
    (rid,) = _process(harness, [181])
    alpha = _create(harness, "Person Alpha")
    beta = _create(harness, "Person Beta")
    _link(harness, rid, "A", alpha["person_id"])
    _link(harness, rid, "B", beta["person_id"])
    segment_b = next(
        s["citation"]["segment_id"] for s in harness.get(f"/v1/recordings/{rid}/segments").json()["segments"]
        if s["speaker"]["label"] == "B"
    )
    erase_segment(harness, rid, segment_b)
    assert _rows(harness, "SELECT label, person_id FROM recording_speaker_people") == [("A", alpha["person_id"])]
    assert harness.search("。", person_id=beta["person_id"])["results"] == []
    assert len(harness.search("。", person_id=alpha["person_id"])["results"]) == 1


def test_version_16_archive_upgrades_without_changing_rows_or_views(harness: Harness) -> None:
    (rid,) = _process(harness, [191])
    views = {"recording": harness.get(f"/v1/recordings/{rid}").json(), "search": harness.search("。")}
    for worker in harness.workers:
        worker.close()
    harness.workers.clear()
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        drop_schema_17_objects(conn)
        conn.execute("UPDATE schema_meta SET version = 16")
        conn.commit()
        tables = ("segments", "recording_speakers", "task_candidates", "transcript_mutations")
        before = {t: conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall() for t in tables}
    finally:
        conn.close()

    init_db(harness.settings.db_path)

    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 17
        assert conn.execute("SELECT COUNT(*) FROM people").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM recording_speaker_people").fetchone()[0] == 0
        for table, rows in before.items():
            assert conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall() == rows
    finally:
        conn.close()
    assert {"recording": harness.get(f"/v1/recordings/{rid}").json(), "search": harness.search("。")} == views
    init_db(harness.settings.db_path)  # idempotent reopen


def test_mcp_lists_people_and_searches_by_person_with_id_and_name_only(harness: Harness) -> None:
    import json

    (rid,) = _process(harness, [201])
    alpha = _create(harness, "Person Alpha", {"note": PRIVATE_NOTE})
    _link(harness, rid, "B", alpha["person_id"])
    server = McpServer(harness.client, harness.tokens["read"])

    def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": name, "arguments": arguments}})["result"]
        assert result["isError"] is False, result
        return json.loads(result["content"][0]["text"])

    listed = call("list_confirmed_people", {})
    assert listed["people"] == [{"kind": "confirmed_person", "person_id": alpha["person_id"],
                                 "display_name": "Person Alpha"}]
    found = call("search_confirmed_person", {"query": "。", "person_id": alpha["person_id"]})
    assert [r["speaker"]["label"] for r in found["results"]] == ["B"]
    assert found["results"][0]["confirmed_person"]["person_id"] == alpha["person_id"]
    default = call("search_transcripts", {"query": "。"})
    assert len(default["results"]) == 2 and all("confirmed_person" not in r for r in default["results"])
    opted = call("search_transcripts", {"query": "。", "include_person": True})
    assert sorted(bool(r["confirmed_person"]) for r in opted["results"]) == [False, True]
    assert PRIVATE_NOTE not in json.dumps([listed, found, opted])

    # Malformed and unknown ids are tool errors, never a silent unfiltered search.
    for person_id in ("Person Alpha", None):
        result = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "search_confirmed_person", "arguments": {"query": "。", "person_id": person_id}}})["result"]
        assert result["isError"] is True
    unknown = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
        "name": "search_confirmed_person", "arguments": {"query": "。", "person_id": "per_" + "0" * 32}}})["result"]
    assert unknown["isError"] is True and "person_not_found" in unknown["content"][0]["text"]
