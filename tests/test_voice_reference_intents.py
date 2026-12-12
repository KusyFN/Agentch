"""Issue #66 slice: admin-granted, revocable voice reference intents (schema 18).

All data is synthetic (generated tones, the fake provider, placeholder names). Nothing reads audio, extracts or
stores a vector, or links or names a speaker: an intent is authorization metadata for one exact span only.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from typing import Any

import pytest
from conftest import Harness, drop_schema_18_objects, synth_samples, texts_script, wav_bytes
from test_segment_erasure import _erase as erase_segment
from test_speakers_and_tasks import SequenceDiarizer
from test_transcript_erasure import _confirm as confirm_erasure
from test_transcript_erasure import _token as erasure_token

from agentch import voice_reference_intents as intents
from agentch.config import ConfigError, Settings
from agentch.db import SCHEMA_VERSION, init_db
from agentch.providers import FakeTranscriptionProvider
from agentch.voice_embedding import MIN_SPAN_MS
from agentch.wav_span import MAX_SPAN_MS

BASE = "/v1/admin/voice-reference-intents"
TEXTS = ["一つ目の発言です。", "二つ目の発言です。"]
# 17 s: two loud 6 s regions separated by 3 s of silence -> two segments of about 6 s (labels A and B).
LONG_PARTS = [(1000, 0.0), (6000, 0.3), (3000, 0.0), (6000, 0.3), (1000, 0.0)]
SPAN_CS = 400  # 4 s, inside the extractor's 3..15 s


# --- helpers -----------------------------------------------------------------------------------------------------


def _enable(harness: Harness) -> None:
    harness.client.app.state.settings = dataclasses.replace(harness.settings, voice_reference_intents_enabled=True)


def _disable(harness: Harness) -> None:
    harness.client.app.state.settings = dataclasses.replace(harness.settings, voice_reference_intents_enabled=False)


def _process(harness: Harness, seeds: list[int]) -> list[str]:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(
        FakeTranscriptionProvider(script=texts_script(texts)), diarizer=SequenceDiarizer(["c1", "c2"])
    )
    ids = []
    for seed in seeds:
        recording_id = harness.upload_ok(wav_bytes(synth_samples(LONG_PARTS, seed)),
                                         recorded_at="2026-11-30T10:00:00+09:00")
        texts[recording_id] = list(TEXTS)
        ids.append(recording_id)
    harness.drain(worker)
    return ids


def _admin(harness: Harness, method: str, path: str, scope: str = "admin", **kwargs: Any) -> Any:
    return harness.client.request(method, path, headers=harness.auth(scope), **kwargs)


def _rows(harness: Harness, sql: str, *params: object) -> list[tuple]:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _execute(harness: Harness, sql: str, *params: object) -> None:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        conn.execute(sql, params)
        conn.commit()
    finally:
        conn.close()


def _create_person(harness: Harness, name: str) -> dict[str, Any]:
    response = _admin(harness, "POST", "/v1/admin/people", json={"display_name": name})
    assert response.status_code == 201, response.text
    return response.json()


def _speaker_id(harness: Harness, rid: str, label: str) -> str:
    return _rows(harness, "SELECT speaker_id FROM recording_speakers WHERE recording_id = ? AND label = ?",
                 rid, label)[0][0]


def _link(harness: Harness, rid: str, label: str, person_id: str, expected: str | None = None) -> None:
    response = _admin(harness, "PUT", f"/v1/admin/recordings/{rid}/speakers/{label}/person", json={
        "person_id": person_id, "speaker_id": _speaker_id(harness, rid, label), "expected_person_id": expected})
    assert response.status_code == 200, response.text


def _unlink(harness: Harness, rid: str, label: str, expected: str) -> None:
    response = _admin(harness, "DELETE", f"/v1/admin/recordings/{rid}/speakers/{label}/person",
                      params={"speaker_id": _speaker_id(harness, rid, label), "expected_person_id": expected})
    assert response.status_code == 200, response.text


def _segment(harness: Harness, rid: str, label: str) -> tuple[int, int, int]:
    """(segment id, start_ms, end_ms) of the recording's segment with this label."""
    return _rows(harness, "SELECT id, start_ms, end_ms FROM segments WHERE recording_id = ? AND speaker_label = ?",
                 rid, label)[0]


def _body(harness: Harness, rid: str, label: str, person: dict[str, Any], *, offset_cs: int = 10,
          length_cs: int = SPAN_CS, **overrides: Any) -> dict[str, Any]:
    segment_id, start_ms, end_ms = _segment(harness, rid, label)
    assert end_ms - start_ms >= 5_000, "the fixture segment must hold a 4 s span with margin"
    start_cs = -(-start_ms // 10) + offset_cs  # first whole centisecond inside the segment, plus the offset
    body = {
        "person_id": person["person_id"], "expected_person_revision": person["revision"], "recording_id": rid,
        "label": label, "speaker_id": _speaker_id(harness, rid, label), "segment_id": segment_id,
        "expected_segment_revision_version": 0, "start_cs": start_cs, "end_cs": start_cs + length_cs,
    }
    body.update(overrides)
    return body


def _preflight(harness: Harness, body: dict[str, Any]) -> dict[str, Any]:
    response = _admin(harness, "POST", f"{BASE}/preflight", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _grant_body(body: dict[str, Any], token: str) -> dict[str, Any]:
    return {**body, "preflight_token": token, "confirm_single_speaker": True, "confirm_consent": True}


def _grant(harness: Harness, body: dict[str, Any]) -> dict[str, Any]:
    preflight = _preflight(harness, body)
    assert preflight["eligible"] is True, preflight
    response = _admin(harness, "POST", BASE, json=_grant_body(body, preflight["preflight_token"]))
    assert response.status_code == 201, response.text
    return response.json()


def _get(harness: Harness, intent_id: str) -> dict[str, Any]:
    response = _admin(harness, "GET", f"{BASE}/{intent_id}")
    assert response.status_code == 200, response.text
    return response.json()


def _revoke(harness: Harness, intent_id: str) -> Any:
    return _admin(harness, "POST", f"{BASE}/{intent_id}/revoke", json={"intent_id": intent_id, "confirm": True})


def _state(harness: Harness) -> dict[str, list[tuple]]:
    tables = ("voice_reference_intents", "transcript_mutations", "people", "recording_speaker_people", "segments",
              "segment_revisions", "recording_speakers", "audio_files", "recordings")
    return {t: _rows(harness, f"SELECT * FROM {t} ORDER BY rowid") for t in tables}


@pytest.fixture
def linked(harness: Harness) -> tuple[str, dict[str, Any]]:
    """One processed recording whose slot A is linked to Person Alpha; the feature is enabled."""
    _enable(harness)
    (rid,) = _process(harness, [301])
    person = _create_person(harness, "Person Alpha")
    _link(harness, rid, "A", person["person_id"])
    return rid, person


# --- default off, authorization and request shape ----------------------------------------------------------------


def test_disabled_by_default_refuses_preflight_and_grant_and_writes_nothing(harness: Harness) -> None:
    assert harness.settings.voice_reference_intents_enabled is False
    (rid,) = _process(harness, [311])
    person = _create_person(harness, "Person Alpha")
    _link(harness, rid, "A", person["person_id"])
    body = _body(harness, rid, "A", person)
    before = _state(harness)

    preflight = _admin(harness, "POST", f"{BASE}/preflight", json=body)
    grant = _admin(harness, "POST", BASE, json=_grant_body(body, "vrp_" + "0" * 64))
    for response in (preflight, grant):
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "voice_reference_intents_disabled"
    assert _state(harness) == before
    assert _admin(harness, "GET", BASE).json() == {"intents": [], "next_offset": None}


def test_setting_defaults_to_false_and_rejects_non_booleans(tmp_path: Any) -> None:
    assert Settings.from_env({"AGENTCH_DATA_DIR": str(tmp_path)}).voice_reference_intents_enabled is False
    enabled = Settings.from_env({"AGENTCH_DATA_DIR": str(tmp_path), "AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED": "true"})
    assert enabled.voice_reference_intents_enabled is True
    with pytest.raises(ConfigError):
        Settings.from_env({"AGENTCH_DATA_DIR": str(tmp_path), "AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED": "maybe"})


def test_only_admin_tokens_reach_any_route(harness: Harness, linked: tuple[str, dict[str, Any]]) -> None:
    rid, person = linked
    body = _body(harness, rid, "A", person)
    intent_id = "vri_" + "0" * 32
    calls = [("POST", f"{BASE}/preflight", {"json": body}),
             ("POST", BASE, {"json": _grant_body(body, "vrp_" + "0" * 64)}),
             ("GET", BASE, {}), ("GET", f"{BASE}/{intent_id}", {}),
             ("POST", f"{BASE}/{intent_id}/revoke", {"json": {"intent_id": intent_id, "confirm": True}})]
    before = _state(harness)
    for method, path, kwargs in calls:
        for scope in ("read", "ingest"):
            response = _admin(harness, method, path, scope=scope, **kwargs)
            assert response.status_code == 403, (method, path, scope)
        assert harness.client.request(method, path, **kwargs).status_code == 401
    assert _state(harness) == before


def test_grant_needs_explicit_json_true_confirmations_and_strict_integers(
    harness: Harness, linked: tuple[str, dict[str, Any]],
) -> None:
    rid, person = linked
    body = _body(harness, rid, "A", person)
    token = _preflight(harness, body)["preflight_token"]
    for change in ({"confirm_consent": False}, {"confirm_consent": "true"}, {"confirm_single_speaker": 1},
                   {"start_cs": float(body["start_cs"])}, {"start_cs": str(body["start_cs"])}, {"unexpected": 1}):
        response = _admin(harness, "POST", BASE, json={**_grant_body(body, token), **change})
        assert response.status_code == 422, change
    for missing in ("confirm_consent", "confirm_single_speaker", "expected_person_revision",
                    "expected_segment_revision_version", "speaker_id"):
        payload = _grant_body(body, token)
        del payload[missing]
        assert _admin(harness, "POST", BASE, json=payload).status_code == 422, missing
    assert _rows(harness, "SELECT COUNT(*) FROM voice_reference_intents") == [(0,)]


def test_span_bounds_match_the_extractor_and_use_whole_samples() -> None:
    assert intents.MIN_SPAN_CS * 10 == MIN_SPAN_MS == 3_000
    assert intents.MAX_SPAN_CS * 10 == MAX_SPAN_MS == 15_000
    assert (intents.MIN_SPAN_CS, intents.MAX_SPAN_CS) == (300, 1500)  # repeated literally in the schema CHECK
    assert intents.span_view(123, 523) == {"start_cs": 123, "end_cs": 523, "start_ms": 1230, "end_ms": 5230,
                                           "start_sample": 19_680, "end_sample": 83_680, "sample_rate": 16_000}


# --- preflight, grant and replay ---------------------------------------------------------------------------------


def test_preflight_is_read_only_and_grant_stores_the_exact_span(
    harness: Harness, linked: tuple[str, dict[str, Any]],
) -> None:
    rid, person = linked
    body = _body(harness, rid, "A", person)
    read_views = {"people": harness.get("/v1/people").json(), "recording": harness.get(f"/v1/recordings/{rid}").json(),
                  "search": harness.search("発言")}
    before = _state(harness)
    first = _preflight(harness, body)
    second = _preflight(harness, body)
    assert _state(harness) == before  # no side effects, not even the mutation counter
    assert first == second and first["eligible"] is True and first["blockers"] == []
    assert first["preflight_token"].startswith("vrp_") and first["span"]["start_sample"] == body["start_cs"] * 160

    granted = _admin(harness, "POST", BASE, json=_grant_body(body, first["preflight_token"]))
    assert granted.status_code == 201, granted.text
    intent = granted.json()
    assert intent["changed"] is True and intent["state"] == "active" and intent["ended_reason"] is None
    assert (intent["span"]["start_cs"], intent["span"]["end_cs"]) == (body["start_cs"], body["end_cs"])
    assert (intent["person_id"], intent["segment_id"], intent["speaker_id"]) == (
        person["person_id"], body["segment_id"], body["speaker_id"])
    check = _get(harness, intent["intent_id"])["check"]
    assert check["usable"] is True and check["blockers"] == [] and check["bound_facts_unchanged"] is True

    # Replaying the same grant is idempotent: same intent, 200, nothing new.
    replay = _admin(harness, "POST", BASE, json=_grant_body(body, first["preflight_token"]))
    assert replay.status_code == 200 and replay.json()["intent_id"] == intent["intent_id"]
    assert replay.json()["changed"] is False
    assert _rows(harness, "SELECT COUNT(*) FROM voice_reference_intents") == [(1,)]
    # The same token with any other field is refused, never stored as a second grant.
    other = _admin(harness, "POST", BASE, json=_grant_body({**body, "end_cs": body["end_cs"] - 1},
                                                           first["preflight_token"]))
    assert other.status_code == 409 and other.json()["detail"]["code"] == "preflight_token_mismatch"

    # Read scope and the read views (also used by MCP) never show intents; nothing else changed for them.
    after_views = {"people": harness.get("/v1/people").json(),
                   "recording": harness.get(f"/v1/recordings/{rid}").json(), "search": harness.search("発言")}
    assert after_views == read_views and "vri_" not in json.dumps(after_views)
    # No audio, text, names or vectors are stored with the intent.
    columns = {r[1] for r in _rows(harness, "PRAGMA table_info(voice_reference_intents)")}
    assert not columns & {"text", "display_name", "attributes_json", "vector", "embedding", "relative_path"}


def test_one_active_intent_per_segment_and_other_spans_are_independent(
    harness: Harness, linked: tuple[str, dict[str, Any]],
) -> None:
    rid, person = linked
    _grant(harness, _body(harness, rid, "A", person))
    other_span = _preflight(harness, _body(harness, rid, "A", person, offset_cs=50))
    assert other_span["eligible"] is False and other_span["blockers"] == ["segment_has_active_intent"]


@pytest.mark.parametrize(
    ("change", "blockers"),
    [
        ({"expected_person_revision": 2}, ["person_revision_mismatch"]),
        ({"speaker_id": "spk_" + "0" * 32}, ["speaker_slot_mismatch", "slot_not_linked_to_person"]),
        ({"expected_segment_revision_version": 1}, ["segment_revision_mismatch"]),
        ({"length_cs": intents.MIN_SPAN_CS - 1}, ["span_length_out_of_bounds"]),
    ],
)
def test_preflight_blocks_stale_or_out_of_bounds_requests(
    harness: Harness, linked: tuple[str, dict[str, Any]], change: dict[str, Any], blockers: list[str],
) -> None:
    rid, person = linked
    overrides = dict(change)
    length_cs = overrides.pop("length_cs", SPAN_CS)
    result = _preflight(harness, _body(harness, rid, "A", person, length_cs=length_cs, **overrides))
    assert (result["eligible"], result["blockers"], result["preflight_token"]) == (False, blockers, None)


def test_preflight_blocks_spans_that_leave_the_segment(harness: Harness, linked: tuple[str, dict[str, Any]]) -> None:
    rid, person = linked
    _, start_ms, end_ms = _segment(harness, rid, "A")
    late_start = end_ms // 10 - 100  # 1 s before the segment end; the 4 s span runs 3 s past it
    late = _preflight(harness, _body(harness, rid, "A", person, start_cs=late_start, end_cs=late_start + SPAN_CS))
    assert "span_not_in_segment" in late["blockers"] and late["eligible"] is False
    early_start = start_ms // 10 - 1  # 10 ms before the segment start (rounding down never lands inside)
    early = _preflight(harness, _body(harness, rid, "A", person, start_cs=early_start,
                                      end_cs=early_start + SPAN_CS))
    assert "span_not_in_segment" in early["blockers"]
    # One centisecond inside each boundary is accepted.
    first = -(-start_ms // 10)
    assert _preflight(harness, _body(harness, rid, "A", person, start_cs=first, end_cs=first + SPAN_CS))["eligible"]
    last = end_ms // 10
    assert _preflight(harness, _body(harness, rid, "A", person, start_cs=last - SPAN_CS, end_cs=last))["eligible"]


def test_preflight_blocks_spans_longer_than_the_extractor_or_the_segment(
    harness: Harness, linked: tuple[str, dict[str, Any]],
) -> None:
    rid, person = linked
    too_long = _preflight(harness, _body(harness, rid, "A", person, length_cs=intents.MAX_SPAN_CS + 1))
    assert {"span_length_out_of_bounds", "span_not_in_segment"} <= set(too_long["blockers"])
    # Exactly the extractor bounds pass the length check.
    shortest = _preflight(harness, _body(harness, rid, "A", person, length_cs=intents.MIN_SPAN_CS))
    assert shortest["eligible"] is True


def test_preflight_blocks_unlinked_slots_wrong_speakers_and_unknown_speakers(
    harness: Harness, linked: tuple[str, dict[str, Any]],
) -> None:
    rid, person = linked
    unlinked = _preflight(harness, _body(harness, rid, "B", person))
    assert unlinked["blockers"] == ["slot_not_linked_to_person"]
    # Slot A's identity with segment B's span: the segment was not spoken by slot A.
    segment_b = _segment(harness, rid, "B")[0]
    wrong = {**_body(harness, rid, "B", person), "label": "A", "speaker_id": _speaker_id(harness, rid, "A")}
    assert wrong["segment_id"] == segment_b
    assert _preflight(harness, wrong)["blockers"] == ["segment_speaker_mismatch"]
    # Another person linked elsewhere does not make this slot theirs.
    beta = _create_person(harness, "Person Beta")
    assert _preflight(harness, _body(harness, rid, "A", beta))["blockers"] == ["slot_not_linked_to_person"]
    # A segment whose speaker was cleared is unknown, never assumed.
    body = _body(harness, rid, "A", person)
    response = _admin(harness, "PUT", f"/v1/admin/recordings/{rid}/segments/{body['segment_id']}/speaker",
                      json={"label": None})
    assert response.status_code == 200
    assert _preflight(harness, body)["blockers"] == ["segment_speaker_unknown"]


def test_preflight_blocks_overlapping_segments(harness: Harness, linked: tuple[str, dict[str, Any]]) -> None:
    rid, person = linked
    body = _body(harness, rid, "A", person)
    segment_id, start_ms, end_ms = _segment(harness, rid, "A")
    chunk_id = _rows(harness, "SELECT chunk_id FROM segments WHERE id = ?", segment_id)[0][0]
    _execute(harness, """INSERT INTO segments (recording_id, chunk_id, start_ms, end_ms, speaker_label, text, text_norm)
                         VALUES (?, ?, ?, ?, NULL, 'x', 'x')""", rid, chunk_id, end_ms - 1, end_ms + 500)
    assert _preflight(harness, body)["blockers"] == ["segment_overlap"]


def test_unknown_entities_are_404_and_blocked_grants_write_nothing(
    harness: Harness, linked: tuple[str, dict[str, Any]],
) -> None:
    rid, person = linked
    body = _body(harness, rid, "A", person)
    for change, code in (({"person_id": "per_" + "0" * 32}, "person_not_found"),
                         ({"recording_id": "rec_" + "0" * 32}, "recording_not_found"),
                         ({"segment_id": 999_999}, "segment_not_found"),
                         ({"label": "Z"}, "speaker_not_found")):
        response = _admin(harness, "POST", f"{BASE}/preflight", json={**body, **change})
        assert response.status_code == 404 and response.json()["detail"]["code"] == code, change
    before = _state(harness)
    blocked = _admin(harness, "POST", BASE, json=_grant_body({**body, "expected_person_revision": 2},
                                                             "vrp_" + "0" * 64))
    assert blocked.status_code == 409
    assert blocked.json()["detail"] == {"code": "preflight_blocked", "message": blocked.json()["detail"]["message"],
                                        "blockers": ["person_revision_mismatch"]}
    assert _state(harness) == before


def test_expired_audio_blocks_preflight_and_shows_on_existing_intents_without_writes(
    harness: Harness, linked: tuple[str, dict[str, Any]],
) -> None:
    rid, person = linked
    body = _body(harness, rid, "A", person)
    intent = _grant(harness, body)
    harness.clock.advance(days=12)
    before = _state(harness)
    view = _get(harness, intent["intent_id"])
    assert view["state"] == "expired" and view["check"]["usable"] is False
    replay = _admin(harness, "POST", BASE, json=_grant_body(body, _rows(
        harness, "SELECT preflight_token FROM voice_reference_intents")[0][0]))
    assert replay.status_code == 409 and replay.json()["detail"]["code"] == "intent_expired"
    assert _state(harness) == before  # computed, not stored
    _revoke(harness, intent["intent_id"])
    assert "audio_expired" in _preflight(harness, body)["blockers"]


# --- stale requests, revocation and resurrection -----------------------------------------------------------------


def test_unlink_and_relink_to_the_same_person_makes_an_earlier_preflight_stale(
    harness: Harness, linked: tuple[str, dict[str, Any]],
) -> None:
    rid, person = linked
    body = _body(harness, rid, "A", person)
    old_token = _preflight(harness, body)["preflight_token"]
    _unlink(harness, rid, "A", person["person_id"])
    _link(harness, rid, "A", person["person_id"])  # same person, same frozen millisecond
    before = _state(harness)
    stale = _admin(harness, "POST", BASE, json=_grant_body(body, old_token))
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "stale_preflight"
    assert _state(harness) == before
    fresh = _preflight(harness, body)["preflight_token"]
    assert fresh != old_token
    assert _admin(harness, "POST", BASE, json=_grant_body(body, fresh)).status_code == 201


def test_rename_ends_the_intent_and_refuses_an_earlier_preflight(
    harness: Harness, linked: tuple[str, dict[str, Any]],
) -> None:
    rid, person = linked
    body = _body(harness, rid, "A", person)
    intent = _grant(harness, body)
    response = _admin(harness, "PATCH", f"/v1/admin/people/{person['person_id']}",
                      json={"expected_revision": 1, "display_name": "Someone Else"})
    assert response.status_code == 200
    ended = _get(harness, intent["intent_id"])
    assert (ended["state"], ended["ended_reason"], ended["check"]["usable"]) == ("ended", "person_changed", False)
    # The admin must look again and grant explicitly for the renamed person (revision 2).
    assert _preflight(harness, body)["blockers"] == ["person_revision_mismatch"]
    assert _preflight(harness, {**body, "expected_person_revision": 2})["eligible"] is True


def test_revoke_is_terminal_and_stale_replays_never_resurrect_the_grant(
    harness: Harness, linked: tuple[str, dict[str, Any]],
) -> None:
    rid, person = linked
    body = _body(harness, rid, "A", person)
    token = _preflight(harness, body)["preflight_token"]
    intent = _admin(harness, "POST", BASE, json=_grant_body(body, token)).json()

    revoked = _revoke(harness, intent["intent_id"])
    assert revoked.status_code == 200
    assert (revoked.json()["state"], revoked.json()["ended_reason"], revoked.json()["changed"]) == (
        "ended", "revoked", True)
    assert revoked.json()["revoked_at"] is not None
    again = _revoke(harness, intent["intent_id"])
    assert again.status_code == 200 and again.json()["changed"] is False
    assert _get(harness, intent["intent_id"])["check"]["usable"] is False

    before = _state(harness)
    replay = _admin(harness, "POST", BASE, json=_grant_body(body, token))
    assert replay.status_code == 409 and replay.json()["detail"]["code"] == "intent_revoked"
    assert _state(harness) == before

    # A new explicit grant needs a new preflight and creates a new intent; the old one stays revoked.
    new = _grant(harness, body)
    assert new["intent_id"] != intent["intent_id"]
    assert _get(harness, intent["intent_id"])["ended_reason"] == "revoked"


def test_revoke_requires_matching_body_and_stays_available_when_disabled(
    harness: Harness, linked: tuple[str, dict[str, Any]],
) -> None:
    rid, person = linked
    intent = _grant(harness, _body(harness, rid, "A", person))
    _disable(harness)
    other = "vri_" + "1" * 32
    mismatch = _admin(harness, "POST", f"{BASE}/{intent['intent_id']}/revoke", json={"intent_id": other, "confirm": True})
    assert mismatch.status_code == 422
    not_true = _admin(harness, "POST", f"{BASE}/{intent['intent_id']}/revoke",
                      json={"intent_id": intent["intent_id"], "confirm": "true"})
    assert not_true.status_code == 422
    assert _admin(harness, "POST", f"{BASE}/{other}/revoke", json={"intent_id": other, "confirm": True}).status_code == 404
    disabled = _get(harness, intent["intent_id"])
    assert disabled["state"] == "active"
    assert disabled["check"]["usable"] is False
    assert disabled["check"]["blockers"] == ["voice_reference_intents_disabled"]
    assert _revoke(harness, intent["intent_id"]).json()["ended_reason"] == "revoked"


# --- scoped invalidation -----------------------------------------------------------------------------------------


def _three_intents(harness: Harness) -> tuple[str, str, dict[str, Any], dict[str, Any], dict[str, str]]:
    """rec1: A -> Alpha, B -> Beta; rec2: A -> Alpha. Returns (rec1, rec2, alpha, beta, intent ids)."""
    _enable(harness)
    rec1, rec2 = _process(harness, [321, 322])
    alpha, beta = _create_person(harness, "Person Alpha"), _create_person(harness, "Person Beta")
    _link(harness, rec1, "A", alpha["person_id"])
    _link(harness, rec1, "B", beta["person_id"])
    _link(harness, rec2, "A", alpha["person_id"])
    ids = {
        "rec1_A": _grant(harness, _body(harness, rec1, "A", alpha))["intent_id"],
        "rec1_B": _grant(harness, _body(harness, rec1, "B", beta))["intent_id"],
        "rec2_A": _grant(harness, _body(harness, rec2, "A", alpha))["intent_id"],
    }
    return rec1, rec2, alpha, beta, ids


def _ended(harness: Harness) -> dict[str, str | None]:
    return {intent_id: reason for intent_id, reason in _rows(
        harness, "SELECT intent_id, ended_reason FROM voice_reference_intents")}


def test_unlink_ends_only_that_slots_intent_and_relink_does_not_revive_it(harness: Harness) -> None:
    rec1, _, alpha, _, ids = _three_intents(harness)
    _unlink(harness, rec1, "A", alpha["person_id"])
    _link(harness, rec1, "A", alpha["person_id"])
    ended = _ended(harness)
    assert ended == {ids["rec1_A"]: "link_removed", ids["rec1_B"]: None, ids["rec2_A"]: None}
    assert _get(harness, ids["rec1_A"])["check"]["usable"] is False
    assert _get(harness, ids["rec1_B"])["check"]["usable"] is True
    assert _get(harness, ids["rec2_A"])["check"]["usable"] is True


def test_correcting_the_link_to_another_person_ends_the_intent(harness: Harness) -> None:
    rec1, _, alpha, _, ids = _three_intents(harness)
    gamma = _create_person(harness, "Person Gamma")
    _link(harness, rec1, "A", gamma["person_id"], expected=alpha["person_id"])
    assert _ended(harness) == {ids["rec1_A"]: "link_removed", ids["rec1_B"]: None, ids["rec2_A"]: None}


def test_person_update_ends_only_that_persons_intents(harness: Harness) -> None:
    _, _, _, beta, ids = _three_intents(harness)
    response = _admin(harness, "PATCH", f"/v1/admin/people/{beta['person_id']}",
                      json={"expected_revision": 1, "attributes": {"team": "example"}})
    assert response.status_code == 200
    assert _ended(harness) == {ids["rec1_A"]: None, ids["rec1_B"]: "person_changed", ids["rec2_A"]: None}


def test_segment_correction_and_speaker_change_end_only_that_segments_intent(harness: Harness) -> None:
    rec1, rec2, _, _, ids = _three_intents(harness)
    segment_a = _segment(harness, rec1, "A")[0]
    response = _admin(harness, "POST", f"/v1/admin/recordings/{rec1}/segments/{segment_a}/corrections",
                      json={"text": "訂正した発言です。"})
    assert response.status_code in (200, 201), response.text
    segment_b2 = _segment(harness, rec2, "A")[0]
    response = _admin(harness, "PUT", f"/v1/admin/recordings/{rec2}/segments/{segment_b2}/speaker",
                      json={"label": "C"})
    assert response.status_code == 200
    assert _ended(harness) == {ids["rec1_A"]: "segment_revised", ids["rec1_B"]: None,
                               ids["rec2_A"]: "segment_speaker_changed"}


def test_audio_file_deletion_is_scoped_to_its_chunk_and_purge_to_its_recording(harness: Harness) -> None:
    rec1, rec2, _, _, ids = _three_intents(harness)
    chunk_file_a = _rows(harness, "SELECT chunk_audio_file_id FROM voice_reference_intents WHERE intent_id = ?",
                         ids["rec1_A"])[0][0]
    _execute(harness, "UPDATE audio_files SET deleted_at_ms = 1 WHERE id = ?", chunk_file_a)
    assert _ended(harness) == {ids["rec1_A"]: "audio_deleted", ids["rec1_B"]: None, ids["rec2_A"]: None}

    # The real retention purge ends what is left once the audio deadline passed.
    harness.clock.advance(days=12)
    response = _admin(harness, "POST", "/v1/admin/retention/purge")
    assert response.status_code == 200, response.text
    assert _ended(harness) == {ids["rec1_A"]: "audio_deleted", ids["rec1_B"]: "audio_deleted",
                               ids["rec2_A"]: "audio_deleted"}


def test_shortened_audio_expiry_ends_that_recordings_intents(harness: Harness) -> None:
    rec1, _, _, _, ids = _three_intents(harness)
    _execute(harness, "UPDATE recordings SET audio_expires_at_ms = audio_expires_at_ms - 1 WHERE id = ?", rec1)
    assert _ended(harness) == {ids["rec1_A"]: "audio_retention_changed", ids["rec1_B"]: "audio_retention_changed",
                               ids["rec2_A"]: None}


def test_new_overlapping_segment_ends_only_overlapping_intents(harness: Harness) -> None:
    rec1, _, _, _, ids = _three_intents(harness)
    segment_id, _, end_ms = _segment(harness, rec1, "A")
    chunk_id = _rows(harness, "SELECT chunk_id FROM segments WHERE id = ?", segment_id)[0][0]
    _execute(harness, """INSERT INTO segments (recording_id, chunk_id, start_ms, end_ms, speaker_label, text, text_norm)
                         VALUES (?, ?, ?, ?, NULL, 'x', 'x')""", rec1, chunk_id, end_ms - 100, end_ms + 100)
    assert _ended(harness) == {ids["rec1_A"]: "segment_overlap", ids["rec1_B"]: None, ids["rec2_A"]: None}


# --- deletion and erasure ----------------------------------------------------------------------------------------


def test_person_deletion_deletes_intents_and_a_recreated_person_cannot_reuse_them(harness: Harness) -> None:
    rec1, _, alpha, _, ids = _three_intents(harness)
    old_body = _body(harness, rec1, "A", alpha)
    old_token = _rows(harness, "SELECT preflight_token FROM voice_reference_intents WHERE intent_id = ?",
                      ids["rec1_A"])[0][0]
    response = _admin(harness, "DELETE", f"/v1/admin/people/{alpha['person_id']}", params={"expected_revision": 1})
    assert response.status_code == 200
    assert set(_ended(harness)) == {ids["rec1_B"]}
    assert _admin(harness, "GET", f"{BASE}/{ids['rec1_A']}").status_code == 404

    # Same name, same slot: a new random person id. The old request and token resolve to nothing.
    again = _create_person(harness, "Person Alpha")
    assert again["person_id"] != alpha["person_id"]
    _link(harness, rec1, "A", again["person_id"])
    replay = _admin(harness, "POST", BASE, json=_grant_body(old_body, old_token))
    assert replay.status_code == 404 and replay.json()["detail"]["code"] == "person_not_found"
    new_token = _preflight(harness, _body(harness, rec1, "A", again))["preflight_token"]
    assert new_token != old_token


def test_segment_erasure_deletes_only_that_segments_intent(harness: Harness) -> None:
    rec1, _, _, _, ids = _three_intents(harness)
    erase_segment(harness, rec1, _segment(harness, rec1, "A")[0])
    assert _ended(harness) == {ids["rec1_B"]: None, ids["rec2_A"]: None}
    assert _get(harness, ids["rec1_B"])["check"]["usable"] is True
    assert _get(harness, ids["rec2_A"])["check"]["usable"] is True


def test_transcript_erasure_deletes_that_recordings_intents_only(harness: Harness) -> None:
    rec1, _, _, _, ids = _three_intents(harness)
    response = confirm_erasure(harness, rec1, erasure_token(harness, rec1))
    assert response.status_code == 200, response.text
    assert _ended(harness) == {ids["rec2_A"]: None}
    assert _get(harness, ids["rec2_A"])["check"]["usable"] is True


# --- database backstops and migration ----------------------------------------------------------------------------


def test_database_refuses_edits_of_the_span_and_reactivation(harness: Harness, linked: tuple[str, dict[str, Any]]) -> None:
    rid, person = linked
    intent = _grant(harness, _body(harness, rid, "A", person))
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        for sql in ("UPDATE voice_reference_intents SET start_cs = start_cs + 1",
                    "UPDATE voice_reference_intents SET person_id = 'per_' || lower(hex(randomblob(16)))"):
            with pytest.raises(sqlite3.IntegrityError, match="one terminal end"):
                conn.execute(sql)
        conn.execute("UPDATE voice_reference_intents SET ended_reason = 'link_removed'")
        for sql in ("UPDATE voice_reference_intents SET ended_reason = NULL",
                    "UPDATE voice_reference_intents SET ended_reason = 'segment_revised'"):
            with pytest.raises(sqlite3.IntegrityError, match="one terminal end"):
                conn.execute(sql)
        conn.rollback()
    finally:
        conn.close()
    assert _get(harness, intent["intent_id"])["state"] == "active"  # the rolled-back test end left nothing


def test_database_guard_refuses_intents_without_live_facts(harness: Harness, linked: tuple[str, dict[str, Any]]) -> None:
    rid, person = linked
    intent = _grant(harness, _body(harness, rid, "A", person))
    _revoke(harness, intent["intent_id"])
    row = dict(zip(*_columns_and_row(harness)))
    conn = sqlite3.connect(harness.settings.db_path)

    def insert(values: dict[str, Any]) -> None:
        names = ", ".join(values)
        conn.execute(f"INSERT INTO voice_reference_intents ({names}) VALUES ({', '.join('?' * len(values))})",
                     tuple(values.values()))

    try:
        base = {**row, "intent_id": "vri_" + "2" * 32, "preflight_token": "vrp_" + "2" * 64, "ended_reason": None,
                "revoked_at_ms": None, "revoked_by_token_id": None}
        base.pop("id")
        insert(base)  # positive control: the unchanged facts are accepted
        conn.rollback()
        for change in ({"person_revision": 2}, {"link_linked_at_ms": row["link_linked_at_ms"] + 1},
                       {"source_revision_version": 1}, {"end_cs": row["end_cs"] + 10_000},
                       {"content_sha256": "0" * 64}, {"audio_expires_at_ms": row["audio_expires_at_ms"] + 1}):
            with pytest.raises(sqlite3.IntegrityError):
                insert({**base, **change})
    finally:
        conn.rollback()
        conn.close()


def _columns_and_row(harness: Harness) -> tuple[list[str], tuple]:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        cursor = conn.execute("SELECT * FROM voice_reference_intents")
        return [d[0] for d in cursor.description], cursor.fetchone()
    finally:
        conn.close()


def test_version_17_archive_upgrades_without_changing_rows_or_views(harness: Harness) -> None:
    (rid,) = _process(harness, [331])
    person = _create_person(harness, "Person Alpha")
    _link(harness, rid, "A", person["person_id"])
    views = {"recording": harness.get(f"/v1/recordings/{rid}").json(), "search": harness.search("発言"),
             "people": harness.get("/v1/people").json()}
    for worker in harness.workers:
        worker.close()
    harness.workers.clear()
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        drop_schema_18_objects(conn)
        conn.execute("UPDATE schema_meta SET version = 17")
        conn.commit()
        tables = ("segments", "recording_speakers", "people", "recording_speaker_people", "transcript_mutations",
                  "audio_files", "recordings")
        before = {t: conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall() for t in tables}
    finally:
        conn.close()

    init_db(harness.settings.db_path)

    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 19
        assert conn.execute("SELECT COUNT(*) FROM voice_reference_intents").fetchone()[0] == 0
        for table, rows in before.items():
            assert conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall() == rows
    finally:
        conn.close()
    assert {"recording": harness.get(f"/v1/recordings/{rid}").json(), "search": harness.search("発言"),
            "people": harness.get("/v1/people").json()} == views
    init_db(harness.settings.db_path)  # idempotent reopen

@pytest.mark.parametrize("field", ["segment_id", "expected_person_revision", "expected_segment_revision_version"])
def test_request_rejects_values_outside_sqlite_integer_range(
    harness: Harness, linked: tuple[str, dict[str, Any]], field: str,
) -> None:
    rid, person = linked
    body = _body(harness, rid, "A", person)
    assert _admin(harness, "POST", f"{BASE}/preflight", json={**body, field: 1 << 63}).status_code == 422
