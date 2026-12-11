"""FR-04.2: stable opaque recording-local speaker ids and an explicit, admin-only recording-owner marker.

All data is synthetic. No voiceprint or cross-recording identity is created: speaker ids are
random per recording slot, and "self" is only what an admin explicitly marked.
"""

from __future__ import annotations

import re
import sqlite3

import pytest
from conftest import Harness, standard_wav, texts_script
from fastapi.testclient import TestClient
from test_speakers_and_tasks import SequenceDiarizer
from test_task_completion_migration import _VERSION_2_DDL, RECORDING_ID

from agentch.api import create_app
from agentch.config import Settings
from agentch.db import SCHEMA_VERSION, init_db
from agentch.providers import FakeTranscriptionProvider

SPEAKER_ID = re.compile(r"^spk_[0-9a-f]{32}$")
# "I will send it" in first person, then a request by the other speaker.
TEXTS = ["資料は明日までに私が送ります。", "確認してください。"]


def _process(harness: Harness, seeds: list[int]) -> list[str]:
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


def _recording(harness: Harness, recording_id: str) -> dict:
    response = harness.get(f"/v1/recordings/{recording_id}")
    assert response.status_code == 200, response.text
    return response.json()


def _speaker(harness: Harness, recording_id: str, label: str) -> dict:
    return next(s for s in _recording(harness, recording_id)["speakers"] if s["label"] == label)


def _tasks(harness: Harness, recording_id: str) -> list[dict]:
    return harness.get("/v1/tasks", recording_id=recording_id).json()["tasks"]


def _commitment(harness: Harness, recording_id: str) -> dict:
    return next(t for t in _tasks(harness, recording_id) if t["kind"] == "commitment")


def _request(harness: Harness, recording_id: str) -> dict:
    return next(t for t in _tasks(harness, recording_id) if t["kind"] == "request")


def _set_self(harness: Harness, recording_id: str, label: str, scope: str = "admin"):
    return harness.client.put(
        f"/v1/admin/recordings/{recording_id}/self-speaker", headers=harness.auth(scope), json={"label": label}
    )


def _clear_self(harness: Harness, recording_id: str, scope: str = "admin"):
    return harness.client.delete(f"/v1/admin/recordings/{recording_id}/self-speaker", headers=harness.auth(scope))


def test_no_self_identity_by_default_even_for_first_person_text(harness: Harness) -> None:
    (recording_id,) = _process(harness, [70])

    recording = _recording(harness, recording_id)
    assert recording["self_speaker"] is None
    assert [s["relation_to_owner"] for s in recording["speakers"]] == ["unknown", "unknown"]
    assert all(SPEAKER_ID.match(s["speaker_id"]) for s in recording["speakers"])

    task = _commitment(harness, recording_id)
    # "私が送ります" names the speaker A as owner, but A is not known to be the recording owner.
    assert task["owner"]["label"] == "A"
    assert task["owner"]["relation_to_owner"] == "unknown"
    assert task["owner_relation"] == "unknown"
    assert task["source_speaker"]["label"] == "A"

    segments = harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]
    assert {s["speaker"]["relation_to_owner"] for s in segments} == {"unknown"}


def test_unlabeled_speech_and_ownerless_tasks_are_never_self(harness: Harness) -> None:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))  # no diarizer
    recording_id = harness.upload_ok(standard_wav(seed=71), recorded_at="2026-11-30T10:00:00+09:00")
    texts[recording_id] = list(TEXTS)
    harness.drain(worker)

    assert _set_self(harness, recording_id, "A").status_code == 404  # no slot A exists
    for task in _tasks(harness, recording_id):
        assert task["owner"] is None
        assert task["owner_relation"] == "unknown"
        assert task["source_speaker"]["relation_to_owner"] == "unknown"
        assert task["source_speaker"]["speaker_id"] is None


def test_only_admin_can_set_or_clear_self(harness: Harness) -> None:
    (recording_id,) = _process(harness, [72])
    for scope in ("read", "ingest"):
        assert _set_self(harness, recording_id, "A", scope=scope).status_code == 403
        assert _clear_self(harness, recording_id, scope=scope).status_code == 403
    assert _set_self(harness, recording_id, "a").status_code == 422
    assert _set_self(harness, recording_id, "Z").status_code == 404
    assert _set_self(harness, "rec_" + "f" * 32, "A").status_code == 404
    assert _clear_self(harness, "rec_" + "f" * 32).status_code == 404
    assert _recording(harness, recording_id)["self_speaker"] is None


def test_set_change_and_clear_self_distinguishes_self_other_unknown(harness: Harness) -> None:
    (recording_id,) = _process(harness, [73])
    ids_before = {s["label"]: s["speaker_id"] for s in _recording(harness, recording_id)["speakers"]}
    commitment_before = _commitment(harness, recording_id)

    response = _set_self(harness, recording_id, "A")
    assert response.status_code == 200, response.text
    assert response.json()["self_speaker"]["label"] == "A"
    assert response.json()["self_speaker"]["relation_to_owner"] == "self"

    commitment = _commitment(harness, recording_id)
    assert (commitment["owner_relation"], commitment["owner"]["relation_to_owner"]) == ("self", "self")
    request = _request(harness, recording_id)
    assert request["owner"] is None and request["owner_relation"] == "unknown"  # not silently self
    assert request["source_speaker"]["label"] == "B"
    assert request["source_speaker"]["relation_to_owner"] == "other"
    hit = harness.search("確認", speaker_label="B")["results"][0]
    assert hit["speaker"]["relation_to_owner"] == "other"

    # Changing self moves the marker; there is never more than one self.
    assert _set_self(harness, recording_id, "B").status_code == 200
    recording = _recording(harness, recording_id)
    assert {s["label"]: s["relation_to_owner"] for s in recording["speakers"]} == {"A": "other", "B": "self"}
    assert recording["self_speaker"]["label"] == "B"
    assert _commitment(harness, recording_id)["owner_relation"] == "other"
    assert _set_self(harness, recording_id, "B").status_code == 200  # idempotent

    assert _clear_self(harness, recording_id).status_code == 200
    assert _clear_self(harness, recording_id).status_code == 200  # idempotent
    recording = _recording(harness, recording_id)
    assert recording["self_speaker"] is None
    assert {s["relation_to_owner"] for s in recording["speakers"]} == {"unknown"}

    # Ids, labels, owner labels, citations and review state never changed.
    assert {s["label"]: s["speaker_id"] for s in recording["speakers"]} == ids_before
    after = _commitment(harness, recording_id)
    for key in ("task_id", "text", "commitment", "due", "source", "review", "completion"):
        assert after[key] == commitment_before[key]
    assert after["owner"]["label"] == "A"


def test_rename_and_reset_keep_the_speaker_id_and_self_marker(harness: Harness) -> None:
    (recording_id,) = _process(harness, [74])
    speaker_id = _speaker(harness, recording_id, "A")["speaker_id"]
    assert _set_self(harness, recording_id, "A").status_code == 200

    renamed = harness.client.put(
        f"/v1/admin/recordings/{recording_id}/speakers/A", headers=harness.auth("admin"), json={"display_name": "甲"}
    )
    assert renamed.status_code == 200
    assert renamed.json()["speaker"]["speaker_id"] == speaker_id
    assert renamed.json()["speaker"]["relation_to_owner"] == "self"
    reset = harness.client.delete(f"/v1/admin/recordings/{recording_id}/speakers/A/name", headers=harness.auth("admin"))
    assert reset.status_code == 200
    assert reset.json()["speaker"]["speaker_id"] == speaker_id
    assert _speaker(harness, recording_id, "A") == {
        "label": "A", "display_name": None, "status": "labeled", "speaker_id": speaker_id, "relation_to_owner": "self",
    }


def test_same_label_and_name_in_distinct_recordings_are_distinct_speakers(harness: Harness) -> None:
    first, second = _process(harness, [75, 76])
    for recording_id in (first, second):
        harness.client.put(
            f"/v1/admin/recordings/{recording_id}/speakers/A", headers=harness.auth("admin"), json={"display_name": "甲"}
        )
    assert _speaker(harness, first, "A")["speaker_id"] != _speaker(harness, second, "A")["speaker_id"]

    assert _set_self(harness, first, "A").status_code == 200
    # The same label and display name in another recording is not the same person.
    assert _speaker(harness, second, "A")["relation_to_owner"] == "unknown"
    assert _recording(harness, second)["self_speaker"] is None
    assert _commitment(harness, second)["owner_relation"] == "unknown"
    assert _commitment(harness, first)["owner_relation"] == "self"


def test_manual_assignment_creates_a_slot_with_its_own_id(harness: Harness) -> None:
    (recording_id,) = _process(harness, [77])
    segment_id = harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"][1]["citation"]["segment_id"]
    assert _set_self(harness, recording_id, "A").status_code == 200

    response = harness.client.put(
        f"/v1/admin/recordings/{recording_id}/segments/{segment_id}/speaker",
        headers=harness.auth("admin"), json={"label": "C"},
    )
    assert response.status_code == 200
    speaker = response.json()["speaker"]
    assert SPEAKER_ID.match(speaker["speaker_id"]) and speaker["relation_to_owner"] == "other"
    ids = [s["speaker_id"] for s in _recording(harness, recording_id)["speakers"]]
    assert len(set(ids)) == 3


def test_self_marker_and_ids_survive_restart(harness: Harness, settings: Settings) -> None:
    (recording_id,) = _process(harness, [78])
    assert _set_self(harness, recording_id, "B").status_code == 200
    before = _recording(harness, recording_id)["speakers"]

    init_db(settings.db_path)  # what the next start of the API or worker does
    with TestClient(create_app(settings, clock=harness.clock)) as client:
        response = client.get(f"/v1/recordings/{recording_id}", headers=harness.auth("read"))
    assert response.status_code == 200
    assert response.json()["speakers"] == before
    assert response.json()["self_speaker"]["label"] == "B"


@pytest.fixture
def version_4_database(settings: Settings) -> None:
    """Synthetic version-4 data: two recordings, each with its own speaker A, one named."""
    other_id = RECORDING_ID[:-1] + "2"
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.db_path)
    try:
        conn.executescript(_VERSION_2_DDL)
        conn.executescript(
            f"""
            ALTER TABLE task_candidates ADD COLUMN completed_at_ms INTEGER;
            ALTER TABLE task_candidates ADD COLUMN completion_note TEXT;
            ALTER TABLE task_candidates ADD COLUMN due_date_reference TEXT;
            INSERT INTO schema_meta VALUES (4);
            INSERT INTO api_tokens VALUES (1, 'old-ingest', 'ingest', '{"a" * 64}', 0, NULL);
            INSERT INTO recordings (id, source, ingest_token_id, content_sha256, byte_size, recorded_at_trusted,
                recorded_at_basis, occurred_at_ms, received_at_ms, audio_expires_at_ms, status)
                VALUES ('{RECORDING_ID}', 'manual', 1, '{"b" * 64}', 1000, 1, 'client_recorded_at',
                        1795999200000, 1795999200000, 1798591200000, 'transcribed'),
                       ('{other_id}', 'manual', 1, '{"c" * 64}', 1000, 1, 'client_recorded_at',
                        1795999200000, 1795999200000, 1798591200000, 'transcribed');
            INSERT INTO audio_files VALUES (1, '{RECORDING_ID}', 'chunk', 'synthetic-a.wav',
                1000, 1795999200000, 1798591200000, NULL);
            INSERT INTO chunks VALUES (1, '{RECORDING_ID}', 0, 0, 6000, 1, 'transcribed', 1795999200000);
            INSERT INTO segments VALUES (7, '{RECORDING_ID}', 1, 1600, 3400, 'A', '見積書を送ります', '見積書を送ります');
            INSERT INTO audio_files VALUES (2, '{other_id}', 'chunk', 'synthetic-b.wav',
                1000, 1795999200000, 1798591200000, NULL);
            INSERT INTO chunks VALUES (2, '{other_id}', 0, 0, 6000, 2, 'transcribed', 1795999200000);
            INSERT INTO segments VALUES (8, '{other_id}', 2, 1600, 3400, 'A', '見積書を送ります', '見積書を送ります');
            INSERT INTO recording_speakers VALUES ('{RECORDING_ID}', 'A', '話者甲', '話者甲', 0);
            INSERT INTO recording_speakers VALUES ('{other_id}', 'A', NULL, NULL, NULL);
            INSERT INTO task_candidates (id, recording_id, segment_id, text, kind, commitment, owner_label,
                due_text, due_date, due_date_basis, review_state, review_note, reviewed_at_ms, created_at_ms,
                completed_at_ms, completion_note)
                VALUES (11, '{RECORDING_ID}', 7, '見積書を送ります', 'commitment', 'explicit', 'A',
                        '12月2日', '2026-12-02', 'explicit_date', 'accepted', '確認済み', 5, 1, 9, '済'),
                       (12, '{other_id}', 8, '見積書を送ります', 'commitment', 'explicit', 'A',
                        NULL, NULL, NULL, 'pending', NULL, NULL, 2, NULL, NULL);
            """
        )
    finally:
        conn.close()


def test_version_4_speakers_migrate_with_ids_and_no_self(version_4_database: None, harness: Harness) -> None:
    other_id = RECORDING_ID[:-1] + "2"
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION
        rows = conn.execute("SELECT recording_id, label, display_name, speaker_id, is_self FROM recording_speakers").fetchall()
    finally:
        conn.close()
    assert len(rows) == 2
    assert all(SPEAKER_ID.match(row[3]) and row[4] == 0 for row in rows)
    assert rows[0][3] != rows[1][3]
    assert {row[0]: row[2] for row in rows} == {RECORDING_ID: "話者甲", other_id: None}

    task = harness.get("/v1/tasks", recording_id=RECORDING_ID).json()["tasks"][0]
    assert task["owner"]["label"] == "A" and task["owner"]["display_name"] == "話者甲"
    assert task["owner_relation"] == "unknown"
    assert task["review"]["note"] == "確認済み"
    assert task["completion"]["status"] == "completed" and task["completion"]["note"] == "済"
    assert task["source"]["ref"] == f"agentch:{RECORDING_ID}/segments/7@1600-3400ms"

    migrated_id = _speaker(harness, RECORDING_ID, "A")["speaker_id"]
    assert _set_self(harness, RECORDING_ID, "A").status_code == 200
    init_db(harness.settings.db_path)  # restart after migration: ids are not regenerated
    assert _speaker(harness, RECORDING_ID, "A")["speaker_id"] == migrated_id
    assert _speaker(harness, RECORDING_ID, "A")["relation_to_owner"] == "self"
    assert _speaker(harness, other_id, "A")["relation_to_owner"] == "unknown"
