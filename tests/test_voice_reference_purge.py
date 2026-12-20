"""Operator retention checks with the pilot's synthetic archive, clock, store, key and witness."""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
from datetime import timedelta

import pytest

from test_segment_erasure import _erase as erase_segment
from test_transcript_erasure import _confirm as confirm_erasure
from test_transcript_erasure import _token as erasure_token
from test_voice_reference_intents import _admin, _revoke, _segment, _unlink
from test_voice_reference_pilot_cli import CONSENT, REF_1, REF_2, STORE_FILENAME, Pilot, pilot  # noqa: F401

from agentch import voice_reference_pilot as operator
from agentch.timeutil import to_ms
from agentch.voice_reference_revocation_witness import WITNESS_FILENAME
from agentch.voice_reference_store import ReferenceStore


@pytest.fixture
def enrolled(pilot: Pilot) -> Pilot:
    assert pilot.pilot("init", "--create-key")[0] == 0
    assert pilot.authorize("--subject-consented")[0] == 0
    assert pilot.enroll("first", REF_1)[0] == 0
    assert pilot.enroll("second", REF_2)[0] == 0
    return pilot


def _purge(p: Pilot, *args: str) -> dict:
    code, result, error = p.pilot("purge-references", *args)
    assert code == 0 and error == ""
    assert result is not None and result["ok"]
    assert set(result) == {"ok", "code", "selected", "applied", "missing_intents", "reasons"}
    assert result["code"] == ("purge_applied" if "--apply" in args else "purge_preview")
    for private in (REF_1, REF_2, CONSENT, p.intents["first"], p.person["person_id"], p.recordings[0], str(p.root)):
        assert private not in p.outputs[-1]
    return result


def _state(p: Pilot) -> tuple[bytes, bytes]:
    return ((p.store_dir / STORE_FILENAME).read_bytes(), (p.witness_dir / WITNESS_FILENAME).read_bytes())


def _retained(p: Pilot) -> list[str]:
    return [row[0] for row in p.store_rows("SELECT reference_id FROM vrs_envelopes ORDER BY reference_id")]


def test_deadline_preview_is_read_only_and_purge_needs_no_model_key_or_archive(enrolled, monkeypatch):
    p = enrolled
    p.write_config(p.config(enabled=False, embedding_model=None))
    monkeypatch.setenv("AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED", "0")
    p.key_file.unlink()
    monkeypatch.setattr(operator, "_open_archive", lambda *a, **k: pytest.fail("unexpected archive read"))
    monkeypatch.setattr(ReferenceStore, "_select_envelope", lambda *a: pytest.fail("unexpected payload read"))
    deadline, = p.store_rows("SELECT DISTINCT audio_deadline_ms FROM vrs_references")
    p.harness.clock.advance(milliseconds=deadline[0] - to_ms(p.harness.clock()) - 1)
    before = _state(p)
    assert _purge(p, "--apply")["selected"] == 0
    p.harness.clock.advance(milliseconds=1)
    result = _purge(p)
    assert result["reasons"] == {"audio_expired": 2} and result["selected"] == 2 and result["applied"] == 0
    assert result["missing_intents"] is None
    assert _state(p) == before
    assert _purge(p, "--apply")["applied"] == 2
    assert _retained(p) == []
    assert p.store_rows("SELECT reason FROM vrs_tombstones") == [("audio_expired",)] * 2
    committed = _state(p)
    assert _purge(p, "--apply")["selected"] == 0
    assert _state(p) == committed


def test_the_earlier_consent_deadline_wins_even_when_both_have_passed(pilot):
    p = pilot
    assert p.pilot("init", "--create-key")[0] == 0
    intent = p.intents["first"]
    expires = p.harness.clock() + timedelta(hours=1)
    assert p.pilot("authorize-retention", "--consent-id", CONSENT, "--person-id", p.person["person_id"],
                   "--intent", intent, "--confirm-intent", intent, "--expires-at", expires.isoformat(),
                   "--purpose", "retain_reference", "--purpose", "suggest_for_human_review",
                   "--subject-consented")[0] == 0
    assert p.enroll("first", REF_1)[0] == 0
    p.harness.clock.advance(hours=1)
    assert _purge(p)["reasons"] == {"consent_expired": 1}
    p.harness.clock.advance(days=20)
    assert _purge(p, "--apply")["reasons"] == {"consent_expired": 1}
    assert _retained(p) == []


@pytest.mark.parametrize(("change", "reason"), [
    ("correct", "intent_ended"), ("reassign", "reassigned"), ("unlink", "unlinked"),
    ("withdraw", "intent_ended"), ("erase_transcript", "erased"),
])
def test_optional_archive_check_only_removes_the_affected_reference(enrolled, change, reason):
    p = enrolled
    h = p.harness
    recording = p.recordings[0]
    segment = _segment(h, recording, "A")[0]
    path = f"/v1/admin/recordings/{recording}/segments/{segment}"
    if change == "correct":
        assert _admin(h, "POST", path + "/corrections", json={"text": "発言を訂正します。"}).status_code in (200, 201)
    elif change == "reassign":
        assert _admin(h, "PUT", path + "/speaker", json={"label": "C"}).status_code == 200
    elif change == "unlink":
        _unlink(h, recording, "A", p.person["person_id"])
    elif change == "withdraw":
        assert _revoke(h, p.intents["first"]).status_code == 200
    else:
        assert confirm_erasure(h, recording, erasure_token(h, recording)).status_code == 200
    before = _state(p)
    assert _purge(p)["selected"] == 0
    assert _purge(p, "--include-ended")["reasons"] == {reason: 1}
    assert _state(p) == before
    assert _purge(p, "--include-ended", "--apply")["applied"] == 1
    assert _retained(p) == [REF_2]
    assert p.store_rows("SELECT reference_id, reason FROM vrs_tombstones") == [(REF_1, reason)]
    assert p.store_rows("SELECT revoked_at_ms FROM vrs_consents") == [(None,)]
    assert p.candidate()[1]["code"] == "no_match"


def test_missing_intent_is_not_proof_of_erasure_without_operator_confirmation(enrolled):
    p = enrolled
    h = p.harness
    recording = p.recordings[0]
    erase_segment(h, recording, _segment(h, recording, "A")[0])
    before = _state(p)
    result = _purge(p, "--include-ended", "--apply")
    assert result["missing_intents"] == 1 and result["selected"] == 0
    assert p.pilot("purge-references", "--include-ended", "--confirm-erased-intent", p.intents["second"],
                   "--apply")[0] == 2
    assert p.pilot("purge-references", "--confirm-erased-intent", p.intents["first"], "--apply")[0] == 2
    args = ("--include-ended", "--confirm-erased-intent", p.intents["first"])
    assert _purge(p, *args)["reasons"] == {"erased": 1}
    assert _state(p) == before
    assert _purge(p, *args, "--apply")["applied"] == 1
    assert _retained(p) == [REF_2]


def test_replay_after_interrupted_apply_and_after_older_restore(enrolled, monkeypatch):
    p = enrolled
    assert _revoke(p.harness, p.intents["first"]).status_code == 200
    store = p.store_dir / STORE_FILENAME
    backup = p.root / "prior-store.sqlite3"
    shutil.copyfile(store, backup)
    with monkeypatch.context() as patch:
        def interrupted(*args):
            raise sqlite3.OperationalError("synthetic error containing sensitive text")

        patch.setattr(operator, "_replay_all", interrupted)
        code, result, error = p.pilot("purge-references", "--include-ended", "--apply")
        assert code == 2 and result is None and "replay" in error and "sensitive" not in error
    for restore in (False, True):
        if restore:
            shutil.copyfile(backup, store)
        assert _retained(p) == [REF_1, REF_2]
        before = _state(p)
        assert p.pilot("purge-references")[0] == 2
        assert _state(p) == before
        assert p.candidate()[1]["code"] == "references_unavailable"
        assert p.pilot("replay")[1]["applied"] == 1
        assert _retained(p) == [REF_2]
        assert _purge(p, "--include-ended", "--apply")["selected"] == 0


def test_corrupt_consent_metadata_cannot_trigger_premature_deletion(enrolled):
    p = enrolled
    with closing(sqlite3.connect(p.store_dir / STORE_FILENAME, isolation_level=None)) as conn:
        conn.execute("UPDATE vrs_consents SET subject_person_id = ?, expires_at_ms = 1", (p.other_person["person_id"],))
    before = _state(p)
    assert p.pilot("purge-references", "--apply")[0] == 2
    assert _state(p) == before


def test_clock_regression_before_publication_cancels_expiry(enrolled, monkeypatch):
    p = enrolled
    p.harness.clock.advance(days=11)
    original = operator.RevocationWitness.publish_reference_ends

    def rewind(*args, **kwargs):
        p.harness.clock.advance(days=-10)
        return original(*args, **kwargs)

    monkeypatch.setattr(operator.RevocationWitness, "publish_reference_ends", rewind)
    before = _state(p)
    assert p.pilot("purge-references", "--apply")[0] == 2
    assert _state(p) == before


def test_short_option_never_enables_irreversible_apply(enrolled):
    p = enrolled
    p.harness.clock.advance(days=11)
    before = _state(p)
    with pytest.raises(SystemExit) as exc:
        p.pilot("purge-references", "--app")
    assert exc.value.code == 2 and _state(p) == before


def test_a_concurrent_stop_invalidates_the_selection_instead_of_deleting_another_id(enrolled, monkeypatch):
    p = enrolled
    assert _revoke(p.harness, p.intents["first"]).status_code == 200
    original = operator.RevocationWitness.publish_reference_ends

    def publish_other(witness, *args, **kwargs):
        original(witness, ((REF_2, "erased"),), expected_head=witness.head())
        return original(witness, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(operator.RevocationWitness, "publish_reference_ends", publish_other)
        assert p.pilot("purge-references", "--include-ended", "--apply")[0] == 2
    assert _retained(p) == [REF_1, REF_2]
    assert p.pilot("replay")[1]["applied"] == 1
    assert _retained(p) == [REF_1]
    assert _purge(p, "--include-ended", "--apply")["reasons"] == {"intent_ended": 1}


def test_failed_archive_read_cannot_commit_a_partially_checked_batch(enrolled, monkeypatch):
    p = enrolled
    assert _revoke(p.harness, p.intents["first"]).status_code == 200
    original = operator.intents.get

    def broken_read(conn, intent_id):
        if intent_id == p.intents["second"]:
            raise sqlite3.DatabaseError("sensitive detail")
        return original(conn, intent_id)

    monkeypatch.setattr(operator.intents, "get", broken_read)
    before = _state(p)
    code, result, error = p.pilot("purge-references", "--include-ended", "--apply")
    assert code == 2 and result is None and "sensitive" not in error
    assert _state(p) == before


def test_mismatched_binding_never_authorizes_removal(enrolled):
    p = enrolled
    assert _revoke(p.harness, p.intents["first"]).status_code == 200
    with closing(sqlite3.connect(p.store_dir / STORE_FILENAME, isolation_level=None)) as conn:
        conn.execute("UPDATE vrs_references SET source_recording_id = ? WHERE reference_id = ?",
                     (p.recordings[1], REF_1))
    before = _state(p)
    assert p.pilot("purge-references", "--include-ended", "--apply")[0] == 2
    assert _state(p) == before


def test_replay_storage_error_after_a_published_stop_keeps_diagnostics_private(enrolled, monkeypatch):
    p = enrolled
    assert _revoke(p.harness, p.intents["first"]).status_code == 200

    def fail(*args):
        raise sqlite3.OperationalError("sensitive storage failure")

    with monkeypatch.context() as patch:
        patch.setattr(ReferenceStore, "apply_reference_end", fail)
        assert p.pilot("purge-references", "--include-ended", "--apply")[0] == 2
        code, result, error = p.pilot("replay")
        assert code == 2 and result is None and "sensitive" not in error and "replay" in error
    assert p.pilot("replay")[1]["applied"] == 1
    assert _retained(p) == [REF_2]
