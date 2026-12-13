"""SYNTHETIC-only tests for the archive intent check before a speaker candidate (Issue #66, library only).

They reuse the enrollment fixture: synthesized tones written by the real streaming worker, admin-granted intents, a
stand-in embedding backend, an ephemeral key, and a new store and witness under ``tmp_path``. No real voice,
recording, person, model, network, route or setting is used.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing
from typing import Any

import pytest
from test_segment_erasure import _erase as erase_segment
from test_transcript_erasure import _confirm as confirm_erasure
from test_transcript_erasure import _token as erasure_token
from test_voice_reference_enrollment import (  # noqa: F401  (world is a fixture)
    CONSENT,
    KEY_ID,
    REF_1,
    REF_2,
    SPAN_MS,
    SPEC,
    World,
    _main_state,
    world,
)
from test_voice_reference_intents import _admin, _execute, _revoke, _segment, _speaker_id, _unlink

from agentch import voice_reference_store
from agentch.timeutil import from_ms
from agentch.voice_match_preview import SpanQuality
from agentch.voice_reference_archive_gate import (
    ARCHIVE_ALLOWED,
    ArchiveGateDecision,
    ArchiveIntentGate,
    archive_checked_reference_source,
)
from agentch.voice_reference_eligibility import (
    PURPOSE_SUGGEST_FOR_HUMAN_REVIEW,
    MatchRequest,
    ReferenceBinding,
    ReuseEligibilityInputError,
)
from agentch.voice_reference_snapshot_source import StoreAuthorizedReferenceSource
from agentch.voice_speaker_candidate import (
    AuthorizedReference,
    DiarizedSlotQuery,
    SpeakerNameCandidate,
    propose_speaker_candidate,
)


@pytest.fixture
def enrolled(world: World) -> World:  # noqa: F811
    """REF_1 from recording 1 and REF_2 from recording 2, both for the same person under one consent."""
    assert world.register().changed is True
    assert world.enroll("first", reference_id=REF_1).code == "enrolled"
    assert world.enroll("second", reference_id=REF_2).code == "enrolled"
    return world


@pytest.fixture
def opened_envelopes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records the reference id of every envelope the store decrypts."""
    opened: list[str] = []
    original = voice_reference_store._open_selected

    def counting(envelope: bytes, binding: ReferenceBinding, **kwargs: Any) -> bytes:
        opened.append(binding.reference_id)
        return original(envelope, binding, **kwargs)

    monkeypatch.setattr(voice_reference_store, "_open_selected", counting)
    return opened


def _slot(world: World, recording_id: str) -> DiarizedSlotQuery:
    return DiarizedSlotQuery(recording_id=recording_id, label="A",
                             speaker_id=_speaker_id(world.harness, recording_id, "A"), extractor=SPEC,
                             span=SpanQuality(speech_ms=SPAN_MS, overlap=False, noisy=False),
                             vector=world.query_vector(recording_id))


def _gated_source(world: World) -> StoreAuthorizedReferenceSource:
    return archive_checked_reference_source(world.store, world.conn, clock=world.harness.clock, key=world.key,
                                            key_id=KEY_ID)


def _propose_gated(world: World, source: Any = None) -> SpeakerNameCandidate:
    third = world.recordings[2]
    return propose_speaker_candidate(_slot(world, third), source or _gated_source(world), enabled=True)


def _candidate(world: World) -> SpeakerNameCandidate:
    third = world.recordings[2]
    return SpeakerNameCandidate("candidate", _speaker_id(world.harness, third, "A"), world.person["person_id"])


def _stored_bindings(world: World) -> tuple[ReferenceBinding, ReferenceBinding]:
    first = world.store.lookup_reference(REF_1, source_intent_id=world.intents["first"]).binding
    second = world.store.lookup_reference(REF_2, source_intent_id=world.intents["second"]).binding
    assert first is not None and second is not None
    return first, second


class _ArchiveChangeDuringEvaluation:
    """Delegates to the gated source and changes the archive after the read, before the recheck."""

    def __init__(self, inner: StoreAuthorizedReferenceSource, change: Callable[[], None]) -> None:
        self.inner = inner
        self.change = change

    def read_authorized(self, request: MatchRequest, *, max_references: int) -> Sequence[AuthorizedReference]:
        references = self.inner.read_authorized(request, max_references=max_references)
        self.change()
        return references

    def confirm_still_authorized(self, request: MatchRequest, reference_ids: tuple[str, ...]) -> bool:
        return self.inner.confirm_still_authorized(request, reference_ids)


# Archive changes that end or delete the intent behind REF_1 (recording 1) or REF_2 (recording 2).
def _revoke_first(world: World) -> None:
    response = _revoke(world.harness, world.intents["first"])
    assert response.status_code == 200, response.text


def _unlink_second(world: World) -> None:
    _unlink(world.harness, world.recordings[1], "A", world.person["person_id"])


def _erase_first_segment(world: World) -> None:
    first = world.recordings[0]
    erase_segment(world.harness, first, _segment(world.harness, first, "A")[0])


def _erase_second_transcript(world: World) -> None:
    second = world.recordings[1]
    response = confirm_erasure(world.harness, second, erasure_token(world.harness, second))
    assert response.status_code == 200, response.text


def _rename_person(world: World) -> None:
    response = _admin(world.harness, "PATCH", f"/v1/admin/people/{world.person['person_id']}",
                      json={"expected_revision": world.person["revision"], "display_name": "Synthetic Renamed"})
    assert response.status_code == 200, response.text


def _shorten_first_audio_expiry(world: World) -> None:
    # The store keeps the old deadline in its binding; only the archive knows the audio now ends earlier.
    _execute(world.harness, "UPDATE recordings SET audio_expires_at_ms = audio_expires_at_ms - 1 WHERE id = ?",
             world.recordings[0])


ARCHIVE_CHANGES = {
    "revoked": _revoke_first,
    "unlinked": _unlink_second,
    "segment_erased": _erase_first_segment,
    "transcript_erased": _erase_second_transcript,
    "person_changed": _rename_person,
    "audio_expiry_shortened": _shorten_first_audio_expiry,
}


# --- the gate on exact stored bindings ---------------------------------------------------------------------------


def test_gate_allows_the_exact_stored_bindings_and_reads_nothing_else(enrolled: World) -> None:
    gate = ArchiveIntentGate(enrolled.conn, clock=enrolled.harness.clock)
    before = _main_state(enrolled.harness)
    assert gate.check(_stored_bindings(enrolled)) == ArchiveGateDecision(allowed=True, code=ARCHIVE_ALLOWED)
    assert gate.check(()) == ArchiveGateDecision(allowed=True, code=ARCHIVE_ALLOWED)
    assert gate(_stored_bindings(enrolled)) is True
    assert _main_state(enrolled.harness) == before
    assert enrolled.conn.in_transaction is False


@pytest.mark.parametrize(("change", "code"), [
    ("another_person", "archive_binding_changed"),
    ("another_recording", "archive_binding_changed"),
    ("an_earlier_deadline", "archive_binding_changed"),
    ("another_persons_intent", "archive_binding_changed"),
    ("an_unknown_intent", "archive_intent_missing"),
])
def test_gate_refuses_a_binding_that_is_not_exactly_its_intent(enrolled: World, change: str, code: str) -> None:
    first, second = _stored_bindings(enrolled)
    fields = {
        "another_person": {"person_id": enrolled.other_person["person_id"]},
        "another_recording": {"source_recording_id": enrolled.recordings[2]},
        "an_earlier_deadline": {"audio_deadline_ms": first.audio_deadline_ms - 1},
        "another_persons_intent": {"source_intent_id": enrolled.intents["other"]},
        "an_unknown_intent": {"source_intent_id": "vri_" + "0" * 32},
    }[change]
    changed = dataclasses.replace(first, **fields)
    gate = ArchiveIntentGate(enrolled.conn, clock=enrolled.harness.clock)
    # One bad binding refuses the whole set, wherever it sits; it is never just dropped.
    assert gate.check((second, changed)) == ArchiveGateDecision(allowed=False, code=code)
    assert gate.check((changed, second)) == ArchiveGateDecision(allowed=False, code=code)


@pytest.mark.parametrize("name", sorted(ARCHIVE_CHANGES))
def test_gate_refuses_once_the_source_intent_ended_or_vanished(enrolled: World, name: str) -> None:
    ARCHIVE_CHANGES[name](enrolled)
    decision = ArchiveIntentGate(enrolled.conn, clock=enrolled.harness.clock).check(_stored_bindings(enrolled))
    assert decision.allowed is False
    assert decision.code in {"archive_intent_missing", "archive_intent_not_usable"}


def test_gate_refuses_an_intent_whose_audio_deadline_has_passed(enrolled: World) -> None:
    first, second = _stored_bindings(enrolled)
    later = from_ms(max(first.audio_deadline_ms, second.audio_deadline_ms))
    gate = ArchiveIntentGate(enrolled.conn, clock=lambda: later)
    assert gate.check((first, second)) == ArchiveGateDecision(allowed=False, code="archive_intent_not_usable")


def test_gate_fails_closed_on_malformed_input_an_open_transaction_or_a_closed_archive(enrolled: World) -> None:
    gate = ArchiveIntentGate(enrolled.conn, clock=enrolled.harness.clock)
    for malformed in ("vrr_x", [object()], None):
        with pytest.raises(ReuseEligibilityInputError):
            gate.check(malformed)  # type: ignore[arg-type]
    enrolled.conn.execute("BEGIN")
    try:
        with pytest.raises(ValueError, match="outside a transaction"):
            gate.check(_stored_bindings(enrolled))
    finally:
        enrolled.conn.execute("ROLLBACK")
    with closing(sqlite3.connect(enrolled.harness.settings.db_path)) as other:
        closed_gate = ArchiveIntentGate(other, clock=enrolled.harness.clock)
    with pytest.raises(sqlite3.ProgrammingError):
        closed_gate.check(_stored_bindings(enrolled))


# --- the store hook runs before decryption -----------------------------------------------------------------------


@pytest.mark.parametrize(("answer", "code"), [(False, "binding_gate_refused"), (1, "binding_gate_refused"),
                                              ("yes", "binding_gate_refused"), (None, "binding_gate_refused")])
def test_store_refuses_the_whole_snapshot_before_decryption_unless_the_gate_answers_exactly_true(
    enrolled: World, opened_envelopes: list[str], answer: object, code: str,
) -> None:
    seen: list[tuple[ReferenceBinding, ...]] = []

    def gate(bindings: tuple[ReferenceBinding, ...]) -> object:
        seen.append(bindings)
        return answer

    request = MatchRequest(PURPOSE_SUGGEST_FOR_HUMAN_REVIEW, enrolled.recordings[2], SPEC)
    snapshot = enrolled.store.read_match_snapshot(request, key=enrolled.key, key_id=KEY_ID, max_references=10,
                                                  binding_gate=gate)
    assert snapshot.decision.code == code and snapshot.references == ()
    assert seen == [_stored_bindings(enrolled)]  # the whole allowed set, by reference id, once
    assert opened_envelopes == []


def test_store_reports_a_raising_gate_as_unavailable_and_opens_nothing(
    enrolled: World, opened_envelopes: list[str],
) -> None:
    def gate(bindings: tuple[ReferenceBinding, ...]) -> bool:
        raise sqlite3.OperationalError("archive unreadable")

    request = MatchRequest(PURPOSE_SUGGEST_FOR_HUMAN_REVIEW, enrolled.recordings[2], SPEC)
    snapshot = enrolled.store.read_match_snapshot(request, key=enrolled.key, key_id=KEY_ID, max_references=10,
                                                  binding_gate=gate)
    assert snapshot.decision.code == "binding_gate_unavailable"
    assert opened_envelopes == []
    with pytest.raises(TypeError):
        enrolled.store.read_match_snapshot(request, key=enrolled.key, key_id=KEY_ID, max_references=10,
                                           binding_gate="not callable")  # type: ignore[arg-type]


# --- end to end through propose_speaker_candidate ----------------------------------------------------------------


def test_usable_intents_give_a_candidate_and_unrelated_archive_changes_do_not_block_it(
    enrolled: World, opened_envelopes: list[str],
) -> None:
    assert _propose_gated(enrolled) == _candidate(enrolled)
    assert sorted(opened_envelopes) == [REF_1, REF_2]
    # The other person's slot in recording 1 is unlinked, which ends only that person's intent. Neither stored
    # reference came from it, so the separate recordings still back the same candidate.
    _unlink(enrolled.harness, enrolled.recordings[0], "B", enrolled.other_person["person_id"])
    assert _propose_gated(enrolled) == _candidate(enrolled)


@pytest.mark.parametrize("name", sorted(ARCHIVE_CHANGES))
def test_an_archive_change_before_evaluation_refuses_before_any_envelope_is_opened(
    enrolled: World, opened_envelopes: list[str], name: str,
) -> None:
    ARCHIVE_CHANGES[name](enrolled)
    result = _propose_gated(enrolled)
    assert result == SpeakerNameCandidate("references_unavailable", result.slot_speaker_id)
    assert opened_envelopes == []


def test_without_the_gate_the_store_alone_still_returns_a_revoked_intents_reference(enrolled: World) -> None:
    """Shows the gap the gate closes: the store does not see archive-side revocation."""
    _revoke_first(enrolled)
    assert enrolled.propose(enrolled.recordings[2], enrolled.query_vector(enrolled.recordings[2])) == \
        _candidate(enrolled)
    assert _propose_gated(enrolled).code == "references_unavailable"


@pytest.mark.parametrize("name", sorted(ARCHIVE_CHANGES))
def test_an_archive_change_during_evaluation_withholds_the_candidate(enrolled: World, name: str) -> None:
    source = _ArchiveChangeDuringEvaluation(_gated_source(enrolled), lambda: ARCHIVE_CHANGES[name](enrolled))
    result = _propose_gated(enrolled, source)
    assert result == SpeakerNameCandidate("authorization_not_confirmed", result.slot_speaker_id)
    assert result.candidate_person_id is None


def test_a_closed_archive_connection_fails_closed(enrolled: World) -> None:
    with closing(sqlite3.connect(enrolled.harness.settings.db_path)) as other:
        source = archive_checked_reference_source(enrolled.store, other, clock=enrolled.harness.clock,
                                                  key=enrolled.key, key_id=KEY_ID)
    assert _propose_gated(enrolled, source).code == "references_unavailable"


def test_a_stored_binding_pointing_at_another_persons_intent_is_refused_before_decryption(
    enrolled: World, opened_envelopes: list[str],
) -> None:
    with closing(sqlite3.connect(enrolled.store_path, isolation_level=None)) as raw:
        raw.execute("UPDATE vrs_references SET source_intent_id = ? WHERE reference_id = ?",
                    (enrolled.intents["other"], REF_1))
    assert _propose_gated(enrolled).code == "references_unavailable"
    assert opened_envelopes == []


def test_the_gated_source_is_single_use_and_keeps_the_consent_checks(enrolled: World) -> None:
    source = _gated_source(enrolled)
    assert _propose_gated(enrolled, source) == _candidate(enrolled)
    assert _propose_gated(enrolled, source).code == "references_unavailable"
    enrolled.publish_revocation(CONSENT)
    enrolled.replay()
    # Both references end in the store, so the gate is asked about an empty set and the preview abstains.
    assert _propose_gated(enrolled).code == "no_match"
