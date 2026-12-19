"""SYNTHETIC-only tests for the opt-in speaker-name candidate flow (agentch/voice_speaker_candidate.py).

The staging tests drive the flow through the EXISTING encrypted reference store (agentch/voice_reference_store.py):
references are retained with ``ReferenceStore.retain`` and read back only through ``open_for_match``, so consent,
tombstones, extractor binding, same-recording refusal and trusted-stamp freshness are decided by the real
eligibility policy and store. ``StagingStoreSource`` is a TEST-ONLY adapter, not a production source: it uses only
``open_for_match``, which does not return the stored binding and reads each reference in its own transaction, so the
adapter takes each reference's person and span quality from this file's own fixtures. The store-backed source with
one-transaction reads is covered in tests/test_voice_reference_snapshot.py.

Vectors are hand-made 8-dimensional values, encoded as little-endian float32 only inside this file. Keys are
ephemeral random bytes; consent and stop rows are written with raw SQL as controlled fixtures, as in
tests/test_voice_reference_store.py. The adapter reads and rechecks the FULL synthetic set, so a newly eligible
rival is caught, but its separate per-reference transactions prove no transactional consistency.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

if os.environ.get("AGENTCH_REQUIRE_VOICE_REFERENCES") == "1":
    import cryptography.hazmat.primitives.ciphers.aead  # noqa: F401  (fail, never skip, when required)
else:
    pytest.importorskip("cryptography.hazmat.primitives.ciphers.aead")

from agentch.voice_match_preview import ExtractorSpec, SpanQuality, VoiceMatchInputError  # noqa: E402
from agentch.voice_reference_eligibility import (  # noqa: E402
    PURPOSE_RETAIN_REFERENCE,
    PURPOSE_SUGGEST_FOR_HUMAN_REVIEW,
    REFUSAL_CODES,
    LedgerCheckpoint,
    MatchRequest,
    ReferenceBinding,
)
from agentch.voice_reference_store import (  # noqa: E402
    MAX_TRUSTED_STAMP_AGE_MS,
    ReferenceStore,
    TrustedCheckpointStamp,
    initialize_reference_store,
    open_reference_store,
)
from agentch.voice_speaker_candidate import (  # noqa: E402
    MAX_REFERENCES_PER_SNAPSHOT,
    AuthorizedReference,
    DiarizedSlotQuery,
    SpeakerNameCandidate,
    propose_speaker_candidate,
)

NOW_MS = 1_700_000_000_000
HOUR_MS = 3_600_000
STORE_ID = "vrs_" + "7" * 32
KEY_ID = "test-key-a"
EXTRACTOR = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ab" * 16, dimension=8)
OTHER_EXTRACTOR = replace(EXTRACTOR, fingerprint="cd" * 16)
CLEAN = SpanQuality(speech_ms=6_000, overlap=False, noisy=False)
PERSON_P = "per_" + "1" * 32
PERSON_Q = "per_" + "2" * 32
CONSENT_P = "vrc_" + "1" * 32
CONSENT_Q = "vrc_" + "2" * 32
REC_P1, REC_P2 = "rec_" + "a1" * 16, "rec_" + "a2" * 16
REC_Q1, REC_Q2 = "rec_" + "b1" * 16, "rec_" + "b2" * 16
REC_CURRENT = "rec_" + "cc" * 16
SLOT_SPEAKER_ID = "spk_" + "ee" * 16
CONSENT_EXPIRES_MS = NOW_MS + 24 * HOUR_MS

# Synthetic directions. P lies on axis 0 and Q on axis 1; LOOKALIKE_Q lies about 18 degrees from P.
P_VOICE_1 = [1.0, 0.05, 0, 0, 0, 0, 0, 0]
P_VOICE_2 = [1.0, 0, 0.05, 0, 0, 0, 0, 0]
Q_VOICE_1 = [0, 1.0, 0, 0.05, 0, 0, 0, 0]
Q_VOICE_2 = [0, 1.0, 0, 0, 0.05, 0, 0, 0]
LOOKALIKE_Q_1 = [0.95, 0.3, 0, 0.02, 0, 0, 0, 0]
LOOKALIKE_Q_2 = [0.95, 0.3, 0, 0, 0.02, 0, 0, 0]
CURRENT_SLOT_LIKE_P = [1.0, 0.02, 0.02, 0, 0, 0, 0, 0.01]

# Per-reference policy refusals: such a reference is simply not authorized and is left out. Every other store
# code (stamp, checkpoint, metadata, envelope) means the store cannot give a trustworthy answer at all.
_PER_REFERENCE_REFUSALS = frozenset(REFUSAL_CODES) - {"ledger_not_current"}


def _checkpoint(sequence: int) -> LedgerCheckpoint:
    return LedgerCheckpoint(sequence=sequence, digest=f"{sequence:064x}")  # fixed-shape label, not a hash


class FakeClock:
    def __init__(self) -> None:
        self.now_ms = NOW_MS

    def __call__(self) -> int:
        return self.now_ms


class FakeTrustedSource:
    """TEST FAKE for the external authority. Not a ledger; it only returns scripted stamps."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.latest = _checkpoint(0)
        self.lag_ms = 0
        self.failure: Exception | None = None

    def publish_stop(self) -> None:
        self.latest = _checkpoint(self.latest.sequence + 1)

    def read_stamp(self, store_id: str) -> TrustedCheckpointStamp:
        if self.failure is not None:
            raise self.failure
        return TrustedCheckpointStamp(store_id, self.latest, self.clock.now_ms - self.lag_ms)


class StagingUnavailable(RuntimeError):
    """The staging adapter's refusal to answer; carries only a fixed store code."""


class StagingStoreSource:
    """TEST-ONLY adapter from the existing ReferenceStore to AuthorizedReferenceSource.

    Both the read and the recheck walk the FULL synthetic set (every fixture this test retained), so a reference
    that is newly allowed at recheck time is noticed. Each ``open_for_match`` is still its own transaction with its
    own stamps: this proves the set-equality rule of the contract, not transactional consistency.
    """

    def __init__(self, store: ReferenceStore, key: bytes, fixtures: dict[str, tuple[ReferenceBinding, SpanQuality]]):
        self.store = store
        self.key = key
        self.fixtures = fixtures  # reference id -> (binding this test retained, span quality it recorded)
        self.between_read_and_confirm: Callable[[], None] = lambda: None
        self._read_payloads: dict[str, bytes] = {}

    def _allowed_payloads(self, request: MatchRequest) -> dict[str, bytes]:
        """Opens every fixture; returns reference id -> payload for the allowed ones, or raises if unanswerable."""
        allowed = {}
        for reference_id in sorted(self.fixtures):
            result = self.store.open_for_match(reference_id, request, key=self.key, key_id=KEY_ID)
            if result.decision.allowed:
                allowed[reference_id] = result.payload
            elif result.decision.code not in _PER_REFERENCE_REFUSALS:
                raise StagingUnavailable(result.decision.code)
        return allowed

    def read_authorized(self, request: MatchRequest, *, max_references: int) -> list[AuthorizedReference]:
        allowed = self._allowed_payloads(request)
        if len(allowed) > max_references:
            raise StagingUnavailable("over_bound")  # never truncate: a dropped reference may be the rival
        self._read_payloads = allowed
        authorized = [
            AuthorizedReference(*self.fixtures[reference_id], np.frombuffer(payload, dtype="<f4"))
            for reference_id, payload in allowed.items()
        ]
        self.between_read_and_confirm()
        return authorized

    def confirm_still_authorized(self, request: MatchRequest, reference_ids: tuple[str, ...]) -> bool:
        try:
            allowed_now = self._allowed_payloads(request)
        except StagingUnavailable:
            return False
        # Same ids as listed AND as read (nothing removed or newly allowed), and every payload unchanged.
        return set(reference_ids) == set(self._read_payloads) and allowed_now == self._read_payloads


def _raw(path: Path, sql: str, params: tuple = ()) -> None:
    """Controlled fixture access that BYPASSES the library, to provision consents and apply stops."""
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute(sql, params)


def _reference_id(recording_id: str, person_id: str) -> str:
    return "vrr_" + recording_id[4:12] + person_id[4:12] + "0" * 16


def _binding(person_id: str, consent_id: str, recording_id: str) -> ReferenceBinding:
    reference_id = _reference_id(recording_id, person_id)
    return ReferenceBinding(reference_id, person_id, consent_id, "vri_" + reference_id[4:], recording_id, EXTRACTOR,
                            NOW_MS + 240 * HOUR_MS)


class Staging:
    """One store file with both people's consents, plus the helpers the scenarios need."""

    def __init__(self, tmp_path: Path) -> None:
        self.clock = FakeClock()
        self.authority = FakeTrustedSource(self.clock)
        self.path = tmp_path / "testonly-voice-reference-store.sqlite3"
        self.key = os.urandom(32)  # ephemeral TEST-ONLY key, never persisted
        initialize_reference_store(self.path, store_id=STORE_ID, trusted_source=self.authority, clock_ms=self.clock)
        purposes = f"{PURPOSE_RETAIN_REFERENCE},{PURPOSE_SUGGEST_FOR_HUMAN_REVIEW}"
        for consent_id, person_id in ((CONSENT_P, PERSON_P), (CONSENT_Q, PERSON_Q)):
            _raw(self.path, "INSERT INTO vrs_consents VALUES (?, ?, ?, ?, NULL)",
                 (consent_id, person_id, purposes, CONSENT_EXPIRES_MS))
        self.store = open_reference_store(self.path, store_id=STORE_ID, trusted_source=self.authority,
                                          clock_ms=self.clock)
        self.fixtures: dict[str, tuple[ReferenceBinding, SpanQuality]] = {}
        self.source = StagingStoreSource(self.store, self.key, self.fixtures)

    def retain(self, person_id: str, consent_id: str, recording_id: str, vector: list[float]) -> str:
        binding = _binding(person_id, consent_id, recording_id)
        payload = np.asarray(vector, dtype="<f4").tobytes()
        assert self.store.retain(binding, payload, key=self.key, key_id=KEY_ID).allowed
        self.fixtures[binding.reference_id] = (binding, CLEAN)
        return binding.reference_id

    def retain_two_people(self, q_voices: tuple[list[float], list[float]] = (Q_VOICE_1, Q_VOICE_2)) -> None:
        self.retain(PERSON_P, CONSENT_P, REC_P1, P_VOICE_1)
        self.retain(PERSON_P, CONSENT_P, REC_P2, P_VOICE_2)
        self.retain(PERSON_Q, CONSENT_Q, REC_Q1, q_voices[0])
        self.retain(PERSON_Q, CONSENT_Q, REC_Q2, q_voices[1])

    def apply_stop(self, sql: str, params: tuple = ()) -> None:
        """A stop applied to the live file and published by the authority together (controlled fixture)."""
        self.authority.publish_stop()
        _raw(self.path, sql, params)
        _raw(self.path, "UPDATE vrs_applied_checkpoint SET sequence = ?, digest = ?",
             (self.authority.latest.sequence, self.authority.latest.digest))

    def propose(self, slot: DiarizedSlotQuery | None = None) -> SpeakerNameCandidate:
        return propose_speaker_candidate(slot or current_slot(), self.source, enabled=True)


def current_slot(vector: list[float] = CURRENT_SLOT_LIKE_P, **changes: object) -> DiarizedSlotQuery:
    slot = DiarizedSlotQuery(recording_id=REC_CURRENT, label="B", speaker_id=SLOT_SPEAKER_ID, extractor=EXTRACTOR,
                             span=CLEAN, vector=vector)
    return replace(slot, **changes)


@pytest.fixture
def staging(tmp_path: Path):
    harness = Staging(tmp_path)
    yield harness
    harness.store.close()


def _no_name(result: SpeakerNameCandidate, code: str) -> None:
    assert (result.code, result.candidate_person_id) == (code, None)


# --- user-visible behavior through the existing store -----------------------------------------------------------

def test_two_confirmed_references_from_other_recordings_propose_that_person_for_review(staging):
    staging.retain_two_people()

    result = staging.propose()

    assert result == SpeakerNameCandidate("candidate", SLOT_SPEAKER_ID, PERSON_P)
    assert result.requires_human_confirmation is True and result.calibrated is False


def test_lookalike_rival_yields_no_name(staging):
    staging.retain_two_people(q_voices=(LOOKALIKE_Q_1, LOOKALIKE_Q_2))

    _no_name(staging.propose(), "no_match")


def test_stranger_far_from_every_reference_yields_no_name(staging):
    staging.retain_two_people()

    _no_name(staging.propose(current_slot(vector=[0, 0, 0, 0, 0, 1.0, 0.1, 0])), "no_match")


def test_a_single_reference_is_inadequate_evidence(staging):
    staging.retain(PERSON_P, CONSENT_P, REC_P1, P_VOICE_1)
    staging.retain(PERSON_Q, CONSENT_Q, REC_Q1, Q_VOICE_1)

    _no_name(staging.propose(), "no_match")


@pytest.mark.parametrize("span", [
    SpanQuality(speech_ms=6_000, overlap=True, noisy=False),
    SpanQuality(speech_ms=6_000, overlap=False, noisy=True),
    SpanQuality(speech_ms=2_999, overlap=False, noisy=False),
])
def test_ineligible_current_span_yields_no_name_and_opens_no_reference(staging, monkeypatch, span):
    staging.retain_two_people()
    monkeypatch.setattr(staging.source, "read_authorized", _must_not_be_called)

    _no_name(staging.propose(current_slot(span=span)), "query_not_eligible")


def test_revoked_consent_removes_that_persons_references(staging):
    staging.retain_two_people()
    staging.apply_stop("UPDATE vrs_consents SET revoked_at_ms = ? WHERE consent_id = ?", (NOW_MS, CONSENT_P))

    _no_name(staging.propose(), "no_match")


def test_missing_consent_removes_that_persons_references(staging):
    staging.retain_two_people()
    staging.apply_stop("DELETE FROM vrs_consents WHERE consent_id = ?", (CONSENT_P,))

    _no_name(staging.propose(), "no_match")


def test_one_ended_reference_leaves_too_little_support(staging):
    staging.retain_two_people()
    ended = _reference_id(REC_P2, PERSON_P)
    staging.apply_stop("INSERT INTO vrs_tombstones VALUES (?, 'unlinked', ?)", (ended, NOW_MS))

    _no_name(staging.propose(), "no_match")


def test_reference_from_the_current_recording_is_never_a_self_match(staging):
    staging.retain_two_people()

    # The current slot belongs to one of P's source recordings: the store refuses that reference (same_recording).
    _no_name(staging.propose(current_slot(recording_id=REC_P1)), "no_match")


def test_query_from_another_extractor_matches_nothing(staging):
    staging.retain_two_people()

    _no_name(staging.propose(current_slot(extractor=OTHER_EXTRACTOR)), "no_match")


@pytest.mark.parametrize("break_authority", [
    lambda authority: setattr(authority, "failure", TimeoutError("synthetic timeout")),
    lambda authority: setattr(authority, "lag_ms", MAX_TRUSTED_STAMP_AGE_MS + 1),
    lambda authority: authority.publish_stop(),  # published but never applied to the file
], ids=["unavailable", "stale", "store_behind"])
def test_missing_or_unproven_trusted_evidence_yields_no_candidate(staging, break_authority):
    staging.retain_two_people()
    break_authority(staging.authority)

    _no_name(staging.propose(), "references_unavailable")


@pytest.mark.parametrize("stop", [
    lambda s: s.apply_stop("UPDATE vrs_consents SET revoked_at_ms = ? WHERE consent_id = ?", (NOW_MS, CONSENT_P)),
    lambda s: s.apply_stop("INSERT INTO vrs_tombstones VALUES (?, 'erased', ?)",
                           (_reference_id(REC_Q1, PERSON_Q), NOW_MS)),  # a rival's reference counts too
    lambda s: s.authority.publish_stop(),
    # Not a stop: a rival reference that becomes eligible after the read must also withhold the name.
    lambda s: s.retain(PERSON_Q, CONSENT_Q, "rec_" + "b3" * 16, LOOKALIKE_Q_1),
], ids=["candidate_consent_revoked", "rival_reference_ended", "authority_advanced", "rival_newly_eligible"])
def test_change_between_read_and_release_withholds_the_candidate(staging, stop):
    staging.retain_two_people()
    staging.source.between_read_and_confirm = lambda: stop(staging)

    _no_name(staging.propose(), "authorization_not_confirmed")


def test_staging_adapter_refuses_rather_than_truncates_an_over_bound_set(staging):
    staging.retain_two_people()
    request = MatchRequest(PURPOSE_SUGGEST_FOR_HUMAN_REVIEW, REC_CURRENT, EXTRACTOR)

    with pytest.raises(StagingUnavailable):
        staging.source.read_authorized(request, max_references=3)


def test_disabled_by_default_reads_nothing(staging, monkeypatch):
    staging.retain_two_people()
    monkeypatch.setattr(staging.source, "read_authorized", _must_not_be_called)

    result = propose_speaker_candidate(current_slot(), staging.source)

    _no_name(result, "disabled")


def test_result_carries_only_the_candidate_id_and_review_flags(staging, caplog):
    staging.retain_two_people()
    slot = current_slot()
    caplog.set_level(logging.DEBUG)

    result = staging.propose(slot)

    assert [f.name for f in fields(result)] == [
        "code", "slot_speaker_id", "candidate_person_id", "requires_human_confirmation", "calibrated"]
    assert caplog.records == []
    for text in (repr(result), repr(slot), *(repr(item) for item in staging.source.read_authorized(
            MatchRequest(PURPOSE_SUGGEST_FOR_HUMAN_REVIEW, REC_CURRENT, EXTRACTOR), max_references=10))):
        assert "0.05" not in text and "0.02" not in text and "vector" not in text


# --- the snapshot contract: a source that breaks it is never trusted ----------------------------------------------

def _must_not_be_called(*_args, **_kwargs):
    raise AssertionError("references must not be read")


def _reference(owner: str, recording_id: str, vector: object, span: object = CLEAN,
               **binding_changes) -> AuthorizedReference:
    """A scripted reference of ``owner``; ``binding_changes`` may override any binding field, person_id included."""
    binding = _binding(owner, CONSENT_P if owner == PERSON_P else CONSENT_Q, recording_id)
    return AuthorizedReference(replace(binding, **binding_changes), span, vector)


GOOD_SNAPSHOT = [
    _reference(PERSON_P, REC_P1, P_VOICE_1), _reference(PERSON_P, REC_P2, P_VOICE_2),
    _reference(PERSON_Q, REC_Q1, Q_VOICE_1), _reference(PERSON_Q, REC_Q2, Q_VOICE_2),
]


class ScriptedSource:
    """TEST FAKE that returns a fixed answer; it authorizes nothing itself."""

    def __init__(self, answer: object, confirm: object = True) -> None:
        self.answer = answer
        self.confirm = confirm
        self.max_references: int | None = None
        self.confirmed_ids: tuple[str, ...] | None = None

    def read_authorized(self, request: MatchRequest, *, max_references: int) -> object:
        self.max_references = max_references
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def confirm_still_authorized(self, request: MatchRequest, reference_ids: tuple[str, ...]) -> object:
        self.confirmed_ids = reference_ids
        if isinstance(self.confirm, Exception):
            raise self.confirm
        return self.confirm


def test_scripted_good_snapshot_is_proposed_with_the_bounded_request():
    source = ScriptedSource(GOOD_SNAPSHOT)

    result = propose_speaker_candidate(current_slot(), source, enabled=True)

    assert (result.code, result.candidate_person_id) == ("candidate", PERSON_P)
    assert source.max_references == MAX_REFERENCES_PER_SNAPSHOT


def test_recheck_is_asked_for_the_whole_returned_set_rivals_included():
    source = ScriptedSource(list(reversed(GOOD_SNAPSHOT)))

    propose_speaker_candidate(current_slot(), source, enabled=True)

    assert source.confirmed_ids == tuple(sorted(item.binding.reference_id for item in GOOD_SNAPSHOT))


# A rival whose references sit about 18 degrees from P: scored, they block P's name (see the lookalike test).
LOOKALIKE_RIVAL = [_reference(PERSON_Q, REC_Q1, LOOKALIKE_Q_1), _reference(PERSON_Q, REC_Q2, LOOKALIKE_Q_2)]
SHORT_SPAN = SpanQuality(speech_ms=2_999, overlap=False, noisy=False)


@pytest.mark.parametrize("broken_rival", [
    [_reference(PERSON_Q, REC_Q1, [0.0] * 8), LOOKALIKE_RIVAL[1]],                          # zero vector
    [_reference(PERSON_Q, REC_Q1, [float("nan")] + LOOKALIKE_Q_1[1:]), LOOKALIKE_RIVAL[1]],
    [_reference(PERSON_Q, REC_Q1, [float("inf")] + LOOKALIKE_Q_1[1:]), LOOKALIKE_RIVAL[1]],
    [_reference(PERSON_Q, REC_Q1, LOOKALIKE_Q_1[:7]), LOOKALIKE_RIVAL[1]],                  # wrong dimension
    [_reference(PERSON_Q, REC_Q1, "not a vector"), LOOKALIKE_RIVAL[1]],
    [_reference(PERSON_Q, REC_Q1, np.asarray(LOOKALIKE_Q_1, dtype=object)), LOOKALIKE_RIVAL[1]],
    [_reference(PERSON_Q, REC_Q1, LOOKALIKE_Q_1, span=SHORT_SPAN), LOOKALIKE_RIVAL[1]],
    [_reference(PERSON_Q, REC_Q1, LOOKALIKE_Q_1, span=replace(CLEAN, overlap=True)), LOOKALIKE_RIVAL[1]],
    [_reference(PERSON_Q, REC_Q1, LOOKALIKE_Q_1, span=replace(CLEAN, noisy=True)), LOOKALIKE_RIVAL[1]],
], ids=["zero", "nan", "inf", "wrong_dimension", "string", "object_dtype", "short_span", "overlap", "noisy"])
def test_unusable_rival_reference_refuses_the_snapshot_before_scoring(monkeypatch, broken_rival):
    # Excluding this rival would leave P alone with two recordings, which the preview would propose.
    monkeypatch.setattr("agentch.voice_speaker_candidate.preview_voice_match", _must_not_be_called)
    source = ScriptedSource([*GOOD_SNAPSHOT[:2], *broken_rival])

    _no_name(propose_speaker_candidate(current_slot(), source, enabled=True), "references_unusable")
    assert source.confirmed_ids is None


def test_without_the_broken_reference_the_lookalike_rival_blocks_the_name():
    # Control for the test above: the same rival, fully usable, makes the preview abstain.
    source = ScriptedSource([*GOOD_SNAPSHOT[:2], *LOOKALIKE_RIVAL])

    _no_name(propose_speaker_candidate(current_slot(), source, enabled=True), "no_match")


def test_sample_the_preview_would_exclude_refuses_the_snapshot():
    # The same content confirmed for two people: the preview drops every copy, so the set was not scored whole.
    conflicting = _reference(PERSON_Q, "rec_" + "dd" * 16, P_VOICE_1)
    source = ScriptedSource([*GOOD_SNAPSHOT, conflicting])

    _no_name(propose_speaker_candidate(current_slot(), source, enabled=True), "references_unusable")
    assert source.confirmed_ids is None


def test_contract_break_wins_over_an_unusable_reference():
    answer = [_reference(PERSON_Q, REC_Q1, [0.0] * 8), *GOOD_SNAPSHOT, GOOD_SNAPSHOT[0]]

    _no_name(propose_speaker_candidate(current_slot(), ScriptedSource(answer), enabled=True), "references_invalid")


def test_thresholds_cannot_be_overridden():
    with pytest.raises(TypeError):
        propose_speaker_candidate(current_slot(), ScriptedSource(GOOD_SNAPSHOT), enabled=True, thresholds=None)


@pytest.mark.parametrize("answer", [
    [*GOOD_SNAPSHOT, _reference(PERSON_P, REC_CURRENT, P_VOICE_1)],                          # self-match
    [*GOOD_SNAPSHOT, _reference(PERSON_Q, "rec_" + "dd" * 16, Q_VOICE_1, extractor=OTHER_EXTRACTOR)],
    [*GOOD_SNAPSHOT, GOOD_SNAPSHOT[0]],                                                       # repeated id
    [*GOOD_SNAPSHOT, "not a reference"],
    [*GOOD_SNAPSHOT, _reference(PERSON_Q, "rec_" + "dd" * 16, Q_VOICE_1, person_id="Alice")],
    [*GOOD_SNAPSHOT, AuthorizedReference(_binding(PERSON_Q, CONSENT_Q, "rec_" + "dd" * 16), "clean", Q_VOICE_1)],
    GOOD_SNAPSHOT * (MAX_REFERENCES_PER_SNAPSHOT // len(GOOD_SNAPSHOT) + 1),                  # over the bound
    "not a sequence",
    None,
], ids=["self_match", "other_extractor", "repeated_id", "wrong_type", "bad_person_id", "bad_span", "over_bound",
        "string", "none"])
def test_contract_breaking_snapshot_is_refused_whole(answer):
    _no_name(propose_speaker_candidate(current_slot(), ScriptedSource(answer), enabled=True), "references_invalid")


@pytest.mark.parametrize("confirm", [False, 1, "yes", None, RuntimeError("synthetic")])
def test_anything_but_an_exact_true_recheck_withholds_the_candidate(confirm):
    result = propose_speaker_candidate(current_slot(), ScriptedSource(GOOD_SNAPSHOT, confirm), enabled=True)

    _no_name(result, "authorization_not_confirmed")


@pytest.mark.parametrize("enabled", [True, 1, "true"])
def test_only_a_literal_true_enables_the_flow(enabled):
    result = propose_speaker_candidate(current_slot(), ScriptedSource(GOOD_SNAPSHOT), enabled=enabled)

    assert result.code == ("candidate" if enabled is True else "disabled")


@pytest.mark.parametrize("changes", [
    {"recording_id": "recording-1"},
    {"label": "SPEAKER_00"},
    {"speaker_id": "spk_x"},
    {"vector": [0.0] * 8},
    {"vector": [1.0] * 7},
    {"span": "clean"},
])
def test_malformed_slot_fails_closed_before_any_read(changes):
    with pytest.raises(VoiceMatchInputError) as raised:
        propose_speaker_candidate(current_slot(**changes), ScriptedSource(_must_not_be_called), enabled=True)

    assert "1.0" not in str(raised.value)


def test_tuple_snapshot_with_float32_vectors_is_accepted():
    snapshot = tuple(
        AuthorizedReference(item.binding, item.span, np.asarray(item.vector, dtype=np.float32)) for item in GOOD_SNAPSHOT)

    result = propose_speaker_candidate(current_slot(), ScriptedSource(snapshot), enabled=True)

    assert result.candidate_person_id == PERSON_P


def test_review_scores_every_span_against_the_same_set_and_rechecks_the_whole_set_once():
    from agentch.voice_match_preview import QueryVoice
    from agentch.voice_speaker_candidate import match_recording_page

    source = ScriptedSource(GOOD_SNAPSHOT)
    a = QueryVoice(REC_CURRENT, EXTRACTOR, CLEAN, [1, 0, 0, 0, 0, 0, 0, 0])
    b = replace(a, vector=[0, 1, 0, 0, 0, 0, 0, 0])
    assert match_recording_page([a, b], source, enabled=True) == (PERSON_P, PERSON_Q)
    assert source.confirmed_ids == tuple(sorted(item.binding.reference_id for item in GOOD_SNAPSHOT))


def test_review_never_emits_a_page_of_names_when_consent_is_withdrawn_during_scoring():
    from agentch.voice_match_preview import QueryVoice
    from agentch.voice_speaker_candidate import _SnapshotRefused, match_recording_page

    a = QueryVoice(REC_CURRENT, EXTRACTOR, CLEAN, [1, 0, 0, 0, 0, 0, 0, 0])
    for confirm in (False, 1, RuntimeError("private detail")):
        source = ScriptedSource(GOOD_SNAPSHOT, confirm=confirm)
        with pytest.raises(_SnapshotRefused, match="authorization_not_confirmed"):
            match_recording_page([a, a], source, enabled=True)


def test_review_rejects_mixed_recording_or_model_before_opening_any_profile():
    from agentch.voice_match_preview import QueryVoice
    from agentch.voice_speaker_candidate import _SnapshotRefused, match_recording_page

    source = ScriptedSource(GOOD_SNAPSHOT)
    a = QueryVoice(REC_CURRENT, EXTRACTOR, CLEAN, [1, 0, 0, 0, 0, 0, 0, 0])
    with pytest.raises(_SnapshotRefused, match="disabled"):
        match_recording_page([a], source)
    for b in (replace(a, recording_id=REC_P1), replace(a, extractor=OTHER_EXTRACTOR)):
        with pytest.raises(VoiceMatchInputError):
            match_recording_page([a, b], source, enabled=True)
    assert source.max_references is None
