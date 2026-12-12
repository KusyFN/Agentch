"""SYNTHETIC-only tests for the voice reference reuse eligibility policy (agentch/voice_reference_eligibility.py).

Every id, consent, tombstone, ledger checkpoint and vector here is made up by hand. There is no audio, model,
database, file, key, network, real person or real ledger. The ledger evidence below only has the *shape* of
externally obtained evidence so that the policy's comparison can be exercised; it proves nothing about a real
ledger. Passing these tests says nothing about recognition accuracy: the synthetic vectors are chosen to be easy.
"""

from __future__ import annotations

import dataclasses

import pytest

from agentch.voice_match_preview import (
    MIN_SPEECH_MS,
    Confirmation,
    ConfirmedVoiceTemplate,
    ExtractorSpec,
    QueryVoice,
    SpanQuality,
    VoiceMatchPreview,
    preview_voice_match,
)
from agentch.voice_reference_eligibility import (
    ALLOWED,
    ENDED_REASONS,
    PROPOSED_MAX_REFERENCES_PER_PERSON,
    PROPOSED_MAX_REFERENCES_TOTAL,
    PURPOSE_RETAIN_REFERENCE,
    PURPOSE_SUGGEST_FOR_HUMAN_REVIEW,
    REFUSAL_CODES,
    EligibilityDecision,
    LedgerCheckpoint,
    LedgerFreshnessEvidence,
    MatchRequest,
    ReferenceBinding,
    ReferenceTombstone,
    ReuseConsent,
    ReuseEligibilityInputError,
    check_match,
    check_retain,
)

NOW_MS = 1_700_000_000_000
HOUR_MS = 3_600_000
DIM = 8
EXTRACTOR = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ab" * 16, dimension=DIM)
OTHER_EXTRACTOR = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="cd" * 16, dimension=DIM)
CLEAN = SpanQuality(speech_ms=MIN_SPEECH_MS, overlap=False, noisy=False)

PERSON = "per_" + "1" * 32
OTHER_PERSON = "per_" + "2" * 32
CONSENT = "vrc_" + "1" * 32
OTHER_CONSENT = "vrc_" + "2" * 32
REC_1 = "rec_" + "a1" * 16
REC_2 = "rec_" + "a2" * 16
REC_OTHER_1 = "rec_" + "b1" * 16
REC_OTHER_2 = "rec_" + "b2" * 16
REC_QUERY = "rec_" + "cc" * 16  # the third recording, never a reference source
REF_1 = "vrr_" + "1" * 32
REF_2 = "vrr_" + "2" * 32
REF_OTHER_1 = "vrr_" + "3" * 32
REF_OTHER_2 = "vrr_" + "4" * 32
SUGGEST = MatchRequest(PURPOSE_SUGGEST_FOR_HUMAN_REVIEW, REC_QUERY, EXTRACTOR)


def ref_id(n: int) -> str:
    return f"vrr_{n:032x}"


def rec_id(n: int) -> str:
    return f"rec_{n:032x}"


def person_id(n: int) -> str:
    return f"per_{n:032x}"


def reference(reference_id: str = REF_1, recording_id: str = REC_1, **changes: object) -> ReferenceBinding:
    base = ReferenceBinding(
        reference_id=reference_id,
        person_id=PERSON,
        consent_id=CONSENT,
        source_intent_id="vri_" + reference_id[4:],
        source_recording_id=recording_id,
        extractor=EXTRACTOR,
        audio_deadline_ms=NOW_MS + 240 * HOUR_MS,
    )
    return dataclasses.replace(base, **changes)


def consent(**changes: object) -> ReuseConsent:
    base = ReuseConsent(
        consent_id=CONSENT,
        subject_person_id=PERSON,
        purposes=frozenset({PURPOSE_RETAIN_REFERENCE, PURPOSE_SUGGEST_FOR_HUMAN_REVIEW}),
        expires_at_ms=NOW_MS + 24 * HOUR_MS,
        revoked_at_ms=None,
    )
    return dataclasses.replace(base, **changes)


def synthetic_external_checkpoint(read_at_ms: int = NOW_MS) -> LedgerFreshnessEvidence:
    """SYNTHETIC stand-in for evidence a caller would read from an external revocation authority.

    It is not a ledger and is not verified by anything; it only lets the policy's comparison run.
    """
    checkpoint = LedgerCheckpoint(sequence=7, digest="5e" * 32)
    return LedgerFreshnessEvidence(authoritative=checkpoint, authoritative_read_at_ms=read_at_ms, applied=checkpoint)


def tombstone(reference_id: str, reason: str = "unlinked") -> ReferenceTombstone:
    return ReferenceTombstone(reference_id=reference_id, reason=reason, ended_at_ms=NOW_MS - 1)  # type: ignore[arg-type]


def retain(ref: ReferenceBinding, given: object, *, live=(), tombstones=(), ledger: object = None, now_ms=NOW_MS):
    return check_retain(
        ref,
        given,
        live_references=list(live),
        tombstones=list(tombstones),
        ledger=synthetic_external_checkpoint(now_ms) if ledger is None else ledger,
        now_ms=now_ms,
    )


def match(ref: ReferenceBinding, given: object, *, request=SUGGEST, tombstones=(), ledger: object = None, now_ms=NOW_MS):
    return check_match(
        ref,
        given,
        request=request,
        tombstones=list(tombstones),
        ledger=synthetic_external_checkpoint(now_ms) if ledger is None else ledger,
        now_ms=now_ms,
    )


def refused(code: str) -> EligibilityDecision:
    assert code in REFUSAL_CODES
    return EligibilityDecision(allowed=False, code=code)


ALLOWED_DECISION = EligibilityDecision(allowed=True, code=ALLOWED)


# --- composition with the match preview: a confirmed opaque person in a third recording ----------------------

# Synthetic directions: the person lives near axis 0, the other person near axis 1, and the query near axis 0.
SYNTHETIC_VECTORS = {
    REF_1: [1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
    REF_2: [0.95, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
    REF_OTHER_1: [0.0, 1.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
    REF_OTHER_2: [0.0, 0.95, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
}
QUERY = QueryVoice(recording_id=REC_QUERY, extractor=EXTRACTOR, span=CLEAN, vector=[1.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0])


def kept_references() -> list[tuple[ReferenceBinding, ReuseConsent]]:
    """Two references of the person from two recordings, and two of another person, each with its own consent."""
    other_consent = consent(consent_id=OTHER_CONSENT, subject_person_id=OTHER_PERSON)
    return [
        (reference(REF_1, REC_1), consent()),
        (reference(REF_2, REC_2), consent()),
        (reference(REF_OTHER_1, REC_OTHER_1, person_id=OTHER_PERSON, consent_id=OTHER_CONSENT), other_consent),
        (reference(REF_OTHER_2, REC_OTHER_2, person_id=OTHER_PERSON, consent_id=OTHER_CONSENT), other_consent),
    ]


def suggest(
    kept: list[tuple[ReferenceBinding, ReuseConsent]], *, tombstones=(), now_ms=NOW_MS
) -> tuple[dict[str, str], VoiceMatchPreview]:
    """Runs the policy on every kept reference, then passes only allowed ones (with synthetic vectors) to the preview."""
    decisions = {ref.reference_id: match(ref, given, tombstones=tombstones, now_ms=now_ms) for ref, given in kept}
    templates = [
        ConfirmedVoiceTemplate(
            person_id=ref.person_id,
            recording_id=ref.source_recording_id,
            sample_id=ref.reference_id,
            confirmation=Confirmation.HUMAN_LINK,
            extractor=ref.extractor,
            span=CLEAN,
            vector=SYNTHETIC_VECTORS[ref.reference_id],
        )
        for ref, _ in kept
        if decisions[ref.reference_id].allowed
    ]
    return {key: decision.code for key, decision in decisions.items()}, preview_voice_match(QUERY, templates)


def test_two_confirmed_reference_recordings_suggest_the_opaque_person_in_a_third_recording():
    # Both of the person's references pass retain at the time they are kept.
    assert retain(reference(REF_1, REC_1), consent()) == ALLOWED_DECISION
    assert retain(reference(REF_2, REC_2), consent(), live=[reference(REF_1, REC_1)]) == ALLOWED_DECISION

    codes, result = suggest(kept_references())

    assert set(codes.values()) == {ALLOWED}  # the policy checked all four references, both of the person's included
    assert result.outcome == "candidate"
    assert result.candidate_person_id == PERSON
    assert result.top_support_recordings == 2
    # Only a proposal: an opaque id for a human to confirm, uncalibrated, with no name and no relabeling.
    assert result.requires_human_confirmation is True
    assert result.calibrated is False


def test_one_ended_reference_drops_support_below_the_preview_threshold_and_it_abstains():
    codes, result = suggest(kept_references(), tombstones=[tombstone(REF_2, "unlinked")])

    assert codes[REF_1] == ALLOWED
    assert codes[REF_2] == "reference_ended"
    assert result.outcome == "unknown"
    assert result.reason == "insufficient_support"
    assert result.candidate_person_id is None
    assert result.top_support_recordings == 1


def test_revoking_the_consent_refuses_both_references_and_the_preview_abstains():
    kept = [(ref, dataclasses.replace(given, revoked_at_ms=NOW_MS - 1) if ref.person_id == PERSON else given)
            for ref, given in kept_references()]

    codes, result = suggest(kept)

    assert codes[REF_1] == codes[REF_2] == "reuse_consent_revoked"
    assert codes[REF_OTHER_1] == codes[REF_OTHER_2] == ALLOWED
    assert result.outcome == "unknown"
    assert result.candidate_person_id is None


def test_after_the_revocation_is_recorded_as_tombstones_both_references_stay_ended():
    ended = [tombstone(REF_1, "consent_revoked"), tombstone(REF_2, "consent_revoked")]

    codes, result = suggest(kept_references(), tombstones=ended)

    assert codes[REF_1] == codes[REF_2] == "reference_ended"
    assert result.outcome == "unknown"
    assert result.candidate_person_id is None


def test_consent_expiry_refuses_from_the_expiry_instant_and_the_preview_abstains():
    expiry = consent().expires_at_ms
    kept = [pair for pair in kept_references() if pair[0].person_id == PERSON]

    before_codes, before = suggest(kept, now_ms=expiry - 1)
    at_codes, at = suggest(kept, now_ms=expiry)

    assert set(before_codes.values()) == {ALLOWED}
    assert before.outcome == "candidate"
    assert set(at_codes.values()) == {"reuse_consent_expired"}
    assert at.outcome == "unknown"
    assert at.reason == "no_eligible_templates"


# --- retain ---------------------------------------------------------------------------------------------------


class IntentRowWithConfirmConsent(dict):
    """The shape of a derivation grant: it confirms derivation consent only."""


@pytest.mark.parametrize(
    "given",
    [
        None,
        IntentRowWithConfirmConsent(intent_id="vri_" + "1" * 32, person_id=PERSON, confirm_consent=True),
        True,
        consent(subject_person_id=OTHER_PERSON),       # covers another person
        consent(consent_id=OTHER_CONSENT),             # not the consent this reference is bound to
        consent(purposes=frozenset({PURPOSE_SUGGEST_FOR_HUMAN_REVIEW})),  # does not list retention
        consent(expires_at_ms=True),                   # malformed record: refused, not repaired
    ],
    ids=["none", "intent_confirm_consent", "bare_true", "other_person", "other_consent", "no_retain_purpose", "malformed"],
)
def test_retain_without_a_matching_reuse_consent_is_refused(given):
    assert retain(reference(), given) == refused("reuse_consent_missing")


def test_retain_refuses_a_revoked_or_expired_consent():
    assert retain(reference(), consent(revoked_at_ms=NOW_MS)) == refused("reuse_consent_revoked")
    assert retain(reference(), consent(expires_at_ms=NOW_MS)) == refused("reuse_consent_expired")


def test_retain_refuses_a_second_reference_from_the_same_source_recording():
    existing = reference(REF_1, REC_1)

    assert retain(reference(REF_2, REC_1), consent(), live=[existing]) == refused("source_recording_already_used")


def test_retain_refuses_beyond_the_per_person_limit():
    live = [reference(ref_id(100 + n), rec_id(100 + n)) for n in range(PROPOSED_MAX_REFERENCES_PER_PERSON)]

    assert retain(reference(REF_1, REC_1), consent(), live=live[:-1]) == ALLOWED_DECISION
    assert retain(reference(REF_1, REC_1), consent(), live=live) == refused("person_reference_limit")


def test_retain_refuses_beyond_the_total_limit():
    live = [
        reference(ref_id(1000 + n), rec_id(1000 + n), person_id=person_id(1000 + n))
        for n in range(PROPOSED_MAX_REFERENCES_TOTAL)
    ]

    assert retain(reference(REF_1, REC_1), consent(), live=live[:-1]) == ALLOWED_DECISION
    assert retain(reference(REF_1, REC_1), consent(), live=live) == refused("total_reference_limit")


def test_retain_refuses_a_reference_id_that_is_already_live():
    assert retain(reference(REF_1, REC_2), consent(), live=[reference(REF_1, REC_1)]) == refused("reference_id_reused")


def test_retain_refuses_after_the_source_audio_deadline():
    assert retain(reference(audio_deadline_ms=NOW_MS), consent()) == refused("audio_expired")


# --- match ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("purpose", ["automatic_relabel", "link_speaker", "assign_task_owner", PURPOSE_RETAIN_REFERENCE])
def test_match_for_any_purpose_but_human_review_is_refused_even_if_consented(purpose):
    listed = consent(purposes=frozenset({PURPOSE_RETAIN_REFERENCE, PURPOSE_SUGGEST_FOR_HUMAN_REVIEW, purpose}))

    assert match(reference(), listed, request=dataclasses.replace(SUGGEST, purpose=purpose)) == refused(
        "purpose_not_permitted"
    )


def test_match_needs_the_consent_to_list_human_review():
    retain_only = consent(purposes=frozenset({PURPOSE_RETAIN_REFERENCE}))

    assert match(reference(), retain_only) == refused("reuse_consent_missing")


def test_match_refuses_another_extractor_and_the_source_recording():
    assert match(reference(), consent(), request=dataclasses.replace(SUGGEST, query_extractor=OTHER_EXTRACTOR)) == refused(
        "extractor_mismatch"
    )
    assert match(reference(), consent(), request=dataclasses.replace(SUGGEST, query_recording_id=REC_1)) == refused(
        "same_recording"
    )


def test_match_refuses_revoked_and_exactly_expired_consent():
    assert match(reference(), consent(revoked_at_ms=NOW_MS - 1)) == refused("reuse_consent_revoked")
    assert match(reference(), consent(expires_at_ms=NOW_MS)) == refused("reuse_consent_expired")


def test_routine_audio_expiry_always_refuses_because_no_retention_exception_exists():
    assert match(reference(audio_deadline_ms=NOW_MS), consent()) == refused("audio_expired")
    assert match(reference(audio_deadline_ms=NOW_MS + 1), consent()) == ALLOWED_DECISION


# --- ended references -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("reason", ENDED_REASONS)
def test_every_tombstone_reason_ends_the_reference_at_both_stages(reason):
    ended = [tombstone(REF_1, reason)]

    assert retain(reference(), consent(), tombstones=ended) == refused("reference_ended")
    assert match(reference(), consent(), tombstones=ended) == refused("reference_ended")


def test_a_relink_and_a_new_consent_do_not_revive_an_ended_reference():
    # The slot was unlinked, then relinked to the same person, who gave a new consent. The old id stays ended.
    renewed_consent = consent(consent_id=OTHER_CONSENT, expires_at_ms=NOW_MS + 48 * HOUR_MS)
    same_reference_rebound = reference(consent_id=OTHER_CONSENT)

    assert match(same_reference_rebound, renewed_consent, tombstones=[tombstone(REF_1, "unlinked")]) == refused(
        "reference_ended"
    )


def test_an_admin_erasure_ends_the_reference_before_the_audio_deadline():
    assert match(reference(), consent(), tombstones=[tombstone(REF_1, "erased")]) == refused("reference_ended")


def test_a_tombstone_of_another_reference_does_not_affect_this_one():
    assert match(reference(REF_1), consent(), tombstones=[tombstone(REF_2, "erased")]) == ALLOWED_DECISION


def test_an_ended_reference_listed_as_live_is_an_inconsistent_snapshot():
    with pytest.raises(ReuseEligibilityInputError):
        retain(reference(REF_2, REC_2), consent(), live=[reference(REF_1, REC_1)], tombstones=[tombstone(REF_1)])


# --- ledger freshness fails closed ------------------------------------------------------------------------------

AUTHORITY = LedgerCheckpoint(sequence=9, digest="9a" * 32)
LAGGING = LedgerCheckpoint(sequence=8, digest="8a" * 32)
SAME_SEQUENCE_OTHER_STATE = LedgerCheckpoint(sequence=9, digest="9b" * 32)


@pytest.mark.parametrize(
    "ledger",
    [
        object(),  # no evidence of the expected type
        True,  # a bare "verified" flag is not evidence
        {"ledger_verified": True},
        LedgerFreshnessEvidence(authoritative=AUTHORITY, authoritative_read_at_ms=NOW_MS, applied=LAGGING),
        LedgerFreshnessEvidence(authoritative=AUTHORITY, authoritative_read_at_ms=NOW_MS, applied=SAME_SEQUENCE_OTHER_STATE),
        # An old pair that still agrees with itself, e.g. both restored from one backup.
        LedgerFreshnessEvidence(authoritative=AUTHORITY, authoritative_read_at_ms=NOW_MS - 1, applied=AUTHORITY),
        LedgerFreshnessEvidence(authoritative=AUTHORITY, authoritative_read_at_ms=NOW_MS + 1, applied=AUTHORITY),
        LedgerFreshnessEvidence(
            authoritative=LedgerCheckpoint(sequence=9, digest="not-a-digest"),
            authoritative_read_at_ms=NOW_MS,
            applied=LedgerCheckpoint(sequence=9, digest="not-a-digest"),
        ),
    ],
    ids=["object", "bare_true", "verified_dict", "lagging", "diverged", "stale_pair", "future_read", "malformed"],
)
def test_without_current_external_ledger_evidence_both_stages_are_refused(ledger):
    assert retain(reference(), consent(), ledger=ledger) == refused("ledger_not_current")
    assert match(reference(), consent(), ledger=ledger) == refused("ledger_not_current")


def test_missing_ledger_evidence_is_refused_before_anything_else():
    # Even an ended reference with a revoked consent reports the ledger first: nothing else can be trusted.
    assert check_match(
        reference(), consent(revoked_at_ms=NOW_MS - 1), request=SUGGEST, tombstones=[tombstone(REF_1)], ledger=None,
        now_ms=NOW_MS,
    ) == refused("ledger_not_current")


# --- outputs and inputs carry nothing identifying ----------------------------------------------------------------


def test_policy_records_have_no_name_text_or_vector_fields():
    forbidden = {"name", "display_name", "label", "text", "vector", "embedding", "score", "path", "audio"}
    for record in (ReferenceBinding, ReuseConsent, ReferenceTombstone, LedgerCheckpoint, LedgerFreshnessEvidence,
                   MatchRequest, EligibilityDecision):
        assert forbidden.isdisjoint(field.name for field in dataclasses.fields(record)), record.__name__


def test_decisions_carry_only_allowed_and_a_fixed_code():
    decisions = [
        match(reference(), consent()),
        match(reference(), None),
        retain(reference(), consent(), tombstones=[tombstone(REF_1)]),
        match(reference(), consent(), ledger=object()),
    ]
    for decision in decisions:
        assert [field.name for field in dataclasses.fields(decision)] == ["allowed", "code"]
        assert decision.code == ALLOWED or decision.code in REFUSAL_CODES
        assert REF_1 not in repr(decision) and PERSON not in repr(decision)


def test_input_order_does_not_change_the_decision():
    ended = [tombstone(REF_2, "erased"), tombstone(REF_OTHER_1, "unlinked")]
    first = match(reference(REF_2, REC_2), consent(), tombstones=ended)
    second = match(reference(REF_2, REC_2), consent(), tombstones=list(reversed(ended)))

    assert first == second == refused("reference_ended")


@pytest.mark.parametrize(
    "changes",
    [
        {"reference_id": "vrr_secret"},
        {"person_id": "Alice"},
        {"source_intent_id": "vri_" + "z" * 32},
        {"source_recording_id": "rec_query"},
        {"audio_deadline_ms": -1},
        {"extractor": "synthetic.voice.v1"},
    ],
)
def test_malformed_references_raise_without_echoing_values(changes):
    with pytest.raises(ReuseEligibilityInputError) as caught:
        match(reference(**changes), consent())

    for value in changes.values():
        assert str(value) not in str(caught.value)


def test_malformed_requests_and_clock_raise():
    with pytest.raises(ReuseEligibilityInputError):
        match(reference(), consent(), request=dataclasses.replace(SUGGEST, query_recording_id="rec_x"))
    with pytest.raises(ReuseEligibilityInputError):
        check_match(reference(), consent(), request=SUGGEST, tombstones=[], ledger=synthetic_external_checkpoint(),
                    now_ms=True)
