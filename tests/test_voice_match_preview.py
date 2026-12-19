"""Offline, synthetic tests for the voice-match preview (agentch/voice_match_preview.py).

Every vector is a hand-made synthetic direction in a tiny space. No audio, model, extractor,
database, network or real person. Passing these tests says nothing about accuracy on real voices.
"""

from __future__ import annotations

import dataclasses
import math
import random

import numpy as np
import pytest

from agentch.voice_match_preview import (
    MAX_DIMENSION,
    MAX_TEMPLATES,
    MIN_SPEECH_MS,
    Confirmation,
    ConfirmedVoiceTemplate,
    ExtractorSpec,
    MatchThresholds,
    QueryVoice,
    SpanQuality,
    VoiceMatchInputError,
    preview_voice_match,
)

DIM = 8
EXTRACTOR = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ab" * 16, dimension=DIM)
ALPHA = "per_" + "a" * 32
BETA = "per_" + "b" * 32
GAMMA = "per_" + "c" * 32
QUERY_REC = "rec_query"
CLEAN = SpanQuality(speech_ms=MIN_SPEECH_MS, overlap=False, noisy=False)


def axis(*weights: float) -> list[float]:
    vector = [0.0] * DIM
    vector[: len(weights)] = weights
    return vector


def query(vector: list[float] | None = None, **changes: object) -> QueryVoice:
    base = QueryVoice(recording_id=QUERY_REC, extractor=EXTRACTOR, span=CLEAN, vector=axis(1.0, 0.0, 0.1) if vector is None else vector)
    return dataclasses.replace(base, **changes)


def template(person: str, recording: str, vector: list[float], sample: str, **changes: object):
    base = ConfirmedVoiceTemplate(
        person_id=person,
        recording_id=recording,
        sample_id=sample,
        confirmation=Confirmation.HUMAN_LINK,
        extractor=EXTRACTOR,
        span=CLEAN,
        vector=vector,
    )
    return dataclasses.replace(base, **changes)


def two_people() -> list[ConfirmedVoiceTemplate]:
    """Alpha lives on axis 0 and Beta on axis 1, each confirmed in two other recordings."""
    return [
        template(ALPHA, "rec_a1", axis(1.0), "a1"),
        template(ALPHA, "rec_a2", axis(0.95, 0.0, 0.0, 0.1), "a2"),
        template(BETA, "rec_b1", axis(0.0, 1.0), "b1"),
        template(BETA, "rec_b2", axis(0.0, 0.95, 0.0, 0.1), "b2"),
    ]


# --- two people, unknown speaker, flags -------------------------------------------------------


def test_query_close_to_one_confirmed_person_is_only_a_proposal():
    result = preview_voice_match(query(), two_people())

    assert result.outcome == "candidate"
    assert result.reason == "passed_all_gates"
    assert result.candidate_person_id == ALPHA
    assert result.top_support_recordings == 2
    assert result.eligible_people == 2
    assert result.requires_human_confirmation is True
    assert result.calibrated is False


def test_stranger_far_from_everyone_is_unknown_not_nearest_person():
    result = preview_voice_match(query(axis(0.0, 0.0, 0.0, 0.0, 1.0)), two_people())

    assert (result.outcome, result.reason, result.candidate_person_id) == ("unknown", "below_similarity_threshold", None)


@pytest.mark.parametrize(
    "span",
    [
        SpanQuality(speech_ms=MIN_SPEECH_MS, overlap=True, noisy=False),
        SpanQuality(speech_ms=MIN_SPEECH_MS, overlap=False, noisy=True),
        SpanQuality(speech_ms=MIN_SPEECH_MS - 1, overlap=False, noisy=False),
    ],
    ids=["overlap", "noisy", "too_short"],
)
def test_ineligible_query_span_abstains_without_scores(span):
    result = preview_voice_match(query(span=span), two_people())

    assert result.outcome == "unknown"
    assert result.reason == "query_span_not_eligible"
    assert result.candidate_person_id is None
    assert result.top_similarity is None and result.margin is None


def test_overlapped_or_noisy_templates_are_not_enrollment_evidence():
    flagged = SpanQuality(speech_ms=60_000, overlap=True, noisy=False)
    templates = [template(ALPHA, f"rec_{i}", axis(1.0), f"s{i}", span=flagged) for i in range(3)]

    result = preview_voice_match(query(), templates)

    assert result.reason == "no_eligible_templates"
    assert dict(result.excluded) == {"span_not_eligible": 3}


# --- exclusions -------------------------------------------------------------------------------


def test_templates_from_the_query_recording_never_count():
    same = [template(ALPHA, QUERY_REC, axis(1.0, 0.0, 0.1), f"q{i}") for i in range(3)]
    one_other = [template(ALPHA, "rec_a1", axis(1.0), "a1")]

    result = preview_voice_match(query(), same + one_other)

    assert result.reason == "insufficient_support"
    assert result.top_support_recordings == 1
    assert dict(result.excluded) == {"same_recording_as_query": 3}


@pytest.mark.parametrize(
    "other",
    [
        ExtractorSpec(namespace="synthetic.voice.v2", fingerprint="ab" * 16, dimension=DIM),
        ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="cd" * 16, dimension=DIM),
        ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ab" * 16, dimension=DIM + 1),
    ],
    ids=["namespace", "fingerprint", "dimension"],
)
def test_templates_from_another_extractor_are_excluded(other):
    templates = [
        template(ALPHA, "rec_a1", [1.0] + [0.0] * (other.dimension - 1), "a1", extractor=other),
        template(ALPHA, "rec_a2", [1.0] + [0.0] * (other.dimension - 1), "a2", extractor=other),
    ]

    result = preview_voice_match(query(), templates)

    assert result.reason == "no_eligible_templates"
    assert dict(result.excluded) == {"extractor_mismatch": 2}


def test_match_suggestions_are_never_used_as_enrollment_examples():
    suggested = [
        template(ALPHA, f"rec_s{i}", axis(1.0, 0.0, 0.1), f"s{i}", confirmation=Confirmation.MATCH_SUGGESTION)
        for i in range(4)
    ]

    result = preview_voice_match(query(), suggested)

    assert result.outcome == "unknown"
    assert dict(result.excluded) == {"not_human_confirmed": 4}


# --- bad vectors ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "vector",
    [
        axis(math.nan, 1.0),
        axis(math.inf, 1.0),
        [0.0] * DIM,
        [1e-9] * DIM,
        axis(1.0)[:-1],
        axis(1e7),
        [[1.0] * DIM],
        "not a vector",
        [None] * DIM,
    ],
    ids=["nan", "inf", "zero", "near_zero", "short", "huge", "2d", "string", "none"],
)
def test_bad_template_vectors_are_excluded_and_bad_query_vectors_fail_closed(vector):
    templates = two_people() + [template(BETA, "rec_bad", vector, "bad")]

    result = preview_voice_match(query(), templates)
    assert result.candidate_person_id == ALPHA
    assert dict(result.excluded) == {"invalid_vector": 1}

    with pytest.raises(VoiceMatchInputError) as error:
        preview_voice_match(query(vector=vector), two_people())
    assert "query.vector" in str(error.value)


# --- competition, support, duplicates ---------------------------------------------------------


def test_two_close_people_are_ambiguous():
    templates = two_people() + [
        template(BETA, "rec_b3", axis(0.98, 0.2), "b3"),
        template(BETA, "rec_b4", axis(0.98, 0.2, 0.0, 0.05), "b4"),
    ]
    templates = [t for t in templates if t.sample_id not in {"b1", "b2"}]

    result = preview_voice_match(query(), templates)

    assert result.outcome == "unknown"
    assert result.reason == "margin_below_threshold"
    assert result.candidate_person_id is None


def test_exact_tie_is_unknown_in_any_input_order():
    templates = [
        template(ALPHA, "rec_a1", axis(1.0, 0.5), "a1"),
        template(ALPHA, "rec_a2", axis(1.0, 0.0, 0.5), "a2"),
        template(BETA, "rec_b1", axis(1.0, -0.5), "b1"),
        template(BETA, "rec_b2", axis(1.0, 0.0, -0.5), "b2"),
    ]
    results = {preview_voice_match(query(axis(1.0)), order) for order in (templates, templates[::-1])}

    assert len(results) == 1
    (result,) = results
    assert (result.reason, result.margin, result.candidate_person_id) == ("margin_below_threshold", 0.0, None)


def test_a_rival_with_too_little_support_still_blocks_a_near_tie():
    templates = two_people() + [template(GAMMA, "rec_c1", axis(1.0, 0.18, 0.0), "c1")]

    result = preview_voice_match(query(), templates)

    assert result.reason == "margin_below_threshold"


def test_many_clips_or_copies_from_one_recording_are_one_vote():
    copies = [template(ALPHA, "rec_a1", axis(1.0), "a1") for _ in range(5)]
    clips = [template(ALPHA, "rec_a1", axis(1.0, 0.0, 0.0, 0.01 * i), f"clip{i}") for i in range(1, 5)]

    result = preview_voice_match(query(), copies + clips)

    assert result.reason == "insufficient_support"
    assert result.top_support_recordings == 1
    assert dict(result.excluded) == {"duplicate_sample": 4}


def test_one_sample_copied_into_two_recordings_does_not_add_support():
    templates = [
        template(ALPHA, "rec_a1", axis(1.0), "a1"),
        template(ALPHA, "rec_a2", axis(2.0), "a1-copy"),  # same direction after normalization
    ]

    result = preview_voice_match(query(), templates)

    assert result.reason == "insufficient_support"
    assert dict(result.excluded) == {"duplicate_sample": 1}


def test_a_sample_confirmed_for_two_people_is_dropped_for_both():
    templates = two_people() + [
        template(ALPHA, "rec_x", axis(1.0, 0.0, 0.1), "shared"),
        template(BETA, "rec_y", axis(0.0, 1.0, 0.3), "shared"),
    ]

    result = preview_voice_match(query(), templates)

    assert result.candidate_person_id == ALPHA
    assert result.top_support_recordings == 2
    assert dict(result.excluded) == {"conflicting_sample": 2}


# --- thresholds -------------------------------------------------------------------------------


def edge_templates() -> list[ConfirmedVoiceTemplate]:
    """Against query axis(1.0): Alpha scores exactly 0.8, Beta exactly 0.6 (3-4-5 triangles)."""
    return [
        template(ALPHA, "rec_a1", axis(0.8, 0.6), "a1"),
        template(ALPHA, "rec_a2", axis(0.8, 0.0, 0.6), "a2"),
        template(BETA, "rec_b1", axis(0.6, 0.8), "b1"),
        template(BETA, "rec_b2", axis(0.6, 0.0, 0.8), "b2"),
    ]


def test_scores_exactly_at_thresholds_pass():
    thresholds = MatchThresholds(min_similarity=0.8, min_margin=0.2, min_support_recordings=2)

    result = preview_voice_match(query(axis(1.0)), edge_templates(), thresholds)

    assert (result.outcome, result.top_similarity, result.margin) == ("candidate", 0.8, 0.2)


@pytest.mark.parametrize(
    ("thresholds", "reason"),
    [
        (MatchThresholds(min_similarity=0.800001, min_margin=0.2), "below_similarity_threshold"),
        (MatchThresholds(min_similarity=0.8, min_margin=0.200001), "margin_below_threshold"),
        (MatchThresholds(min_similarity=0.8, min_margin=0.2, min_support_recordings=3), "insufficient_support"),
    ],
)
def test_scores_just_short_of_a_threshold_are_unknown(thresholds, reason):
    result = preview_voice_match(query(axis(1.0)), edge_templates(), thresholds)

    assert (result.outcome, result.reason, result.candidate_person_id) == ("unknown", reason, None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_similarity": 0.0},
        {"min_similarity": 1.01},
        {"min_similarity": math.nan},
        {"min_margin": 0.0},
        {"min_margin": True},
        {"min_support_recordings": 0},
        {"min_support_recordings": 2.0},
        {"min_support_recordings": MAX_TEMPLATES + 1},
    ],
)
def test_invalid_thresholds_are_rejected(kwargs):
    with pytest.raises(VoiceMatchInputError):
        MatchThresholds(**kwargs)


# --- determinism, bounds, privacy -------------------------------------------------------------


def test_result_does_not_depend_on_template_order():
    templates = two_people() + [
        template(ALPHA, "rec_a3", axis(0.9, 0.1, 0.2), "a3"),
        # Same sample id stored twice with different vectors: neither copy is trusted.
        template(ALPHA, "rec_a4", axis(0.7, 0.3), "a3"),
    ]
    expected = preview_voice_match(query(), templates)
    assert dict(expected.excluded) == {"conflicting_sample": 2}
    shuffler = random.Random(66)
    for _ in range(20):
        shuffled = templates[:]
        shuffler.shuffle(shuffled)
        assert preview_voice_match(query(), shuffled) == expected


def test_too_many_templates_fail_closed():
    templates = [template(ALPHA, f"rec_{i}", axis(1.0), f"s{i}") for i in range(MAX_TEMPLATES + 1)]
    with pytest.raises(VoiceMatchInputError, match="at most"):
        preview_voice_match(query(), templates)


@pytest.mark.parametrize(
    "bad",
    [
        {"person_id": "Alice"},
        {"person_id": "per_" + "A" * 32},
        {"recording_id": ""},
        {"recording_id": "rec/../x"},
        {"sample_id": "x" * 129},
        {"confirmation": "human_link"},
        {"span": SpanQuality(speech_ms=True, overlap=False, noisy=False)},
        {"span": SpanQuality(speech_ms=-1, overlap=False, noisy=False)},
        {"span": SpanQuality(speech_ms=MIN_SPEECH_MS, overlap=0, noisy=False)},
        {"extractor": ExtractorSpec(namespace="v1", fingerprint="AB" * 16, dimension=DIM)},
        {"extractor": ExtractorSpec(namespace="v1", fingerprint="ab" * 16, dimension=MAX_DIMENSION + 1)},
        {"extractor": ExtractorSpec(namespace="v1", fingerprint="ab" * 16, dimension=1)},
    ],
)
def test_malformed_template_structure_fails_closed(bad):
    with pytest.raises(VoiceMatchInputError):
        preview_voice_match(query(), [template(ALPHA, "rec_a1", axis(1.0), "a1", **bad)])


def test_feature_values_never_appear_in_repr_errors_or_results():
    marker = 0.123456789
    secret = axis(marker, 0.987654321)
    query_voice = query(secret)
    stored = template(ALPHA, "rec_a1", secret, "a1")

    assert "0.123" not in repr(query_voice) and "0.123" not in repr(stored)
    result = preview_voice_match(query_voice, [stored])
    assert "0.123" not in repr(result) and "0.987" not in repr(result)
    with pytest.raises(VoiceMatchInputError) as error:
        preview_voice_match(query(secret + [math.nan]), [stored])
    assert "0.123" not in str(error.value)


def test_numpy_float32_vectors_are_accepted():
    templates = [dataclasses.replace(t, vector=np.asarray(t.vector, dtype=np.float32)) for t in two_people()]

    result = preview_voice_match(query(np.asarray(axis(1.0, 0.0, 0.1), dtype=np.float32)), templates)

    assert result.candidate_person_id == ALPHA


def test_oversized_number_and_nonreal_vectors_fail_cleanly():
    with pytest.raises(VoiceMatchInputError):
        MatchThresholds(min_similarity=10**500)
    for v in (axis(10**500), axis("1"), np.asarray(axis(1.0), dtype=complex), [0.0] * 100_000):
        with pytest.raises(VoiceMatchInputError):
            preview_voice_match(query(v), two_people())


def test_equal_scores_abstain_even_if_requested_margin_rounds_to_zero():
    result = preview_voice_match(
        query(axis(1.0, 1.0)), two_people(),
        MatchThresholds(min_similarity=0.5, min_margin=1e-10, min_support_recordings=1),
    )
    assert result.candidate_person_id is None
    assert result.reason == "margin_below_threshold"


def test_conflicting_vector_for_the_same_sample_never_depends_on_order():
    refs = [
        template(ALPHA, "rec_a1", axis(1.0), "same-id"),
        template(ALPHA, "rec_a2", axis(1.0, 0.0, 0.15), "same-id"),
        template(ALPHA, "rec_a3", axis(0.94, 0.0, 0.27), "separate"),
    ]
    forward = preview_voice_match(query(), refs)
    backward = preview_voice_match(query(), list(reversed(refs)))
    assert forward == backward
    assert forward.reason == "insufficient_support"
    assert dict(forward.excluded) == {"conflicting_sample": 2}


def test_automatic_review_withholds_a_lookalike_when_only_the_wrong_person_is_enrolled():
    from agentch.voice_match_preview import preview_recording_match

    references = two_people()[:2]
    similar_voice = query(axis(0.94, 0.34))
    assert preview_voice_match(similar_voice, references).candidate_person_id == ALPHA
    result = preview_recording_match(similar_voice, references)
    assert (result.candidate_person_id, result.reason) == (None, "outside_reference_agreement")


def test_automatic_review_never_uses_inconsistent_examples_to_lower_the_similarity_bar():
    from agentch.voice_match_preview import preview_recording_match

    references = [
        template(ALPHA, "rec_1", axis(0.8, 0.6), "first"),
        template(ALPHA, "rec_2", axis(0.8, -0.6), "second"),
    ]
    assert preview_voice_match(query(axis(1)), references).candidate_person_id == ALPHA
    result = preview_recording_match(query(axis(1)), references)
    assert result.outcome == "unknown" and result.reason == "outside_reference_agreement"


def test_automatic_review_uses_one_direction_per_recording_and_keeps_other_people_in_competition():
    from agentch.voice_match_preview import preview_recording_match

    references = [
        template(ALPHA, "rec_1", axis(0.8, 0.6), "first"),
        template(ALPHA, "rec_1", axis(0.8, -0.6), "second"),
        template(ALPHA, "rec_2", axis(1, 0.1), "third"),
        template(ALPHA, "rec_3", axis(1, -0.1), "fourth"),
    ]
    result = preview_recording_match(query(axis(1)), references)
    assert result.candidate_person_id == ALPHA
    assert result.top_support_recordings == 3 and result.requires_human_confirmation
    assert result == preview_recording_match(query(axis(1)), references[::-1])
    assert preview_recording_match(query(axis(0.95, 0.31)), references).outcome == "unknown"
    references.append(template(BETA, "rec_4", axis(1, 0.2), "rival"))
    assert preview_recording_match(query(axis(1)), references).reason == "margin_below_threshold"
