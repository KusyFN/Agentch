"""Offline voice-match *preview* against human-confirmed people (Issue #66).

Pure in-process functions. The operator pilot passes already-extracted feature vectors.
Neither preview writes links, labels, profiles or task assignments.

Inputs
------
* one :class:`QueryVoice`: the vector of one speech span from the recording being reviewed;
* up to :data:`MAX_TEMPLATES` :class:`ConfirmedVoiceTemplate` values: vectors of spans whose slot a
  human explicitly linked to a person (the #68 link endpoint). A template whose
  ``confirmation`` is anything other than :attr:`Confirmation.HUMAN_LINK` is excluded, so an earlier
  match suggestion can never be fed back as an enrollment example.

Eligibility (templates failing these are excluded and only counted, never scored)
-----------------------------------------------------------------------------------
* same extractor: ``namespace``, ``fingerprint`` and ``dimension`` equal to the query's;
* a different recording from the query (a recording is never matched against itself);
* a clean span: at least :data:`MIN_SPEECH_MS` of speech, no overlap flag, no noise flag;
* a finite vector of the declared dimension, components within :data:`MAX_ABS_COMPONENT` and a
  norm of at least :data:`MIN_VECTOR_NORM` (zero or near-zero vectors carry no direction);
* a sample used only once: the same ``sample_id`` or the same normalized vector confirmed for two
  different people, or the same sample ID with different vectors, is contradictory and excludes
  every copy; consistent repeats for one person count once.

Scoring and decision
--------------------
Vectors are L2-normalized. Per person, templates from the same source recording are averaged into
one direction, so many clips of one meeting form one vote. The person's score is the mean cosine
similarity of the query to those per-recording directions, and ``support`` is the number of
distinct source recordings. Scores are rounded to :data:`SCORE_DECIMALS` places before every
comparison, so threshold edges do not depend on float summation order.

The result is ``candidate`` only if *all* hold; otherwise ``unknown`` (open-set abstention):

* the query span itself is eligible;
* top-1 score >= ``min_similarity`` (absolute: a stranger should not become the nearest person);
* top-1 support >= ``min_support_recordings``;
* top-1 score minus the runner-up score (or 0.0 when there is no runner-up, or it is negative)
  >= ``min_margin``. Every eligible person competes as a runner-up, including people whose own
  support is too low, so a near tie is ``unknown`` even though ordering is deterministic.

Thresholds (:class:`MatchThresholds`) are explicit, provisional and **not calibrated**. A
``candidate`` is a proposal for a human to check and confirm through the normal link operation; it
is never a confirmed link, label, display name or task owner.

Privacy: vectors are excluded from ``repr`` and never appear in errors or results. Results carry
only an opaque ``person_id``, rounded scores and counts. There are no names, speaker labels or
aliases among the inputs, so nothing can be inferred from "A"/"B" letters or display names.
Malformed or over-limit structure raises :class:`VoiceMatchInputError` (fail closed).
"""

from __future__ import annotations

import enum
import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from agentch.people import PERSON_ID_PATTERN

MIN_DIMENSION = 2
MAX_DIMENSION = 1024
MAX_TEMPLATES = 2000
MAX_ID_LENGTH = 128
MAX_SPAN_MS = 3_600_000  # one hour: a single span longer than this is a caller bug
MIN_SPEECH_MS = 3_000  # shorter spans give unstable speaker vectors
MAX_ABS_COMPONENT = 1e6  # keeps the squared norm far from float64 overflow
MIN_VECTOR_NORM = 1e-6
SCORE_DECIMALS = 6

# Provisional, uncalibrated defaults. They must be re-derived from labeled Japanese recordings with
# realistic noise before any live use; see docs/voice-match-preview.md.
PROVISIONAL_MIN_SIMILARITY = 0.75
PROVISIONAL_MIN_MARGIN = 0.10
PROVISIONAL_MIN_SUPPORT_RECORDINGS = 2

_PERSON_ID = re.compile(PERSON_ID_PATTERN)
_OPAQUE_ID = re.compile(r"^[A-Za-z0-9_.:-]+$")
_FINGERPRINT = re.compile(r"^[0-9a-f]{16,128}$")


class VoiceMatchInputError(ValueError):
    """Malformed or over-limit input. Messages name the field, never a feature value."""


class Confirmation(enum.Enum):
    """Where a template's person assignment came from. Only HUMAN_LINK is eligible."""

    HUMAN_LINK = "human_link"  # an admin linked this exact slot to the person (#68)
    MATCH_SUGGESTION = "match_suggestion"  # output of this or any matcher: never enrollment evidence


@dataclass(frozen=True)
class ExtractorSpec:
    """Identity of the vector extractor. Vectors from different extractors are not comparable."""

    namespace: str  # e.g. "agentch.voice.v1"; opaque, compared exactly
    fingerprint: str  # lowercase hex digest of the model file, compared exactly
    dimension: int


@dataclass(frozen=True)
class SpanQuality:
    """Caller-supplied facts about the speech span the vector was extracted from."""

    speech_ms: int
    overlap: bool  # another speaker was active in the span
    noisy: bool  # the caller's own noise / music / low-SNR flag


@dataclass(frozen=True)
class QueryVoice:
    recording_id: str
    extractor: ExtractorSpec
    span: SpanQuality
    vector: Sequence[float] | np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True)
class ConfirmedVoiceTemplate:
    person_id: str
    recording_id: str
    sample_id: str  # unique id of the source span; repeats are counted once
    confirmation: Confirmation
    extractor: ExtractorSpec
    span: SpanQuality
    vector: Sequence[float] | np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True)
class MatchThresholds:
    """Explicit decision thresholds. Defaults are provisional and not calibrated."""

    min_similarity: float = PROVISIONAL_MIN_SIMILARITY
    min_margin: float = PROVISIONAL_MIN_MARGIN
    min_support_recordings: int = PROVISIONAL_MIN_SUPPORT_RECORDINGS

    def __post_init__(self) -> None:
        if not _is_real(self.min_similarity) or not 0.0 < self.min_similarity <= 1.0:
            raise VoiceMatchInputError("min_similarity must be a number in (0, 1]")
        if not _is_real(self.min_margin) or not 0.0 < self.min_margin <= 2.0:
            raise VoiceMatchInputError("min_margin must be a number in (0, 2]")
        if (
            isinstance(self.min_support_recordings, bool)
            or not isinstance(self.min_support_recordings, int)
            or not 1 <= self.min_support_recordings <= MAX_TEMPLATES
        ):
            raise VoiceMatchInputError(f"min_support_recordings must be an integer in [1, {MAX_TEMPLATES}]")


Outcome = Literal["candidate", "unknown"]
Reason = Literal[
    "passed_all_gates",
    "query_span_not_eligible",
    "no_eligible_templates",
    "below_similarity_threshold",
    "insufficient_support",
    "margin_below_threshold",
    "outside_reference_agreement",
]


@dataclass(frozen=True)
class VoiceMatchPreview:
    """A proposal only. ``candidate_person_id`` is set only when ``outcome == "candidate"``."""

    outcome: Outcome
    reason: Reason
    candidate_person_id: str | None
    top_similarity: float | None
    margin: float | None
    top_support_recordings: int
    eligible_people: int
    excluded: tuple[tuple[str, int], ...]  # (reason, count), sorted by reason
    requires_human_confirmation: Literal[True] = True
    calibrated: Literal[False] = False


def _is_real(value: object) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)) or (isinstance(value, float) and math.isfinite(value))


def _check_id(name: str, value: object) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_ID_LENGTH or not _OPAQUE_ID.fullmatch(value):
        raise VoiceMatchInputError(f"{name} must be 1-{MAX_ID_LENGTH} characters of [A-Za-z0-9_.:-]")
    return value


def _check_extractor(name: str, spec: object) -> ExtractorSpec:
    if not isinstance(spec, ExtractorSpec):
        raise VoiceMatchInputError(f"{name} must be an ExtractorSpec")
    _check_id(f"{name}.namespace", spec.namespace)
    if not isinstance(spec.fingerprint, str) or not _FINGERPRINT.fullmatch(spec.fingerprint):
        raise VoiceMatchInputError(f"{name}.fingerprint must be 16-128 lowercase hex characters")
    if (
        isinstance(spec.dimension, bool)
        or not isinstance(spec.dimension, int)
        or not MIN_DIMENSION <= spec.dimension <= MAX_DIMENSION
    ):
        raise VoiceMatchInputError(f"{name}.dimension must be an integer in [{MIN_DIMENSION}, {MAX_DIMENSION}]")
    return spec


def _check_span(name: str, span: object) -> SpanQuality:
    if not isinstance(span, SpanQuality):
        raise VoiceMatchInputError(f"{name} must be a SpanQuality")
    if isinstance(span.speech_ms, bool) or not isinstance(span.speech_ms, int) or not 0 <= span.speech_ms <= MAX_SPAN_MS:
        raise VoiceMatchInputError(f"{name}.speech_ms must be an integer in [0, {MAX_SPAN_MS}]")
    if not isinstance(span.overlap, bool) or not isinstance(span.noisy, bool):
        raise VoiceMatchInputError(f"{name}.overlap and {name}.noisy must be booleans")
    return span


def _span_eligible(span: SpanQuality) -> bool:
    return span.speech_ms >= MIN_SPEECH_MS and not span.overlap and not span.noisy


def _unit_vector(vector: object, dimension: int) -> np.ndarray | None:
    """Returns the L2-normalized float64 vector, or None if it is not a usable direction.

    Shape and dtype problems also return None; the caller decides whether that is fatal.
    """
    # Check the input shape and component types before allocating a copy.
    if isinstance(vector, np.ndarray):
        if vector.shape != (dimension,) or vector.dtype.kind not in "iuf":
            return None
    elif isinstance(vector, Sequence) and not isinstance(vector, (str, bytes, bytearray)):
        if len(vector) != dimension or any(not _is_real(v) or abs(v) > MAX_ABS_COMPONENT for v in vector):
            return None
    else:
        return None
    try:
        array = np.asarray(vector, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if array.shape != (dimension,):
        return None
    if not np.all(np.isfinite(array)) or float(np.max(np.abs(array))) > MAX_ABS_COMPONENT:
        return None
    norm = float(np.linalg.norm(array))
    if not norm >= MIN_VECTOR_NORM:
        return None
    return array / norm


def _vector_digest(unit: np.ndarray) -> bytes:
    # Rounding absorbs last-bit differences between two copies of the same stored sample.
    return hashlib.sha256(np.round(unit, 9).tobytes()).digest()


def _score(value: float) -> float:
    return round(float(value), SCORE_DECIMALS)


@dataclass(frozen=True)
class _Eligible:
    person_id: str
    recording_id: str
    sample_id: str
    unit: np.ndarray = field(repr=False, compare=False)
    digest: bytes = field(repr=False)


def preview_voice_match(
    query: QueryVoice,
    templates: Sequence[ConfirmedVoiceTemplate],
    thresholds: MatchThresholds | None = None,
) -> VoiceMatchPreview:
    """Proposes at most one confirmed person for ``query``, or abstains with ``unknown``.

    Raises VoiceMatchInputError for malformed structure (wrong types, bad ids, over-limit sizes) and
    for an unusable query vector. Bad templates are excluded and counted instead, so one broken
    stored sample cannot block every other comparison. Has no side effects.
    """
    return _preview(query, templates, thresholds, require_agreement=False)


def preview_recording_match(
    query: QueryVoice, templates: Sequence[ConfirmedVoiceTemplate],
) -> VoiceMatchPreview:
    """For automatically selected spans, abstain outside the winner's observed agreement.

    The caller must first screen the query audio and verify the full reference set.
    This heuristic intentionally misses genuine matches. It cannot identify a person
    or rule out an unregistered speaker, even if the result is a candidate.
    """
    return _preview(query, templates, None, require_agreement=True)


def _reference_agreement(recordings: dict[str, np.ndarray]) -> float:
    """Mean cosine of all pairs of usable recording directions, in linear space and time."""
    total = None
    count = 0
    for recording_id in sorted(recordings):
        direction = recordings[recording_id]
        norm = float(np.linalg.norm(direction))
        if norm >= MIN_VECTOR_NORM:
            unit = direction / norm
            total = unit if total is None else total + unit
            count += 1
    if total is None or count < 2:
        return 0.0
    # Squared norm of the sum = n unit self-products + n*(n-1) cross-products.
    return _score((np.dot(total, total) - count) / (count * (count - 1)))


def _preview(
    query: QueryVoice,
    templates: Sequence[ConfirmedVoiceTemplate],
    thresholds: MatchThresholds | None,
    *,
    require_agreement: bool,
) -> VoiceMatchPreview:
    thresholds = MatchThresholds() if thresholds is None else thresholds
    if not isinstance(thresholds, MatchThresholds):
        raise VoiceMatchInputError("thresholds must be MatchThresholds")
    if not isinstance(query, QueryVoice):
        raise VoiceMatchInputError("query must be a QueryVoice")
    if isinstance(templates, (str, bytes)) or not isinstance(templates, Sequence):
        raise VoiceMatchInputError("templates must be a sequence")
    if len(templates) > MAX_TEMPLATES:
        raise VoiceMatchInputError(f"at most {MAX_TEMPLATES} templates are allowed")

    _check_id("query.recording_id", query.recording_id)
    extractor = _check_extractor("query.extractor", query.extractor)
    query_span = _check_span("query.span", query.span)
    query_unit = _unit_vector(query.vector, extractor.dimension)
    if query_unit is None:
        raise VoiceMatchInputError(
            "query.vector must be finite, of the declared dimension, bounded and not near zero"
        )

    excluded: Counter[str] = Counter()
    candidates: list[_Eligible] = []
    for index, template in enumerate(templates):
        name = f"templates[{index}]"
        if not isinstance(template, ConfirmedVoiceTemplate):
            raise VoiceMatchInputError(f"{name} must be a ConfirmedVoiceTemplate")
        if not isinstance(template.person_id, str) or not _PERSON_ID.fullmatch(template.person_id):
            raise VoiceMatchInputError(f"{name}.person_id must match {PERSON_ID_PATTERN}")
        _check_id(f"{name}.recording_id", template.recording_id)
        _check_id(f"{name}.sample_id", template.sample_id)
        if not isinstance(template.confirmation, Confirmation):
            raise VoiceMatchInputError(f"{name}.confirmation must be a Confirmation")
        template_extractor = _check_extractor(f"{name}.extractor", template.extractor)
        template_span = _check_span(f"{name}.span", template.span)

        if template.confirmation is not Confirmation.HUMAN_LINK:
            excluded["not_human_confirmed"] += 1
        elif template_extractor != extractor:
            excluded["extractor_mismatch"] += 1
        elif template.recording_id == query.recording_id:
            excluded["same_recording_as_query"] += 1
        elif not _span_eligible(template_span):
            excluded["span_not_eligible"] += 1
        else:
            unit = _unit_vector(template.vector, extractor.dimension)
            if unit is None:
                excluded["invalid_vector"] += 1
            else:
                candidates.append(
                    _Eligible(template.person_id, template.recording_id, template.sample_id, unit, _vector_digest(unit))
                )

    if not _span_eligible(query_span):
        # Overlapped, noisy or short query speech: abstain without scoring anyone.
        return VoiceMatchPreview(
            outcome="unknown",
            reason="query_span_not_eligible",
            candidate_person_id=None,
            top_similarity=None,
            margin=None,
            top_support_recordings=0,
            eligible_people=0,
            excluded=tuple(sorted(excluded.items())),
        )

    # A sample (by id or by content) confirmed for two different people is contradictory: drop all copies.
    people_by_sample: dict[str, set[str]] = {}
    people_by_digest: dict[bytes, set[str]] = {}
    digests_by_sample: dict[str, set[bytes]] = {}
    for item in candidates:
        people_by_sample.setdefault(item.sample_id, set()).add(item.person_id)
        people_by_digest.setdefault(item.digest, set()).add(item.person_id)
        digests_by_sample.setdefault(item.sample_id, set()).add(item.digest)
    # Canonical order, so which copy of a duplicate is kept and the float summation order below do
    # not depend on the caller's list order.
    candidates.sort(key=lambda item: (item.person_id, item.sample_id, item.recording_id, item.digest))
    seen: set[tuple[str, str] | tuple[str, bytes]] = set()
    unique: list[_Eligible] = []
    for item in candidates:
        if (len(people_by_sample[item.sample_id]) > 1 or len(people_by_digest[item.digest]) > 1
                or len(digests_by_sample[item.sample_id]) > 1):
            excluded["conflicting_sample"] += 1
            continue
        if (item.person_id, item.sample_id) in seen or (item.person_id, item.digest) in seen:
            excluded["duplicate_sample"] += 1
            continue
        seen.add((item.person_id, item.sample_id))
        seen.add((item.person_id, item.digest))
        unique.append(item)

    # person -> recording -> summed unit vectors (one vote per source recording).
    sums: dict[str, dict[str, np.ndarray]] = {}
    for item in unique:
        per_recording = sums.setdefault(item.person_id, {})
        if item.recording_id in per_recording:
            per_recording[item.recording_id] = per_recording[item.recording_id] + item.unit
        else:
            per_recording[item.recording_id] = item.unit.copy()

    scored: list[tuple[float, str, int]] = []  # (score, person_id, support)
    for person_id, per_recording in sums.items():
        similarities = []
        for recording_id in sorted(per_recording):
            direction = per_recording[recording_id]
            norm = float(np.linalg.norm(direction))
            # Opposite clips from one recording cancel out: that recording gives no usable direction.
            if norm >= MIN_VECTOR_NORM:
                similarities.append(float(np.dot(query_unit, direction / norm)))
        if similarities:
            scored.append((_score(math.fsum(similarities) / len(similarities)), person_id, len(similarities)))
    scored.sort(key=lambda entry: (-entry[0], entry[1]))
    excluded_summary = tuple(sorted(excluded.items()))

    def result(
        outcome: Outcome, reason: Reason, person_id: str | None = None, margin: float | None = None
    ) -> VoiceMatchPreview:
        return VoiceMatchPreview(
            outcome=outcome,
            reason=reason,
            candidate_person_id=person_id,
            top_similarity=scored[0][0] if scored else None,
            margin=margin,
            top_support_recordings=scored[0][2] if scored else 0,
            eligible_people=len(scored),
            excluded=excluded_summary,
        )

    if not scored:
        return result("unknown", "no_eligible_templates")
    top_score, top_person, top_support = scored[0]
    runner_up = max(scored[1][0], 0.0) if len(scored) > 1 else 0.0
    margin = _score(top_score - runner_up)
    if top_score < thresholds.min_similarity:
        return result("unknown", "below_similarity_threshold", margin=margin)
    if top_support < thresholds.min_support_recordings:
        return result("unknown", "insufficient_support", margin=margin)
    if margin <= 0.0 or margin < thresholds.min_margin:
        return result("unknown", "margin_below_threshold", margin=margin)
    if require_agreement:
        agreement = _reference_agreement(sums[top_person])
        if agreement < thresholds.min_similarity or top_score < agreement:
            return result("unknown", "outside_reference_agreement", margin=margin)
    return result("candidate", "passed_all_gates", top_person, margin)
