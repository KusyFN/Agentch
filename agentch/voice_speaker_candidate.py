"""Opt-in human-review speaker-name candidate for one diarized slot (Issue #66, library only, not wired in).

Nothing in the worker, API, MCP server, scheduler or diarizer imports this module; only the default-off operator
pilot (``agentch voice-reference-pilot``, agentch/voice_reference_pilot.py) does. It adds no setting, route,
schema, default or dependency, it opens no database or file, and it writes nothing. :func:`propose_speaker_candidate`
does nothing unless the caller passes ``enabled=True``.

What it does
------------
For one provider-labeled slot of the recording under review (:class:`DiarizedSlotQuery`: the slot identity, the
extractor, the span quality and one already-extracted vector), it

1. reads the WHOLE set of authorized references of OTHER recordings from an injected
   :class:`AuthorizedReferenceSource`, bounded by :data:`MAX_REFERENCES_PER_SNAPSHOT` (a source with more eligible
   references must refuse rather than truncate, because a dropped reference may be the rival that blocks a name);
2. refuses the whole snapshot if any reference breaks the binding checks that ``check_match`` would have enforced
   (another extractor, the query's own recording, a repeated reference id, a malformed binding or span);
3. refuses the whole snapshot if any reference is unusable for scoring (a vector that is not a finite, bounded,
   non-zero vector of the declared dimension, or a short, overlapped or noisy span). The preview would silently
   exclude such a reference; if it belonged to a rival, excluding it could leave the wrong person on top;
4. runs the existing conservative :func:`~agentch.voice_match_preview.preview_voice_match` with its default
   thresholds and each reference as one human-confirmed template (the reference id is the sample id), and refuses
   if the preview still excluded any template (for example a sample confirmed for two people);
5. only for a ``candidate`` preview, asks the source to confirm that the set of references authorized now is
   exactly the set it returned, each unchanged (nothing removed, nothing changed, nothing newly eligible), and
   withholds the candidate unless the answer is exactly ``True``.

:func:`propose_chunk_hint_candidate` runs the same steps for one chunk-local provider speaker hint
(:class:`ChunkHintQuery`, the ``c<chunk_index>-s<ordinal>`` grouping of the opt-in diarized cloud mode) instead of a
recording slot. Its result (:class:`ChunkHintNameCandidate`) names the one hinted segment the span came from; it is
never extended to other segments with the same hint key, let alone equal keys of other chunks or recordings.

The result (:class:`SpeakerNameCandidate`) holds a fixed code, the query slot's own ``speaker_id`` and, only for
``code == "candidate"``, an opaque ``person_id``. It holds no name, label, score, vector, reference id or recording
id of another recording. It is a proposal for an admin to check and confirm through the existing link operation;
this module never links a slot, writes a display name or owner label, or notifies anyone.

Store-backed source
-------------------
``agentch.voice_reference_snapshot_source.StoreAuthorizedReferenceSource`` implements :class:`AuthorizedReferenceSource`
on the encrypted store: one bounded read transaction between two fresh trusted stamps returns the stored binding,
the opened vector and the sealed span quality of every eligible reference, and the recheck compares the whole set in
a new transaction (docs/voice-reference-snapshot.md). Nothing in production constructs it yet. This module imports
neither the store nor that adapter.

Errors
------
Malformed query structure raises :class:`~agentch.voice_match_preview.VoiceMatchInputError` before any reference is
read; messages name fields, never values. Any failure of the source (an exception, a non-sequence, an over-limit
answer) or any unusable reference yields a refusal code and no candidate, never a partial result.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from agentch.voice_match_preview import (
    Confirmation,
    ConfirmedVoiceTemplate,
    ExtractorSpec,
    QueryVoice,
    SpanQuality,
    VoiceMatchInputError,
    _check_extractor,
    _check_span,
    _span_eligible,
    _unit_vector,
    preview_recording_match,
    preview_voice_match,
)
from agentch.voice_reference_eligibility import (
    PROPOSED_MAX_REFERENCES_TOTAL,
    PURPOSE_SUGGEST_FOR_HUMAN_REVIEW,
    RECORDING_ID_PATTERN,
    MatchRequest,
    ReferenceBinding,
    ReuseEligibilityInputError,
    _check_reference,
)

# A snapshot can never hold more than the store may retain in total.
MAX_REFERENCES_PER_SNAPSHOT = PROPOSED_MAX_REFERENCES_TOTAL
SLOT_LABEL_PATTERN = r"^[A-Z]$"  # recording_speakers.label
SPEAKER_ID_PATTERN = r"^spk_[0-9a-f]{32}$"  # recording_speakers.speaker_id
# Shape bounds of a chunk-local hint query (segment_chunk_speakers): the ordinal CHECK of schema 16 and generous
# upper limits for chunk indexes and SQLite integer ids. The archive query decides what actually exists.
MAX_HINT_ORDINAL = 26
MAX_HINT_CHUNK_INDEX = 100_000
MAX_SEGMENT_ID = 2**63 - 1
MAX_REVIEW_WINDOWS = 32

_RECORDING_ID = re.compile(RECORDING_ID_PATTERN)
_SLOT_LABEL = re.compile(SLOT_LABEL_PATTERN)
_SPEAKER_ID = re.compile(SPEAKER_ID_PATTERN)

ResultCode = Literal[
    "candidate",                    # every gate passed and the source confirmed the snapshot afterwards
    "disabled",                     # enabled was not True; no reference was read
    "query_not_eligible",           # short, overlapped or noisy query span; no reference was read
    "no_match",                     # the preview abstained (stranger, lookalike, tie or too little support)
    "references_unavailable",       # the source raised: it could not give a fresh authorized snapshot
    "references_invalid",           # the source broke the snapshot contract; nothing from it was used
    "references_unusable",          # a reference could not be scored (bad vector, ineligible span, excluded sample)
    "authorization_not_confirmed",  # the recheck before release did not answer exactly True
]


class _SnapshotRefused(Exception):
    """Internal: the snapshot cannot be scored as a whole; carries the result code to return."""

    def __init__(self, code: ResultCode) -> None:
        super().__init__(code)
        self.code: ResultCode = code


@dataclass(frozen=True)
class DiarizedSlotQuery:
    """One provider-labeled slot of the recording under review and the vector of one of its speech spans."""

    recording_id: str
    label: str        # the slot's provider letter; identifies the slot only and is never compared with anything
    speaker_id: str   # the slot's stable id, echoed in the result so a review cannot land on another slot
    extractor: ExtractorSpec
    span: SpanQuality
    vector: Sequence[float] | np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True)
class AuthorizedReference:
    """One retained reference that the source has authorized for the current match request."""

    binding: ReferenceBinding  # as stored; its person_id must come from the store, never from the caller
    span: SpanQuality          # recorded when the reference was derived
    vector: Sequence[float] | np.ndarray = field(repr=False, compare=False)


class AuthorizedReferenceSource(Protocol):
    """Query-scoped read contract; no production implementation exists yet.

    Give each invocation its own source or otherwise isolate the captured snapshot from concurrent calls.
    The ID list alone cannot prove that the contents are unchanged.
    """

    def read_authorized(self, request: MatchRequest, *, max_references: int) -> Sequence[AuthorizedReference]:
        """Returns EVERY reference authorized for ``request``, read in ONE coherent snapshot.

        Each returned reference must have been allowed by ``check_match`` for ``request`` against a freshly read
        trusted checkpoint equal to the snapshot's applied checkpoint, within the caller's scope. A refused reference
        is left out; an allowed one is never left out. If more than ``max_references`` are allowed, or such a
        snapshot cannot be given, the method raises instead of returning a truncated or partial answer.
        """
        ...

    def confirm_still_authorized(self, request: MatchRequest, reference_ids: tuple[str, ...]) -> bool:
        """With a new trusted stamp, True only if the references allowed for ``request`` now are exactly
        ``reference_ids`` (the whole set ``read_authorized`` returned), each with unchanged binding, span and vector.

        Any removed, changed or newly allowed reference (a newly eligible rival included) must give False.
        """
        ...


@dataclass(frozen=True)
class SpeakerNameCandidate:
    """A proposal only. ``candidate_person_id`` is set only when ``code == "candidate"``."""

    code: ResultCode
    slot_speaker_id: str
    candidate_person_id: str | None = None
    requires_human_confirmation: Literal[True] = True
    calibrated: Literal[False] = False


def propose_speaker_candidate(
    slot: DiarizedSlotQuery,
    source: AuthorizedReferenceSource,
    *,
    enabled: bool = False,
) -> SpeakerNameCandidate:
    """Proposes at most one confirmed person for ``slot`` from authorized references of other recordings.

    Validates ``slot`` first and raises VoiceMatchInputError if it is malformed. Unless ``enabled`` is True, returns
    ``disabled`` without touching ``source``. Always uses the preview's default (conservative, uncalibrated)
    thresholds; there is deliberately no override. Has no side effects of its own and logs nothing.
    """
    query, request = _validated_query(slot)
    if enabled is not True:
        return SpeakerNameCandidate("disabled", slot.speaker_id)
    code, person_id = _propose(query, request, source)
    return SpeakerNameCandidate(code, slot.speaker_id, person_id)


@dataclass(frozen=True)
class ChunkHintQuery:
    """One chunk-local provider speaker hint (``c<chunk_index>-s<ordinal>``) and the vector of one span under it.

    The hint names one anonymous grouping inside ONE provider request. It is not a recording slot: it has no
    ``speaker_id``, and the same ``chunk_index``/``ordinal`` pair of another chunk or recording is unrelated.
    """

    recording_id: str
    chunk_index: int
    ordinal: int
    segment_id: int   # the one segment the span was taken from, echoed so a review lands on that segment only
    extractor: ExtractorSpec
    span: SpanQuality
    vector: Sequence[float] | np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True)
class ChunkHintNameCandidate:
    """A proposal for ONE hinted segment only. ``candidate_person_id`` is set only when ``code == "candidate"``.

    It says nothing about other segments with the same hint key, other chunks or other recordings.
    """

    code: ResultCode
    hint_key: str
    segment_id: int
    candidate_person_id: str | None = None
    requires_human_confirmation: Literal[True] = True
    calibrated: Literal[False] = False


def propose_chunk_hint_candidate(
    hint: ChunkHintQuery,
    source: AuthorizedReferenceSource,
    *,
    enabled: bool = False,
) -> ChunkHintNameCandidate:
    """Like :func:`propose_speaker_candidate`, for one chunk-local hint instead of a recording slot.

    The gates, thresholds, whole-snapshot checks and recheck are the same code path. Validates ``hint`` first and
    raises VoiceMatchInputError if it is malformed; unless ``enabled`` is True, returns ``disabled`` without touching
    ``source``.
    """
    query, request, hint_key = _validated_hint(hint)
    if enabled is not True:
        return ChunkHintNameCandidate("disabled", hint_key, hint.segment_id)
    code, person_id = _propose(query, request, source)
    return ChunkHintNameCandidate(code, hint_key, hint.segment_id, person_id)


def _authorized_templates(request: MatchRequest, source: AuthorizedReferenceSource) -> list[ConfirmedVoiceTemplate]:
    try:
        references = source.read_authorized(request, max_references=MAX_REFERENCES_PER_SNAPSHOT)
    except Exception:
        raise _SnapshotRefused("references_unavailable") from None
    return _templates_from_snapshot(references, request)


def _confirm_snapshot(request: MatchRequest, source: AuthorizedReferenceSource,
                      templates: list[ConfirmedVoiceTemplate]) -> None:
    # Every competitor, including a runner-up, must remain eligible with the same binding and vector.
    reference_ids = tuple(sorted(template.sample_id for template in templates))
    try:
        confirmed = source.confirm_still_authorized(request, reference_ids)
    except Exception:
        confirmed = False
    if confirmed is not True:
        raise _SnapshotRefused("authorization_not_confirmed")


def match_recording_page(queries: Sequence[QueryVoice], source: AuthorizedReferenceSource, *,
                         enabled: bool = False) -> tuple[str | None, ...]:
    """Compare bounded, already screened spans of one recording against one complete snapshot.

    Output order matches the input. No partial results on a refused snapshot. A caller must
    still check the source recording for changes before exposing these provisional IDs.
    """
    if enabled is not True:
        raise _SnapshotRefused("disabled")
    if not 1 <= len(queries) <= MAX_REVIEW_WINDOWS:
        raise VoiceMatchInputError("invalid review page size")
    checked = []
    request = None
    for voice in queries:
        if not isinstance(voice, QueryVoice):
            raise VoiceMatchInputError("review requires a QueryVoice")
        _check_recording_id("review", voice.recording_id)
        query, current = _validated_voice("review", voice.recording_id, voice.extractor, voice.span, voice.vector)
        if request is not None and current != request:
            raise VoiceMatchInputError("recording and extractor must be the same for every review window")
        if not _span_eligible(query.span):
            raise _SnapshotRefused("query_not_eligible")
        checked.append(query)
        request = current
    templates = _authorized_templates(request, source)
    suggestions = []
    for query in checked:
        preview = preview_recording_match(query, templates)
        if preview.excluded:
            raise _SnapshotRefused("references_unusable")
        suggestions.append(preview.candidate_person_id)
    if any(suggestions):
        _confirm_snapshot(request, source, templates)
    return tuple(suggestions)


def _propose(query: QueryVoice, request: MatchRequest, source: AuthorizedReferenceSource,
             ) -> tuple[ResultCode, str | None]:
    """The shared matching path for a validated query: (code, person_id only for ``candidate``)."""
    if not _span_eligible(query.span):
        return "query_not_eligible", None
    try:
        templates = _authorized_templates(request, source)
    except _SnapshotRefused as refused:
        return refused.code, None

    preview = preview_voice_match(query, templates)
    if preview.excluded:
        # Defense in depth: every reference was checked above, so any exclusion (for example one sample confirmed
        # for two people) means the score was not computed over the whole set.
        return "references_unusable", None
    if preview.outcome != "candidate":
        return "no_match", None

    try:
        _confirm_snapshot(request, source, templates)
    except _SnapshotRefused as refused:
        return refused.code, None
    return "candidate", preview.candidate_person_id


def _validated_query(slot: object) -> tuple[QueryVoice, MatchRequest]:
    if not isinstance(slot, DiarizedSlotQuery):
        raise VoiceMatchInputError("slot must be a DiarizedSlotQuery")
    _check_recording_id("slot", slot.recording_id)
    if not isinstance(slot.label, str) or not _SLOT_LABEL.fullmatch(slot.label):
        raise VoiceMatchInputError(f"slot.label must match {SLOT_LABEL_PATTERN}")
    if not isinstance(slot.speaker_id, str) or not _SPEAKER_ID.fullmatch(slot.speaker_id):
        raise VoiceMatchInputError(f"slot.speaker_id must match {SPEAKER_ID_PATTERN}")
    return _validated_voice("slot", slot.recording_id, slot.extractor, slot.span, slot.vector)


def _validated_hint(hint: object) -> tuple[QueryVoice, MatchRequest, str]:
    if not isinstance(hint, ChunkHintQuery):
        raise VoiceMatchInputError("hint must be a ChunkHintQuery")
    _check_recording_id("hint", hint.recording_id)
    for name, low, high in (("chunk_index", 0, MAX_HINT_CHUNK_INDEX), ("ordinal", 1, MAX_HINT_ORDINAL),
                            ("segment_id", 1, MAX_SEGMENT_ID)):
        value = getattr(hint, name)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise VoiceMatchInputError(f"hint.{name} must be an integer in [{low}, {high}]")
    query, request = _validated_voice("hint", hint.recording_id, hint.extractor, hint.span, hint.vector)
    return query, request, f"c{hint.chunk_index}-s{hint.ordinal}"


def _check_recording_id(name: str, recording_id: object) -> None:
    if not isinstance(recording_id, str) or not _RECORDING_ID.fullmatch(recording_id):
        raise VoiceMatchInputError(f"{name}.recording_id must match {RECORDING_ID_PATTERN}")


def _validated_voice(name: str, recording_id: str, extractor: object, span: object,
                     vector: object) -> tuple[QueryVoice, MatchRequest]:
    """The query voice and its match request; the caller has checked ``recording_id`` first."""
    checked_extractor = _check_extractor(f"{name}.extractor", extractor)
    checked_span = _check_span(f"{name}.span", span)
    if _unit_vector(vector, checked_extractor.dimension) is None:
        raise VoiceMatchInputError(f"{name}.vector must be finite, of the declared dimension, bounded and not near "
                                   "zero")
    query = QueryVoice(recording_id=recording_id, extractor=checked_extractor, span=checked_span, vector=vector)
    request = MatchRequest(PURPOSE_SUGGEST_FOR_HUMAN_REVIEW, recording_id, checked_extractor)
    return query, request


def _templates_from_snapshot(references: object, request: MatchRequest) -> list[ConfirmedVoiceTemplate]:
    """Converts the whole snapshot into preview templates.

    Raises _SnapshotRefused with ``references_invalid`` if any part breaks the source contract, and with
    ``references_unusable`` if any reference could not be scored. Contract breaks win over unusable data, so a
    misbehaving source is reported as such regardless of the order of its answer.
    """
    if isinstance(references, (str, bytes)) or not isinstance(references, Sequence):
        raise _SnapshotRefused("references_invalid")
    if len(references) > MAX_REFERENCES_PER_SNAPSHOT:
        raise _SnapshotRefused("references_invalid")
    templates: list[ConfirmedVoiceTemplate] = []
    seen_ids: set[str] = set()
    has_unusable_reference = False
    for item in references:
        if not isinstance(item, AuthorizedReference):
            raise _SnapshotRefused("references_invalid")
        try:
            _check_reference("reference.binding", item.binding)
            _check_span("reference.span", item.span)
        except (ReuseEligibilityInputError, VoiceMatchInputError):
            raise _SnapshotRefused("references_invalid") from None
        binding = item.binding
        # check_match refuses these; seeing one proves the source skipped it, so nothing it returned is trusted.
        breaks_match_binding = (
            binding.extractor != request.query_extractor
            or binding.source_recording_id == request.query_recording_id
            or binding.reference_id in seen_ids
        )
        if breaks_match_binding:
            raise _SnapshotRefused("references_invalid")
        # The preview would silently drop these; dropping a rival could leave the wrong person on top.
        if not _span_eligible(item.span) or _unit_vector(item.vector, binding.extractor.dimension) is None:
            has_unusable_reference = True
        seen_ids.add(binding.reference_id)
        templates.append(ConfirmedVoiceTemplate(
            person_id=binding.person_id,
            recording_id=binding.source_recording_id,
            sample_id=binding.reference_id,
            # A retained reference is derived under an intent bound to an admin-confirmed slot link.
            confirmation=Confirmation.HUMAN_LINK,
            extractor=binding.extractor,
            span=item.span,
            vector=item.vector,
        ))
    if has_unusable_reference:
        raise _SnapshotRefused("references_unusable")
    return templates
