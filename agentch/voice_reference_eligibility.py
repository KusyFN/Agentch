"""Pure eligibility policy for retaining and matching a voice reference (Issue #66, library only, not wired in).

Nothing in the worker, API, MCP server, CLI or scheduler calls this module. It adds no setting, schema, route,
persistence or dependency, it stores and compares nothing, and it never sees a vector, a name, text or audio. It
answers one question per call: under the proposal in docs/voice-reference-reuse-policy.md, may this one reference
be retained, or may it be compared with a query from another recording, right now? The answer is an
:class:`EligibilityDecision` holding only ``allowed`` and one fixed ``code``.

Two separate checks
-------------------
* :func:`check_retain` decides whether a newly derived reference may be kept at rest.
* :func:`check_match` decides whether an already retained reference may be compared with one query.

Derivation is not decided here. The existing intent (``vri_``) and the extraction probe authorize derivation,
and an intent's ``confirm_consent`` covers derivation only. Reuse needs a separate :class:`ReuseConsent`; any
other object passed as the consent, including an intent row, is ``reuse_consent_missing``.

What the caller must already have validated (this module cannot see it)
-----------------------------------------------------------------------
* For retain: the reference was derived in the same operation from a usable intent, the exact granted span and
  writer-attested audio, and the probe succeeded. Persistence, its setting and encryption do not exist yet.
* The consent, tombstones and live references were read from the ledger state named by the freshness evidence,
  in one read snapshot. The authoritative checkpoint in that evidence was obtained from the revocation authority
  outside the database and its backups. This module compares the values it is given; it cannot prove where they
  came from, and nothing here is a ledger.

What this module checks
-----------------------
* Ledger freshness: the evidence must be a :class:`LedgerFreshnessEvidence` whose authoritative checkpoint was read
  at the decision clock reading and equals the applied checkpoint. Missing evidence, a lagging ledger and a matching pair with a stale observation are all ``ledger_not_current``.
* Ended references: a reference id with a tombstone is ``reference_ended`` for good. A tombstone is immutable, and
  a new consent or a relink of the same slot does not revive it.
* Consent identity: the consent's id is the one the reference is bound to, and its subject is the reference's
  person. It must not be revoked or expired (expiry is exclusive: expiring exactly now is expired), and it must
  list the purpose of the stage.
* Purpose: matching is allowed only for :data:`PURPOSE_SUGGEST_FOR_HUMAN_REVIEW`. Any other requested purpose, such
  as automatic relabeling, is ``purpose_not_permitted`` even if the consent lists it.
* Audio deadline: a reference ends with its source audio. The proposal's exception for references that outlive
  routine audio expiry is not implemented, so a passed deadline is always ``audio_expired``.
* Retain bounds: a new reference id, at most one reference per person and source recording, at most
  :data:`PROPOSED_MAX_REFERENCES_PER_PERSON` per person and :data:`PROPOSED_MAX_REFERENCES_TOTAL` in total.
* Match binding: the query uses the reference's exact extractor and comes from another recording.

The checks run in the order above, so one input always yields the same code. Structural errors in the reference,
request, inventory or clock (wrong types, malformed ids, over-limit sizes) raise
:class:`ReuseEligibilityInputError`; messages name fields, never values. Nothing here renames, links or assigns
a speaker: an allowed match only lets a caller pass the reference to the match preview, whose result is itself
only a proposal for a human.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Literal

from agentch.people import PERSON_ID_PATTERN
from agentch.voice_match_preview import MAX_TEMPLATES, ExtractorSpec, VoiceMatchInputError, _check_extractor
from agentch.voice_reference_intents import INTENT_ID_PATTERN

# Purposes a consent can list. Only these strings are defined; anything else is never consented.
PURPOSE_RETAIN_REFERENCE = "retain_reference"
PURPOSE_SUGGEST_FOR_HUMAN_REVIEW = "suggest_for_human_review"

# Proposed bounds from docs/voice-reference-reuse-policy.md. They are not decided for production.
PROPOSED_MAX_REFERENCES_PER_PERSON = 5
PROPOSED_MAX_REFERENCES_TOTAL = 500
if PROPOSED_MAX_REFERENCES_TOTAL > MAX_TEMPLATES:
    raise RuntimeError("the reference total must stay within the match preview's template limit")

REFERENCE_ID_PATTERN = r"^vrr_[0-9a-f]{32}$"
CONSENT_ID_PATTERN = r"^vrc_[0-9a-f]{32}$"
RECORDING_ID_PATTERN = r"^rec_[0-9a-f]{32}$"
MAX_PURPOSES = 8
MAX_PURPOSE_LENGTH = 64
MAX_TOMBSTONES = 100_000

EndedReason = Literal[
    "erased",
    "intent_ended",
    "unlinked",
    "reassigned",
    "profile_withdrawn",
    "consent_revoked",
    "consent_expired",
    "audio_expired",
    "extractor_retired",
]
ENDED_REASONS: tuple[str, ...] = EndedReason.__args__  # type: ignore[attr-defined]

ALLOWED = "allowed"
RefusalCode = Literal[
    "ledger_not_current",             # no evidence, or the ledger does not equal the authoritative checkpoint now
    "reference_ended",                # the reference id has a tombstone; it never becomes usable again
    "reuse_consent_missing",          # no ReuseConsent for this reference, person and stage purpose
    "reuse_consent_revoked",          # the bound consent was revoked
    "reuse_consent_expired",          # the bound consent's expiry is at or before now
    "purpose_not_permitted",          # match requested for anything but suggest_for_human_review
    "audio_expired",                  # the source audio's deadline passed (no retention exception exists)
    "reference_id_reused",            # retain: the id already names a live reference
    "source_recording_already_used",  # retain: the person already has a reference from this recording
    "person_reference_limit",         # retain: the person already has the maximum number of references
    "total_reference_limit",          # retain: the store already holds the maximum number of references
    "extractor_mismatch",             # match: the query uses a different extractor
    "same_recording",                 # match: the query comes from the reference's source recording
]
REFUSAL_CODES: tuple[str, ...] = RefusalCode.__args__  # type: ignore[attr-defined]

_REFERENCE_ID = re.compile(REFERENCE_ID_PATTERN)
_CONSENT_ID = re.compile(CONSENT_ID_PATTERN)
_RECORDING_ID = re.compile(RECORDING_ID_PATTERN)
_PERSON_ID = re.compile(PERSON_ID_PATTERN)
_INTENT_ID = re.compile(INTENT_ID_PATTERN)
_PURPOSE = re.compile(r"^[a-z][a-z0-9_]*$")
_DIGEST = re.compile(r"^[0-9a-f]{64}$")


class ReuseEligibilityInputError(ValueError):
    """Malformed or over-limit input. Messages name the field, never a value."""


@dataclass(frozen=True)
class ReferenceBinding:
    """The fixed bindings of one reference. Ids, an extractor and a deadline only: no vector, name or text."""

    reference_id: str          # vrr_ + 32 hex, random and never reused
    person_id: str             # the confirmed person; never changes
    consent_id: str            # the ReuseConsent this reference is kept under; never changes
    source_intent_id: str      # the vri_ intent the feature was derived under; never changes
    source_recording_id: str
    extractor: ExtractorSpec
    audio_deadline_ms: int     # the source audio's deadline; the reference ends with it


@dataclass(frozen=True)
class ReuseConsent:
    """Consent B: retention and reuse for one person. Distinct from an intent's derivation confirmation."""

    consent_id: str
    subject_person_id: str
    purposes: frozenset[str]
    expires_at_ms: int         # explicit and required; the consent is expired from this instant on
    revoked_at_ms: int | None  # set once; a revoked consent never becomes valid again


@dataclass(frozen=True)
class ReferenceTombstone:
    """The permanent end of one reference: id, reason and time only."""

    reference_id: str
    reason: EndedReason
    ended_at_ms: int


@dataclass(frozen=True)
class LedgerCheckpoint:
    sequence: int  # monotonic position in the revocation ledger
    digest: str    # 64 lowercase hex characters naming the ledger state at that position


@dataclass(frozen=True)
class LedgerFreshnessEvidence:
    """Caller-supplied, externally obtained freshness evidence. Its origin is not verifiable here."""

    authoritative: LedgerCheckpoint  # latest checkpoint read from the authority outside the database backup
    authoritative_read_at_ms: int    # when it was read; must be the decision clock reading
    applied: LedgerCheckpoint        # the ledger state the consent, tombstones and references were read from


@dataclass(frozen=True)
class MatchRequest:
    """What a match would compare the reference with. No vector: only its recording and extractor."""

    purpose: str
    query_recording_id: str
    query_extractor: ExtractorSpec


@dataclass(frozen=True)
class EligibilityDecision:
    """Only whether the stage is allowed and one fixed code. Never an id, vector, score, name or path."""

    allowed: bool
    code: str


class _Refused(Exception):
    def __init__(self, code: RefusalCode) -> None:
        super().__init__(code)
        self.code = code


def check_retain(
    reference: ReferenceBinding,
    consent: object,
    *,
    live_references: Sequence[ReferenceBinding],
    tombstones: Collection[ReferenceTombstone],
    ledger: object,
    now_ms: int,
) -> EligibilityDecision:
    """Decides whether a newly derived ``reference`` may be kept at rest. Stores nothing.

    ``live_references`` are all references currently kept (every person), not including ``reference``.
    ``consent`` and ``ledger`` are typed ``object`` on purpose: anything other than a ReuseConsent or a
    LedgerFreshnessEvidence is refused, never interpreted.
    """
    _check_clock(now_ms)
    _check_reference("reference", reference)
    ended = _tombstoned_ids(tombstones)
    inventory = _check_inventory(live_references, ended)
    try:
        _require_shared(reference, consent, ledger, ended, now_ms=now_ms, purpose=PURPOSE_RETAIN_REFERENCE)
        if reference.reference_id in {item.reference_id for item in inventory}:
            raise _Refused("reference_id_reused")
        same_person = [item for item in inventory if item.person_id == reference.person_id]
        if any(item.source_recording_id == reference.source_recording_id for item in same_person):
            raise _Refused("source_recording_already_used")
        if len(same_person) >= PROPOSED_MAX_REFERENCES_PER_PERSON:
            raise _Refused("person_reference_limit")
        if len(inventory) >= PROPOSED_MAX_REFERENCES_TOTAL:
            raise _Refused("total_reference_limit")
    except _Refused as refused:
        return EligibilityDecision(allowed=False, code=refused.code)
    return EligibilityDecision(allowed=True, code=ALLOWED)


def check_match(
    reference: ReferenceBinding,
    consent: object,
    *,
    request: MatchRequest,
    tombstones: Collection[ReferenceTombstone],
    ledger: object,
    now_ms: int,
) -> EligibilityDecision:
    """Decides whether a retained ``reference`` may be compared with the query described by ``request``.

    An allowed decision permits only a call to the match preview, whose result needs human confirmation.
    """
    _check_clock(now_ms)
    _check_reference("reference", reference)
    _check_request(request)
    ended = _tombstoned_ids(tombstones)
    try:
        _require_shared(reference, consent, ledger, ended, now_ms=now_ms, purpose=PURPOSE_SUGGEST_FOR_HUMAN_REVIEW)
        if request.purpose != PURPOSE_SUGGEST_FOR_HUMAN_REVIEW:
            raise _Refused("purpose_not_permitted")
        if request.query_extractor != reference.extractor:
            raise _Refused("extractor_mismatch")
        if request.query_recording_id == reference.source_recording_id:
            raise _Refused("same_recording")
    except _Refused as refused:
        return EligibilityDecision(allowed=False, code=refused.code)
    return EligibilityDecision(allowed=True, code=ALLOWED)


def _require_shared(
    reference: ReferenceBinding,
    consent: object,
    ledger: object,
    ended: frozenset[str],
    *,
    now_ms: int,
    purpose: str,
) -> None:
    """Checks shared by both stages, in a fixed order: ledger, tombstone, consent, audio deadline."""
    if not _ledger_is_current(ledger, now_ms):
        raise _Refused("ledger_not_current")
    if reference.reference_id in ended:
        raise _Refused("reference_ended")
    # Only a ReuseConsent bound to exactly this reference and person counts. An intent row, its
    # confirm_consent flag, or another person's consent is treated as no consent at all.
    if (
        not isinstance(consent, ReuseConsent)
        or not _consent_is_well_formed(consent)
        or consent.consent_id != reference.consent_id
        or consent.subject_person_id != reference.person_id
    ):
        raise _Refused("reuse_consent_missing")
    if consent.revoked_at_ms is not None:
        raise _Refused("reuse_consent_revoked")
    if now_ms >= consent.expires_at_ms:
        raise _Refused("reuse_consent_expired")
    if purpose not in consent.purposes:
        raise _Refused("reuse_consent_missing")
    if now_ms >= reference.audio_deadline_ms:
        raise _Refused("audio_expired")


def _ledger_is_current(ledger: object, now_ms: int) -> bool:
    if not isinstance(ledger, LedgerFreshnessEvidence):
        return False
    if not (_checkpoint_is_well_formed(ledger.authoritative) and _checkpoint_is_well_formed(ledger.applied)):
        return False
    # Read for this decision, not reused from an earlier one: an old pair that still agrees with itself
    # (for example both restored from the same backup) is not proof of freshness.
    if not _is_ms(ledger.authoritative_read_at_ms) or ledger.authoritative_read_at_ms != now_ms:
        return False
    return ledger.applied == ledger.authoritative


def _checkpoint_is_well_formed(checkpoint: object) -> bool:
    return (
        isinstance(checkpoint, LedgerCheckpoint)
        and _is_ms(checkpoint.sequence)
        and isinstance(checkpoint.digest, str)
        and _DIGEST.fullmatch(checkpoint.digest) is not None
    )


def _consent_is_well_formed(consent: ReuseConsent) -> bool:
    """A malformed consent record is not a consent. It is refused, never repaired."""
    if not isinstance(consent.consent_id, str) or not _CONSENT_ID.fullmatch(consent.consent_id):
        return False
    if not isinstance(consent.subject_person_id, str) or not _PERSON_ID.fullmatch(consent.subject_person_id):
        return False
    if not isinstance(consent.purposes, frozenset) or not 1 <= len(consent.purposes) <= MAX_PURPOSES:
        return False
    if any(not isinstance(p, str) or len(p) > MAX_PURPOSE_LENGTH or not _PURPOSE.fullmatch(p) for p in consent.purposes):
        return False
    if not _is_ms(consent.expires_at_ms):
        return False
    return consent.revoked_at_ms is None or _is_ms(consent.revoked_at_ms)


def _tombstoned_ids(tombstones: object) -> frozenset[str]:
    if isinstance(tombstones, (str, bytes)) or not isinstance(tombstones, Collection):
        raise ReuseEligibilityInputError("tombstones must be a collection")
    if len(tombstones) > MAX_TOMBSTONES:
        raise ReuseEligibilityInputError(f"at most {MAX_TOMBSTONES} tombstones are allowed")
    ids = set()
    for tombstone in tombstones:
        if not isinstance(tombstone, ReferenceTombstone):
            raise ReuseEligibilityInputError("tombstones must hold ReferenceTombstone values")
        _check_pattern("tombstone.reference_id", tombstone.reference_id, _REFERENCE_ID)
        if tombstone.reason not in ENDED_REASONS:
            raise ReuseEligibilityInputError("tombstone.reason must be one of the ended reasons")
        _require_ms("tombstone.ended_at_ms", tombstone.ended_at_ms)
        ids.add(tombstone.reference_id)
    return frozenset(ids)


def _check_inventory(live_references: object, ended: frozenset[str]) -> Sequence[ReferenceBinding]:
    if isinstance(live_references, (str, bytes)) or not isinstance(live_references, Sequence):
        raise ReuseEligibilityInputError("live_references must be a sequence")
    if len(live_references) > PROPOSED_MAX_REFERENCES_TOTAL:
        raise ReuseEligibilityInputError("live_references exceeds the reference total")
    seen: set[str] = set()
    for index, item in enumerate(live_references):
        _check_reference(f"live_references[{index}]", item)
        if item.reference_id in seen:
            raise ReuseEligibilityInputError("live_references must not repeat a reference_id")
        # A tombstoned reference listed as live means the two were not read from one snapshot.
        if item.reference_id in ended:
            raise ReuseEligibilityInputError("live_references must not include an ended reference")
        seen.add(item.reference_id)
    return live_references


def _check_reference(name: str, reference: object) -> None:
    if not isinstance(reference, ReferenceBinding):
        raise ReuseEligibilityInputError(f"{name} must be a ReferenceBinding")
    _check_pattern(f"{name}.reference_id", reference.reference_id, _REFERENCE_ID)
    _check_pattern(f"{name}.person_id", reference.person_id, _PERSON_ID)
    _check_pattern(f"{name}.consent_id", reference.consent_id, _CONSENT_ID)
    _check_pattern(f"{name}.source_intent_id", reference.source_intent_id, _INTENT_ID)
    _check_pattern(f"{name}.source_recording_id", reference.source_recording_id, _RECORDING_ID)
    _check_spec(f"{name}.extractor", reference.extractor)
    _require_ms(f"{name}.audio_deadline_ms", reference.audio_deadline_ms)


def _check_request(request: object) -> None:
    if not isinstance(request, MatchRequest):
        raise ReuseEligibilityInputError("request must be a MatchRequest")
    if not isinstance(request.purpose, str) or not 1 <= len(request.purpose) <= MAX_PURPOSE_LENGTH:
        raise ReuseEligibilityInputError(f"request.purpose must be a string of 1-{MAX_PURPOSE_LENGTH} characters")
    _check_pattern("request.query_recording_id", request.query_recording_id, _RECORDING_ID)
    _check_spec("request.query_extractor", request.query_extractor)


def _check_spec(name: str, spec: object) -> None:
    # The preview's own rule, so an extractor accepted here is accepted when the reference is compared there.
    try:
        _check_extractor(name, spec)
    except VoiceMatchInputError as exc:
        raise ReuseEligibilityInputError(str(exc)) from exc


def _check_pattern(name: str, value: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ReuseEligibilityInputError(f"{name} must match {pattern.pattern}")


def _check_clock(now_ms: object) -> None:
    _require_ms("now_ms", now_ms)


def _require_ms(name: str, value: object) -> None:
    if not _is_ms(value):
        raise ReuseEligibilityInputError(f"{name} must be a non-negative integer")


def _is_ms(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
