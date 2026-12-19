"""Bounded enrollment of one human-confirmed voice span into the encrypted reference store (Issue #66, library only).

Nothing in the worker, API, MCP server or scheduler imports this module; only the default-off operator pilot
(``agentch voice-reference-pilot``, agentch/voice_reference_pilot.py) does. It adds no setting, route, archive schema,
default or dependency, and it needs the optional ``voice-references`` extra through the store. It never links,
names or relabels a speaker.

What one call does
------------------
:func:`enroll_reference` turns ONE granted voice reference intent (``vri_``) into ONE retained reference (``vrr_``)
under ONE explicitly named, already registered consent B (``vrc_``):

1. The intent setting must be on and the backend must expose a valid extractor.
2. In one read snapshot of the main database, the intent must exist and pass its fresh check now. Its person,
   recording and audio deadline become the reference binding. Nothing comes from a transcript, a provider label or
   a chunk id: the intent names a confirmed person, a linked slot and an exact span that an admin chose.
3. :meth:`ReferenceStore.lookup_reference` checks the caller-chosen reference id. If the same binding is already
   stored, the call returns ``already_enrolled`` without reading audio (a retry after a lost reply or a restart).
   Another binding under that id is ``reference_id_conflict``; a tombstoned id is ``reference_ended``. An intent
   that another reference id was already derived from, even one that has since ended, is ``intent_already_used``:
   after a stop, a new reference needs a new intent, as the reuse policy requires.
4. :meth:`ReferenceStore.preflight_retain` must allow the binding, so a missing, foreign, revoked or expired consent,
   a passed deadline, a used source recording, a full bound or a store behind the witness refuses before any audio
   is read.
5. :func:`agentch.voice_reference_probe.derive_reference_embedding` derives the vector from the writer-attested span
   and re-checks the intent and the file afterwards.
6. The vector and the span quality are encoded as payload version 1. Under the archive lock the caller rechecks
   eligibility, reserves the binding in the independent witness, and calls :meth:`ReferenceStore.retain`.
   It seals and commits the payload, deciding twice with fresh stamps. A failed store commit leaves the
   reservation in place. A retry still needs fresh authorization, a valid consent and the same binding.

The result holds only ``enrolled``, ``changed`` and one fixed code. It never carries a vector, id, path, name or key.
Only database errors, store open errors and interrupts propagate; malformed caller input raises before anything is
read.

Consent B is registered separately with :meth:`ReferenceStore.register_consent`, which asks the revocation witness
whether the consent was ever stopped. Registration and enrollment are separate calls on purpose: consent B is the
subject's agreement to retention and reuse, the intent is an admin's authorization to derive from one span, and
neither implies the other.

Residual race
-------------
The final intent and idempotency checks hold the archive write lock through the bounded store commit. Model work
never holds that lock. The archive gate refuses candidates after intent revocation. Stopping the stored
reference also requires an explicit ``purge-references --include-ended --apply`` or consent revocation.
Separate retention consent is rechecked by the store before its commit.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import nullcontext
from dataclasses import dataclass

from agentch import voice_reference_intents as intents
from agentch.config import Settings
from agentch.db import read_snapshot, transaction
from agentch.timeutil import Clock, to_ms
from agentch.voice_embedding import EmbeddingBackend, VoiceEmbeddingError, require_backend_spec
from agentch.voice_match_preview import ExtractorSpec
from agentch.voice_reference_eligibility import (
    CONSENT_ID_PATTERN,
    REFERENCE_ID_PATTERN,
    ReferenceBinding,
    ReuseEligibilityInputError,
)
from agentch.voice_reference_envelope import _check_key, _check_key_id
from agentch.voice_reference_payload import VoiceReferencePayloadError, encode_reference_payload
from agentch.voice_reference_probe import derive_reference_embedding
from agentch.voice_reference_store import ReferenceStore

ENROLLED = "enrolled"
ALREADY_ENROLLED = "already_enrolled"
# Codes this module adds. Every other refusal code is the probe's or the store's own fixed code.
ENROLLMENT_CODES = (
    "feature_disabled",        # the intent setting is off; nothing was read
    "invalid_backend",         # the backend exposes no valid ExtractorSpec
    "intent_not_found",        # no intent with this exact id
    "intent_not_usable",       # ended, expired, no longer eligible, or its bound facts changed
    "reference_id_conflict",   # the reference id is stored with another binding
    "reference_ended",         # the reference id has a tombstone; it is never reused
    "intent_already_used",     # another reference id, live or ended, was derived from this intent
    "authorization_changed",   # the derived facts differ from the binding checked before extraction
    "payload_refused",         # the derived vector or span cannot be encoded as a scoreable payload
)

_REFERENCE_ID = re.compile(REFERENCE_ID_PATTERN)
_CONSENT_ID = re.compile(CONSENT_ID_PATTERN)
_INTENT_ID = re.compile(intents.INTENT_ID_PATTERN)


@dataclass(frozen=True)
class EnrollmentResult:
    """Whether the reference is retained, whether this call retained it, and one fixed code. Nothing else."""

    enrolled: bool
    changed: bool
    code: str


class _Refused(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def enroll_reference(
    conn: sqlite3.Connection,
    settings: Settings,
    intent_id: str,
    backend: EmbeddingBackend,
    *,
    store: ReferenceStore,
    reference_id: str,
    consent_id: str,
    key: bytes,
    key_id: str,
    clock: Clock,
) -> EnrollmentResult:
    """Runs the steps in the module docstring for one intent. ``conn`` must not be inside a transaction.

    ``reference_id`` is chosen by the caller (``vrr_`` plus 32 random hex digits) and must be reused for a retry of
    the same enrollment, so a lost reply never creates a second reference. ``consent_id`` names the registered
    consent B explicitly; this function never looks a consent up by person. ``clock`` is the main database's
    clock; the store uses its own injected clock and trusted source. ``key`` is used for this call only.
    """
    if not isinstance(store, ReferenceStore):
        raise TypeError("store must be a ReferenceStore")
    if not isinstance(reference_id, str) or not _REFERENCE_ID.fullmatch(reference_id):
        raise ReuseEligibilityInputError(f"reference_id must match {REFERENCE_ID_PATTERN}")
    if not isinstance(consent_id, str) or not _CONSENT_ID.fullmatch(consent_id):
        raise ReuseEligibilityInputError(f"consent_id must match {CONSENT_ID_PATTERN}")
    if conn.in_transaction:
        raise ValueError("enrollment requires a connection outside a transaction")
    _check_key(key)
    _check_key_id(key_id)
    try:
        return _enroll(conn, settings, intent_id, backend, store, reference_id, consent_id, key, key_id, clock)
    except _Refused as refused:
        return EnrollmentResult(enrolled=False, changed=False, code=refused.code)


def _enroll(
    conn: sqlite3.Connection, settings: Settings, intent_id: str, backend: EmbeddingBackend, store: ReferenceStore,
    reference_id: str, consent_id: str, key: bytes, key_id: str, clock: Clock,
) -> EnrollmentResult:
    if settings.voice_reference_intents_enabled is not True:
        raise _Refused("feature_disabled")
    try:
        extractor = require_backend_spec(backend)
    except VoiceEmbeddingError:
        raise _Refused("invalid_backend") from None
    binding = _binding_for_usable_intent(conn, intent_id, reference_id, consent_id, extractor, clock)

    if _already_enrolled(store, binding):
        return EnrollmentResult(enrolled=True, changed=False, code=ALREADY_ENROLLED)
    conflict = store.enrollment_witness.enrollment_conflict(binding)
    if conflict:
        raise _Refused(conflict)
    preflight = store.preflight_retain(binding)
    if not preflight.allowed:
        raise _Refused(preflight.code)

    probed, derived = derive_reference_embedding(conn, settings, intent_id, backend, clock=clock)
    if not probed.succeeded or derived is None:
        raise _Refused(probed.code)
    derived_facts = (derived.person_id, derived.recording_id, derived.audio_deadline_ms, derived.embedding.extractor)
    if derived_facts != (binding.person_id, binding.source_recording_id, binding.audio_deadline_ms, extractor):
        raise _Refused("authorization_changed")
    try:
        payload = encode_reference_payload(derived.embedding.vector, extractor=extractor, span=derived.embedding.span)
    except VoiceReferencePayloadError:
        raise _Refused("payload_refused") from None
    finally:
        del derived

    # All enrollment writers take the archive lock before the separate store lock.
    # Recheck authorization and idempotency under that lock; no model work runs under it.
    with transaction(conn):
        current = _binding_for_usable_intent(conn, intent_id, reference_id, consent_id, extractor, clock)
        if current != binding:
            raise _Refused("authorization_changed")
        if _already_enrolled(store, binding):
            return EnrollmentResult(enrolled=True, changed=False, code=ALREADY_ENROLLED)
        # A restored store can predate the original enrollment. Reserve the binding in the independent
        # witness before the store commit. A crash in between permits only a retry of this exact binding.
        head = store.applied_checkpoint()
        preflight = store.preflight_retain(binding)
        if not preflight.allowed:
            raise _Refused(preflight.code)
        conflict = store.enrollment_witness.reserve_enrollment(binding, expected_head=head)
        if conflict:
            raise _Refused(conflict)
        decision = store.retain(binding, payload, key=key, key_id=key_id)
    del payload
    if decision.allowed:
        return EnrollmentResult(enrolled=True, changed=True, code=ENROLLED)
    if decision.code == "reference_id_reused" and _already_enrolled(store, binding):
        # A concurrent call with the same reference id and binding committed first: the same enrollment.
        return EnrollmentResult(enrolled=True, changed=False, code=ALREADY_ENROLLED)
    raise _Refused(decision.code)


def _binding_for_usable_intent(
    conn: sqlite3.Connection, intent_id: str, reference_id: str, consent_id: str, extractor: ExtractorSpec, clock: Clock,
) -> ReferenceBinding:
    """The reference binding of one intent that passes its fresh check now, read in one snapshot."""
    if not isinstance(intent_id, str) or not _INTENT_ID.fullmatch(intent_id):
        raise _Refused("intent_not_found")
    with (nullcontext() if conn.in_transaction else read_snapshot(conn)):
        row = intents.get(conn, intent_id)
        if row is None:
            raise _Refused("intent_not_found")
        if not intents.fresh_check(conn, row, now_ms=to_ms(clock()))["usable"]:
            raise _Refused("intent_not_usable")
        return ReferenceBinding(
            reference_id=reference_id,
            person_id=row["person_id"],
            consent_id=consent_id,
            source_intent_id=row["intent_id"],
            source_recording_id=row["recording_id"],
            extractor=extractor,
            audio_deadline_ms=row["audio_expires_at_ms"],
        )


def _already_enrolled(store: ReferenceStore, binding: ReferenceBinding) -> bool:
    """True if exactly this binding is stored and live. Refuses any other use of the reference id or the intent."""
    lookup = store.lookup_reference(binding.reference_id, source_intent_id=binding.source_intent_id)
    if not lookup.decision.allowed:
        raise _Refused(lookup.decision.code)
    if lookup.ended:
        raise _Refused("reference_ended")
    if lookup.binding is not None:
        if lookup.binding != binding:
            raise _Refused("reference_id_conflict")
        return True
    if lookup.intent_used_by_other:
        # One intent yields at most one reference. After a stop, a new reference needs a new intent.
        raise _Refused("intent_already_used")
    return False
