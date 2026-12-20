"""Encrypted SQLite storage slice for retained voice references (Issue #66, library only, not wired in).

Nothing in the worker, API, MCP server or scheduler imports this module; only the default-off operator pilot
(``agentch voice-reference-pilot``, agentch/voice_reference_pilot.py) does. It adds no setting, route or default,
it never touches the main Agentch database, and it needs the optional ``voice-references`` extra (through
``agentch.voice_reference_envelope``). It is a storage integration library, not a production reference store.

What it does
------------
* :func:`initialize_reference_store` creates a NEW, separate SQLite file (it refuses an existing path) with the
  ``vrs_`` tables, the store id and the applied checkpoint taken from a validated trusted stamp.
* :func:`open_reference_store` opens an initialized file read-write without creating it. A missing, partial or
  foreign schema raises :class:`ReferenceStoreError`; nothing is created or repaired on open or read.
* :meth:`ReferenceStore.retain` stores one reference: binding metadata plus the AES-256-GCM envelope sealed here.
  The envelope is the only persisted payload. The write commits only if ``check_retain`` allows, both before the
  insert and again, with a new stamp, immediately before COMMIT. Any failure rolls the whole transaction back.
* :meth:`ReferenceStore.open_for_match` returns the opened payload only if ``check_match`` allows. The envelope
  table is not read before that decision, and the payload is withheld unless a second stamp, read just before
  returning, still equals the applied checkpoint and the policy still allows.
* :meth:`ReferenceStore.read_match_snapshot` returns the stored binding and opened payload of EVERY reference that
  ``check_match`` allows for one request, read in ONE transaction between two fresh stamps, or a refusal and no
  bytes. It never truncates: more eligible references than the caller's bound is a refusal.
  :meth:`ReferenceStore.confirm_match_snapshot` later answers, in a new transaction with new stamps, whether the
  eligible set is still exactly that snapshot (same checkpoint, bindings, key id and envelope bytes).

Freshness, restore and clocks
-----------------------------
The authoritative checkpoint comes only from the injected :class:`TrustedCheckpointSource`, never from this file.
Each :class:`TrustedCheckpointStamp` names the store id and carries the source's own observation time. A stamp that
is unavailable, raises, is malformed, names another store, lies in the local future or is older than
:data:`MAX_TRUSTED_STAMP_AGE_MS` is refused. The policy is evaluated at the stamp's own time (never replaced by a
newer one), and the injected local clock must also be before the consent expiry and the audio deadline. An applied
checkpoint behind the stamp, for example in a restored older file, is refused before any envelope access.
The trusted source must belong to this deployment and live outside every file that can be restored with this one;
this module cannot prove that. The rechecks narrow, but do not remove, races with other systems: a stop published
after the last recheck is not seen by a caller that already holds the bytes.

Applying stops
--------------
:meth:`ReferenceStore.apply_consent_revocation` applies one published ``consent_revoked`` stop: tombstones, the
consent revocation, envelope deletion and the applied checkpoint commit together, and only directly after the
stop's predecessor. It does not decide whether the stop is on the trusted chain; replay with
``agentch.voice_reference_revocation_witness.replay_stops`` reads stops from the witness and calls it.
:meth:`ReferenceStore.apply_reference_end` records an individual tombstone and deletes its envelope in the
same transaction as the checkpoint. It never revokes the consent of other references.

Enrollment support
------------------
:meth:`ReferenceStore.register_consent` records one explicit consent B after asking the revocation witness, inside
the write transaction, whether that consent was ever stopped. :meth:`ReferenceStore.preflight_retain` and
:meth:`ReferenceStore.lookup_reference` are read-only helpers for ``agentch.voice_reference_enrollment``.

Not implemented here
--------------------
Consent revocation requests other than through the witness, automatic sweeping, key management and
rotation. No claim of secure deletion is made: SQLite may keep old pages, and Python cannot wipe the returned bytes.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from agentch.voice_match_preview import ExtractorSpec
from agentch.voice_reference_eligibility import (
    ALLOWED,
    CONSENT_ID_PATTERN,
    ENDED_REASONS,
    REFERENCE_ID_PATTERN,
    EndedReason,
    EligibilityDecision,
    LedgerCheckpoint,
    LedgerFreshnessEvidence,
    MatchRequest,
    MAX_TOMBSTONES,
    PROPOSED_MAX_REFERENCES_TOTAL,
    PURPOSE_RETAIN_REFERENCE,
    PURPOSE_SUGGEST_FOR_HUMAN_REVIEW,
    REFUSAL_CODES,
    ReferenceBinding,
    ReferenceTombstone,
    ReuseConsent,
    ReuseEligibilityInputError,
    _check_reference,
    _check_request,
    _checkpoint_is_well_formed,
    _consent_is_well_formed,
    _is_ms,
    _tombstoned_ids,
    check_match,
    check_retain,
)
from agentch.voice_reference_envelope import (
    MAX_ENVELOPE_BYTES,
    MIN_ENVELOPE_BYTES,
    ReferenceEnvelopeOpenError,
    _check_key,
    _check_key_id,
    open_reference_payload,
    seal_reference_payload,
)
from agentch.voice_reference_intents import INTENT_ID_PATTERN

SCHEMA_VERSION = 1
STORE_ID_PATTERN = r"^vrs_[0-9a-f]{32}$"
# Proposed bound: a stamp older than this by the local clock is stale. Not decided for production.
MAX_TRUSTED_STAMP_AGE_MS = 5_000
ENVELOPE_TABLE = "vrs_envelopes"

_SCHEMA = f"""
CREATE TABLE vrs_meta (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1), schema_version INTEGER NOT NULL, store_id TEXT NOT NULL
);
CREATE TABLE vrs_applied_checkpoint (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1), sequence INTEGER NOT NULL, digest TEXT NOT NULL
);
CREATE TABLE vrs_consents (
    consent_id TEXT PRIMARY KEY, subject_person_id TEXT NOT NULL, purposes TEXT NOT NULL,
    expires_at_ms INTEGER NOT NULL, revoked_at_ms INTEGER
);
CREATE TABLE vrs_references (
    reference_id TEXT PRIMARY KEY, person_id TEXT NOT NULL, consent_id TEXT NOT NULL,
    source_intent_id TEXT NOT NULL, source_recording_id TEXT NOT NULL,
    extractor_namespace TEXT NOT NULL, extractor_fingerprint TEXT NOT NULL, extractor_dimension INTEGER NOT NULL,
    audio_deadline_ms INTEGER NOT NULL, key_id TEXT NOT NULL
);
CREATE TABLE {ENVELOPE_TABLE} (
    reference_id TEXT PRIMARY KEY REFERENCES vrs_references(reference_id),
    envelope BLOB NOT NULL CHECK (typeof(envelope) = 'blob'
        AND length(envelope) BETWEEN {MIN_ENVELOPE_BYTES} AND {MAX_ENVELOPE_BYTES})
);
CREATE TABLE vrs_tombstones (reference_id TEXT PRIMARY KEY, reason TEXT NOT NULL, ended_at_ms INTEGER NOT NULL)
"""
_EXPECTED_TABLES = frozenset(
    {"vrs_meta", "vrs_applied_checkpoint", "vrs_consents", "vrs_references", ENVELOPE_TABLE, "vrs_tombstones"}
)
_BINDING_COLUMNS = (
    "reference_id, person_id, consent_id, source_intent_id, source_recording_id,"
    " extractor_namespace, extractor_fingerprint, extractor_dimension, audio_deadline_ms"
)
_STORE_ID = re.compile(STORE_ID_PATTERN)
_REFERENCE_ID = re.compile(REFERENCE_ID_PATTERN)
_CONSENT_ID = re.compile(CONSENT_ID_PATTERN)
_INTENT_ID = re.compile(INTENT_ID_PATTERN)
STOP_REASON_CONSENT_REVOKED = "consent_revoked"  # one of ENDED_REASONS; the tombstone reason this stop writes
REFERENCE_END_REASONS = frozenset(ENDED_REASONS) - {STOP_REASON_CONSENT_REVOKED}
# A snapshot leaves out a reference refused for one of these reasons: it is simply not authorized for the request.
# ledger_not_current is not among them, because every snapshot decision runs against a stamp already checked equal
# to the applied checkpoint; seeing it would mean the whole decision is not current.
_PER_REFERENCE_REFUSALS = frozenset(REFUSAL_CODES) - {"ledger_not_current"}
# The only purposes a consent may be registered with. A consent listing anything else (for example automatic
# relabeling) is refused at registration, although check_match would refuse such a purpose anyway.
REGISTRABLE_CONSENT_PURPOSES = frozenset({PURPOSE_RETAIN_REFERENCE, PURPOSE_SUGGEST_FOR_HUMAN_REVIEW})


class ReferenceStoreError(RuntimeError):
    """The file cannot be created or opened as an initialized store. Fixed messages: no path, id or key."""


class StopNotApplicable(ReferenceStoreError):
    """A stop is malformed or does not directly follow this file's applied checkpoint. Nothing was written."""


@dataclass(frozen=True)
class ConsentRevocationStop:
    """One published stop as read from the trusted witness: revoke one consent and advance the checkpoint."""

    consent_id: str
    revoked_at_ms: int            # the witness's publication time; becomes the revocation and tombstone time
    previous: LedgerCheckpoint    # the chain checkpoint this stop follows
    checkpoint: LedgerCheckpoint  # the chain checkpoint after this stop; previous.sequence + 1


@dataclass(frozen=True)
class ReferenceEndStop:
    """One permanent reference end, including when the restored store predates the reference itself."""

    reference_id: str
    reason: EndedReason
    published_at_ms: int
    previous: LedgerCheckpoint
    checkpoint: LedgerCheckpoint

    @property
    def sequence(self) -> int:
        return self.checkpoint.sequence

    @property
    def digest(self) -> str:
        return self.checkpoint.digest


@dataclass(frozen=True)
class TrustedCheckpointStamp:
    """One reading of the authoritative revocation checkpoint, time-stamped by the trusted source itself."""

    store_id: str                # the store this reading is for
    checkpoint: LedgerCheckpoint
    observed_at_ms: int          # the source's own clock reading; never taken from this database
    replay_from_genesis: LedgerCheckpoint | None = None  # a new store must replay individual permanent ends


class TrustedCheckpointSource(Protocol):
    """Reads the authoritative checkpoint from outside every restorable copy of the store. Injected by the caller."""

    def read_stamp(self, store_id: str) -> TrustedCheckpointStamp: ...


@runtime_checkable
class EnrollmentWitness(TrustedCheckpointSource, Protocol):
    """A trusted source that can remember a one-use intent independently of store backups."""

    def enrollment_conflict(self, binding: ReferenceBinding) -> str | None: ...

    def reserve_enrollment(self, binding: ReferenceBinding, *, expected_head: LedgerCheckpoint) -> str | None: ...


@dataclass(frozen=True)
class RetentionInventory:
    """Live bindings and consent deadlines (UTC ms), read without opening or selecting any envelope."""

    checkpoint: LedgerCheckpoint
    observed_at_ms: int
    entries: tuple[tuple[ReferenceBinding, int], ...] = field(repr=False)


# A caller's check of a snapshot's whole allowed set before decryption. True only if every binding may be opened.
BindingGate = Callable[[tuple[ReferenceBinding, ...]], bool]


class ConsentStopLookup(Protocol):
    """Answers whether the authority ever published a stop for a consent. The revocation witness implements it.

    Pass the same witness that serves as this store's trusted checkpoint source.
    """

    @property
    def store_id(self) -> str: ...

    def stop_for_consent(self, consent_id: str) -> object | None: ...


@dataclass(frozen=True)
class ConsentRegistration:
    """The outcome of one consent registration. ``changed`` is True only when this call inserted the row."""

    decision: EligibilityDecision
    changed: bool = False


@dataclass(frozen=True)
class ReferenceLookup:
    """Whether a reference id is already used, read at a fresh checkpoint. Metadata only, never the envelope.

    ``binding`` is set only when ``decision.allowed`` and the id exists; ``ended`` tells whether it has a tombstone.
    ``intent_used_by_other`` tells whether another reference id, live or ended, was derived from the same intent.
    """

    decision: EligibilityDecision
    binding: ReferenceBinding | None = None
    ended: bool = False
    intent_used_by_other: bool = False


@dataclass(frozen=True)
class OpenResult:
    """An eligibility-style decision and, only when it is allowed, the opened payload."""

    decision: EligibilityDecision
    payload: bytes | None = None


@dataclass(frozen=True)
class OpenedReference:
    """One reference in a match snapshot: its binding as stored and its opened payload."""

    binding: ReferenceBinding
    payload: bytes = field(repr=False, compare=False)


@dataclass(frozen=True)
class MatchSnapshot:
    """Every reference eligible for ``request`` at one applied checkpoint, or a refusal with nothing else.

    The other fields are set only when ``decision.allowed``. ``references`` is ordered by reference id.
    ``envelope_digests`` (reference id, SHA-256 of the stored envelope) lets
    :meth:`ReferenceStore.confirm_match_snapshot` notice a re-sealed or replaced envelope without decrypting again.
    """

    decision: EligibilityDecision
    request: MatchRequest | None = None
    applied_checkpoint: LedgerCheckpoint | None = None
    key_id: str | None = None
    references: tuple[OpenedReference, ...] = ()
    envelope_digests: tuple[tuple[str, str], ...] = field(default=(), repr=False)

    @property
    def reference_ids(self) -> tuple[str, ...]:
        return tuple(item.binding.reference_id for item in self.references)


class _Denied(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def initialize_reference_store(
    path: Path, *, store_id: str, trusted_source: TrustedCheckpointSource, clock_ms: Callable[[], int]
) -> None:
    """Create a new store. A witness with individual ends requires replay from genesis before any use."""
    _check_store_id(store_id)
    try:
        stamp, _ = _read_stamp(trusted_source, store_id, clock_ms)
    except _Denied as denied:
        raise ReferenceStoreError(f"trusted checkpoint not usable for initialization: {denied.code}") from None
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        raise ReferenceStoreError("path already exists; initialization never reuses a file") from None
    try:
        conn = _connect(path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            for statement in _SCHEMA.split(";"):
                conn.execute(statement)
            conn.execute("INSERT INTO vrs_meta VALUES (1, ?, ?)", (SCHEMA_VERSION, store_id))
            initial = stamp.replay_from_genesis or stamp.checkpoint
            conn.execute("INSERT INTO vrs_applied_checkpoint VALUES (1, ?, ?)",
                         (initial.sequence, initial.digest))
            conn.execute("COMMIT")
        finally:
            conn.close()
    except BaseException:
        os.unlink(path)  # created by this call and holds no committed store
        raise


def open_reference_store(
    path: Path, *, store_id: str, trusted_source: TrustedCheckpointSource, clock_ms: Callable[[], int]
) -> ReferenceStore:
    """Opens an initialized store; never creates, migrates or repairs. Close it with ``close()``."""
    _check_store_id(store_id)
    conn = _connect(path)
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        initialized = tables == _EXPECTED_TABLES
        meta = conn.execute("SELECT schema_version, store_id FROM vrs_meta").fetchall() if initialized else []
        checkpoints = conn.execute("SELECT count(*) FROM vrs_applied_checkpoint").fetchone()[0] if initialized else 0
    except sqlite3.DatabaseError:
        conn.close()
        raise ReferenceStoreError("file is not a readable reference store") from None
    if meta != [(SCHEMA_VERSION, store_id)] or checkpoints != 1:
        conn.close()
        raise ReferenceStoreError("file is not an initialized reference store for this store id")
    return ReferenceStore(conn, store_id, trusted_source, clock_ms)


class ReferenceStore:
    """One explicit connection to one store file. Each operation runs in its own explicit transaction."""

    def __init__(
        self, conn: sqlite3.Connection, store_id: str, source: TrustedCheckpointSource, clock_ms: Callable[[], int]
    ) -> None:
        self._conn = conn
        self._store_id = store_id
        self._source = source
        self._clock_ms = clock_ms

    @property
    def store_id(self) -> str:
        return self._store_id

    @property
    def enrollment_witness(self) -> EnrollmentWitness:
        """Require durable intent reservations when deriving new references through the enrollment API."""
        if not isinstance(self._source, EnrollmentWitness):
            raise ReferenceStoreError("enrollment requires a witness that supports single-use intents")
        return self._source

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ReferenceStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def retain(self, binding: ReferenceBinding, payload: bytes, *, key: bytes, key_id: str) -> EligibilityDecision:
        """Seals ``payload`` for ``binding`` and commits metadata plus envelope together, only if eligibility allows.

        ``key`` is used for this call only; it is never stored or logged. Invalid caller input raises the
        eligibility or envelope input error, and nothing is written.
        """
        _check_reference("binding", binding)
        _check_key(key)
        _check_key_id(key_id)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._decide_retain(binding, inserted=False)
            envelope = seal_reference_payload(payload, binding, key=key, key_id=key_id)
            extractor = binding.extractor
            self._conn.execute(
                "INSERT INTO vrs_references VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (binding.reference_id, binding.person_id, binding.consent_id, binding.source_intent_id,
                 binding.source_recording_id, extractor.namespace, extractor.fingerprint, extractor.dimension,
                 binding.audio_deadline_ms, key_id),
            )
            self._conn.execute(f"INSERT INTO {ENVELOPE_TABLE} VALUES (?, ?)", (binding.reference_id, envelope))
            self._decide_retain(binding, inserted=True)  # new stamp and expiry check just before COMMIT
            self._conn.execute("COMMIT")
        except _Denied as denied:
            self._conn.execute("ROLLBACK")
            return EligibilityDecision(allowed=False, code=denied.code)
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        return EligibilityDecision(allowed=True, code=ALLOWED)

    def open_for_match(self, reference_id: str, request: MatchRequest, *, key: bytes, key_id: str) -> OpenResult:
        """Returns the opened payload only if eligibility allows now; otherwise a refusal code and no bytes.

        An initial policy or freshness refusal never reads the envelope table or decrypts. Allowed bytes may go
        only to the match preview,
        whose result still needs a human. ``key`` is never stored or logged.
        """
        if not isinstance(reference_id, str) or not _REFERENCE_ID.fullmatch(reference_id):
            raise ReuseEligibilityInputError(f"reference_id must match {REFERENCE_ID_PATTERN}")
        _check_request(request)
        _check_key(key)
        _check_key_id(key_id)
        self._conn.execute("BEGIN DEFERRED")
        try:
            binding, stored_key_id = self._decide_match(reference_id, request)
            if stored_key_id != key_id:
                raise _Denied("envelope_rejected")
            payload = self._open_envelope(binding, key=key, key_id=key_id)
            self._decide_match(reference_id, request)  # new stamp and expiry check just before returning
        except _Denied as denied:
            return OpenResult(EligibilityDecision(allowed=False, code=denied.code))
        finally:
            self._conn.execute("COMMIT")  # read-only: ends the snapshot
        return OpenResult(EligibilityDecision(allowed=True, code=ALLOWED), payload)

    def read_match_snapshot(
        self, request: MatchRequest, *, key: bytes, key_id: str, max_references: int,
        binding_gate: BindingGate | None = None,
    ) -> MatchSnapshot:
        """Opens EVERY reference that ``check_match`` allows for ``request``, in one read transaction.

        Inside that transaction the store reads a fresh stamp, decides each live reference, refuses if more than
        ``max_references`` are allowed (before any decryption), opens each allowed envelope, then reads a new stamp
        and decides again; the allowed set must not have changed. A reference refused by the policy is left out.
        Any stamp, checkpoint, metadata or envelope problem refuses the whole snapshot and returns no bytes, so a
        caller never receives a partial set. ``key`` is never stored or logged.

        ``binding_gate``, if given, is called once with the bindings of the whole allowed set after the bound check
        and before any envelope is selected or opened, while this read transaction is held. Unless it returns
        exactly ``True``, the whole snapshot is refused with ``binding_gate_refused``, or with
        ``binding_gate_unavailable`` if it raised. A gate can never remove single references from the set.
        """
        _check_request(request)
        _check_key(key)
        _check_key_id(key_id)
        _check_max_references(max_references)
        if binding_gate is not None and not callable(binding_gate):
            raise TypeError("binding_gate must be callable")
        if request.purpose != PURPOSE_SUGGEST_FOR_HUMAN_REVIEW:
            return MatchSnapshot(EligibilityDecision(allowed=False, code="purpose_not_permitted"))
        self._conn.execute("BEGIN DEFERRED")
        try:
            eligible = self._eligible_for_snapshot(request)
            if len(eligible) > max_references:
                raise _Denied("snapshot_over_bound")  # never truncate: a dropped reference may be the rival
            if any(stored_key_id != key_id for _, stored_key_id in eligible):
                raise _Denied("envelope_rejected")
            if binding_gate is not None:
                _require_gate_allows(binding_gate, tuple(binding for binding, _ in eligible))
            opened: list[OpenedReference] = []
            digests: list[tuple[str, str]] = []
            for binding, _ in eligible:
                envelope = self._select_envelope(binding)
                opened.append(OpenedReference(binding, _open_selected(envelope, binding, key=key, key_id=key_id)))
                digests.append((binding.reference_id, hashlib.sha256(envelope).hexdigest()))
            # A new stamp and new decisions just before returning. Same transaction, so only the clock and the
            # authority can have moved.
            if self._eligible_for_snapshot(request) != eligible:
                raise _Denied("snapshot_changed")
            applied = self._applied()
        except _Denied as denied:
            return MatchSnapshot(EligibilityDecision(allowed=False, code=denied.code))
        finally:
            self._conn.execute("COMMIT")  # read-only: ends the snapshot
        return MatchSnapshot(EligibilityDecision(allowed=True, code=ALLOWED), request, applied, key_id,
                             tuple(opened), tuple(digests))

    def confirm_match_snapshot(self, snapshot: MatchSnapshot) -> EligibilityDecision:
        """Allowed only if, now, the eligible set for the snapshot's request is exactly the snapshot.

        Runs in a new read transaction between two new stamps. The applied checkpoint must be the snapshot's (any
        stop applied or replayed since then refuses), and the eligible references must have the same ids, bindings,
        key id and envelope bytes. A removed, changed or newly eligible reference refuses with ``snapshot_changed``.
        Nothing is decrypted or returned.
        """
        if not isinstance(snapshot, MatchSnapshot) or not snapshot.decision.allowed:
            raise ReuseEligibilityInputError("snapshot must be an allowed MatchSnapshot")
        expected = [(item.binding, snapshot.key_id) for item in snapshot.references]
        self._conn.execute("BEGIN DEFERRED")
        try:
            current = self._eligible_for_snapshot(snapshot.request)
            if self._applied() != snapshot.applied_checkpoint or current != expected:
                raise _Denied("snapshot_changed")
            digests = tuple((binding.reference_id, hashlib.sha256(self._select_envelope(binding)).hexdigest())
                            for binding, _ in current)
            if digests != snapshot.envelope_digests:
                raise _Denied("snapshot_changed")
            if self._eligible_for_snapshot(snapshot.request) != current:  # a new stamp just before answering
                raise _Denied("snapshot_changed")
        except _Denied as denied:
            return EligibilityDecision(allowed=False, code=denied.code)
        finally:
            self._conn.execute("COMMIT")  # read-only: ends the snapshot
        return EligibilityDecision(allowed=True, code=ALLOWED)

    # --- enrollment support ----------------------------------------------------------------------------------------

    def register_consent(
        self, consent: ReuseConsent, *, stop_lookup: ConsentStopLookup, explicit_consent: bool
    ) -> ConsentRegistration:
        """Records one retention and reuse consent (consent B), only if it is explicit, new or identical, and unstopped.

        ``explicit_consent`` must be exactly True: the caller asserts that the subject agreed to the listed purposes
        until ``expires_at_ms``. Who agreed, when and how is recorded outside this store, as for an intent's
        ``confirm_consent``. Nothing is inferred from an intent, a link or a transcript.

        In one write transaction, between two fresh stamps that must equal the applied checkpoint, the witness is
        asked whether the consent was ever stopped. Holding the write lock keeps replay from applying a stop in
        between, and the second stamp refuses a stop published after the lookup. A consent id that the witness
        stopped is refused for good, even if this file never held it (for example a store rebuilt from nothing).

        An identical existing, unrevoked consent returns ``changed`` False (a safe retry). Any other existing row
        with that id is ``consent_conflict``; a row is never updated. Refusal codes: ``explicit_consent_missing``,
        ``purpose_not_permitted``, ``reuse_consent_revoked``, ``consent_conflict``, ``reuse_consent_expired``,
        ``revocation_lookup_unavailable`` and the stamp codes of the other operations. Malformed input raises
        ReuseEligibilityInputError; a lookup for another store id raises ReferenceStoreError. Nothing is written
        on any refusal.
        """
        if explicit_consent is not True:
            return ConsentRegistration(EligibilityDecision(allowed=False, code="explicit_consent_missing"))
        if not isinstance(consent, ReuseConsent) or not _consent_is_well_formed(consent):
            raise ReuseEligibilityInputError("consent must be a well-formed ReuseConsent")
        if consent.revoked_at_ms is not None:
            raise ReuseEligibilityInputError("consent.revoked_at_ms must be None for a new registration")
        if getattr(stop_lookup, "store_id", None) != self._store_id:
            raise ReferenceStoreError("stop lookup belongs to another store")
        if not consent.purposes <= REGISTRABLE_CONSENT_PURPOSES:
            return ConsentRegistration(EligibilityDecision(allowed=False, code="purpose_not_permitted"))
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            stamp, local_now = self._stamp_matching_applied()
            try:
                stopped = stop_lookup.stop_for_consent(consent.consent_id)
            except Exception:
                raise _Denied("revocation_lookup_unavailable") from None
            if stopped is not None:
                raise _Denied("reuse_consent_revoked")
            existing = self._conn.execute(
                "SELECT subject_person_id, purposes, expires_at_ms, revoked_at_ms FROM vrs_consents"
                " WHERE consent_id = ?", (consent.consent_id,)).fetchone()
            if existing is not None and existing[3] is not None:
                raise _Denied("reuse_consent_revoked")
            identical = existing is not None and (
                existing[0] == consent.subject_person_id
                and isinstance(existing[1], str) and frozenset(existing[1].split(",")) == consent.purposes
                and existing[2] == consent.expires_at_ms
            )
            if existing is not None and not identical:
                raise _Denied("consent_conflict")
            if consent.expires_at_ms <= max(stamp.observed_at_ms, local_now):
                raise _Denied("reuse_consent_expired")
            if existing is None:
                self._conn.execute("INSERT INTO vrs_consents VALUES (?, ?, ?, ?, NULL)",
                                   (consent.consent_id, consent.subject_person_id,
                                    ",".join(sorted(consent.purposes)), consent.expires_at_ms))
            self._stamp_matching_applied()  # a stop published after the lookup moves the authority: refused
            self._conn.execute("COMMIT")
        except _Denied as denied:
            self._conn.execute("ROLLBACK")
            return ConsentRegistration(EligibilityDecision(allowed=False, code=denied.code))
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        return ConsentRegistration(EligibilityDecision(allowed=True, code=ALLOWED), changed=existing is None)

    def preflight_retain(self, binding: ReferenceBinding) -> EligibilityDecision:
        """Read-only: would :meth:`retain` allow ``binding`` now? Lets a caller refuse before reading any audio.

        The same checks as the first decision of ``retain`` (fresh stamp, consent, tombstones, bounds, deadlines),
        in one read transaction. It is advice only: ``retain`` decides again, twice, before it commits.
        """
        _check_reference("binding", binding)
        self._conn.execute("BEGIN DEFERRED")
        try:
            self._decide_retain(binding, inserted=False)
        except _Denied as denied:
            return EligibilityDecision(allowed=False, code=denied.code)
        finally:
            self._conn.execute("COMMIT")  # read-only: ends the snapshot
        return EligibilityDecision(allowed=True, code=ALLOWED)

    def lookup_reference(self, reference_id: str, *, source_intent_id: str) -> ReferenceLookup:
        """The stored binding of ``reference_id``, whether it ended, and whether ``source_intent_id`` was used by
        another reference id, all read at a fresh checkpoint.

        For idempotent enrollment retries and for refusing a second reference from one intent: an ended reference
        keeps its metadata row, so a new consent cannot re-derive from the intent of a stopped reference. Never
        reads the envelope table. A stamp or checkpoint problem refuses with the usual codes, so a restored older
        file never reports a reference the authority has since stopped.
        """
        if not isinstance(reference_id, str) or not _REFERENCE_ID.fullmatch(reference_id):
            raise ReuseEligibilityInputError(f"reference_id must match {REFERENCE_ID_PATTERN}")
        if not isinstance(source_intent_id, str) or not _INTENT_ID.fullmatch(source_intent_id):
            raise ReuseEligibilityInputError(f"source_intent_id must match {INTENT_ID_PATTERN}")
        self._conn.execute("BEGIN DEFERRED")
        try:
            self._stamp_matching_applied()
            row = self._conn.execute(f"SELECT {_BINDING_COLUMNS} FROM vrs_references WHERE reference_id = ?",
                                     (reference_id,)).fetchone()
            ended = self._conn.execute("SELECT 1 FROM vrs_tombstones WHERE reference_id = ?",
                                       (reference_id,)).fetchone() is not None
            intent_used_by_other = self._conn.execute(
                "SELECT 1 FROM vrs_references WHERE source_intent_id = ? AND reference_id != ? LIMIT 1",
                (source_intent_id, reference_id)).fetchone() is not None
        except _Denied as denied:
            return ReferenceLookup(EligibilityDecision(allowed=False, code=denied.code))
        finally:
            self._conn.execute("COMMIT")  # read-only: ends the snapshot
        binding = None if row is None else _binding_from_row(row)
        return ReferenceLookup(EligibilityDecision(allowed=True, code=ALLOWED), binding, ended, intent_used_by_other)

    # --- applying published stops --------------------------------------------------------------------------------

    def retention_inventory(self) -> RetentionInventory:
        """Read all live ids and deadlines under one snapshot, bracketed by current witness stamps.

        Never infer expiry from invalid metadata. A caller publishing ends must compare the returned
        checkpoint and time with the witness again, since the witness has its own write transaction.
        """
        self._conn.execute("BEGIN DEFERRED")
        try:
            first, _ = self._stamp_matching_applied()
            _tombstoned_ids(self._tombstones())
            entries = []
            for binding in self._live_bindings():
                _check_reference("binding", binding)
                consent = self._consent(binding.consent_id)
                if (consent is None or not _consent_is_well_formed(consent)
                        or consent.subject_person_id != binding.person_id or consent.revoked_at_ms is not None
                        or PURPOSE_RETAIN_REFERENCE not in consent.purposes):
                    raise ReferenceStoreError("invalid retention consent metadata")
                entries.append((binding, consent.expires_at_ms))
            last, _ = self._stamp_matching_applied()
            if last.observed_at_ms < first.observed_at_ms:
                raise ReferenceStoreError("witness clock moved backwards during inventory")
            return RetentionInventory(last.checkpoint, last.observed_at_ms, tuple(entries))
        except _Denied as denied:
            if denied.code == "store_behind_authority":
                raise ReferenceStoreError("store behind witness; run 'replay' first") from None
            raise ReferenceStoreError("cannot read current retention metadata") from None
        except ReuseEligibilityInputError:
            raise ReferenceStoreError("invalid retention metadata") from None
        finally:
            self._conn.execute("ROLLBACK")

    def applied_checkpoint(self) -> LedgerCheckpoint:
        """This file's applied checkpoint, read in its own transaction. Raises StopNotApplicable if malformed."""
        self._conn.execute("BEGIN DEFERRED")
        try:
            applied = self._applied()
        except _Denied:
            raise StopNotApplicable("applied checkpoint is missing or duplicated") from None
        finally:
            self._conn.execute("COMMIT")  # read-only: ends the snapshot
        if not _checkpoint_is_well_formed(applied):
            raise StopNotApplicable("applied checkpoint is malformed")
        return applied

    def apply_consent_revocation(self, stop: ConsentRevocationStop) -> bool:
        """Applies one published stop in one write transaction. True if applied, False if exactly it already was.

        In one COMMIT: every reference of the consent without a tombstone gets one (reason ``consent_revoked``),
        the consent row, if this file has it, is marked revoked, those references' envelopes are deleted, and the
        applied checkpoint becomes ``stop.checkpoint``. A stop for a consent this file never held still advances
        the checkpoint, so the chain stays continuous. Raises StopNotApplicable, writing nothing, if the stop is
        malformed or the applied checkpoint is neither ``stop.previous`` nor ``stop.checkpoint``.

        This method trusts its caller to pass stops read from the witness chain. A forged stop leaves this file
        ahead of the authority, and every later access is then refused with ``checkpoint_mismatch``.
        """
        _check_stop(stop)
        return self._apply_stop(stop)

    def apply_reference_end(self, stop: ReferenceEndStop) -> bool:
        """Apply a witness stop for one id, leaving its consent and all other references unchanged.

        As for consent revocation, the caller must read the stop from the trusted chain. Returns False
        for an already applied stop. An earlier end reason stays permanent, including after a restore.
        """
        if not (isinstance(stop, ReferenceEndStop)
                and isinstance(stop.reference_id, str) and _REFERENCE_ID.fullmatch(stop.reference_id)
                and isinstance(stop.reason, str) and stop.reason in REFERENCE_END_REASONS
                and _is_ms(stop.published_at_ms)
                and _checkpoint_is_well_formed(stop.previous) and _checkpoint_is_well_formed(stop.checkpoint)
                and stop.sequence == stop.previous.sequence + 1):
            raise StopNotApplicable("reference end is malformed")
        return self._apply_stop(stop)

    def _apply_stop(self, stop: ConsentRevocationStop | ReferenceEndStop) -> bool:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            applied = self._applied()
            if applied == stop.checkpoint:
                self._conn.execute("COMMIT")
                return False
            if applied != stop.previous:
                raise StopNotApplicable("stop does not directly follow the applied checkpoint")
            if isinstance(stop, ReferenceEndStop):
                self._conn.execute(
                    "INSERT INTO vrs_tombstones VALUES (?, ?, ?) ON CONFLICT(reference_id) DO NOTHING",
                    (stop.reference_id, stop.reason, stop.published_at_ms),
                )
                self._conn.execute(f"DELETE FROM {ENVELOPE_TABLE} WHERE reference_id = ?", (stop.reference_id,))
            else:
                self._apply_consent_rows(stop)
            self._conn.execute("UPDATE vrs_applied_checkpoint SET sequence = ?, digest = ?",
                               (stop.checkpoint.sequence, stop.checkpoint.digest))
            self._conn.execute("COMMIT")
        except _Denied:
            self._conn.execute("ROLLBACK")
            raise StopNotApplicable("applied checkpoint is missing or duplicated") from None
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        return True

    def _apply_consent_rows(self, stop: ConsentRevocationStop) -> None:
        self._conn.execute(
            "INSERT INTO vrs_tombstones SELECT reference_id, ?, ? FROM vrs_references WHERE consent_id = ?"
            " AND reference_id NOT IN (SELECT reference_id FROM vrs_tombstones)",
            (STOP_REASON_CONSENT_REVOKED, stop.revoked_at_ms, stop.consent_id),
        )
        self._conn.execute("UPDATE vrs_consents SET revoked_at_ms = ? WHERE consent_id = ?"
                           " AND revoked_at_ms IS NULL", (stop.revoked_at_ms, stop.consent_id))
        self._conn.execute(f"DELETE FROM {ENVELOPE_TABLE} WHERE reference_id IN"
                           " (SELECT reference_id FROM vrs_references WHERE consent_id = ?)", (stop.consent_id,))

    # --- decisions: they read metadata only, never the envelope table --------------------------------------------

    def _decide_retain(self, binding: ReferenceBinding, *, inserted: bool) -> None:
        stamp, local_now = self._stamp_matching_applied()
        consent = self._consent(binding.consent_id)
        try:
            live = [item for item in self._live_bindings() if not (inserted and item == binding)]
            decision = check_retain(binding, consent, live_references=live, tombstones=self._tombstones(),
                                    ledger=_evidence(stamp, self._applied()), now_ms=stamp.observed_at_ms)
        except ReuseEligibilityInputError:
            raise _Denied("stored_metadata_invalid") from None  # the caller's binding was validated before
        _require_allowed_now(decision, binding, consent, local_now)

    def _decide_match(self, reference_id: str, request: MatchRequest) -> tuple[ReferenceBinding, object]:
        stamp, local_now = self._stamp_matching_applied()
        row = self._conn.execute(f"SELECT {_BINDING_COLUMNS}, key_id FROM vrs_references WHERE reference_id = ?",
                                 (reference_id,)).fetchone()
        if row is None:
            raise _Denied("reference_unknown")
        binding = _binding_from_row(row)
        consent = self._consent(binding.consent_id)
        try:
            decision = check_match(binding, consent, request=request, tombstones=self._tombstones(),
                                   ledger=_evidence(stamp, self._applied()), now_ms=stamp.observed_at_ms)
        except ReuseEligibilityInputError:
            raise _Denied("stored_metadata_invalid") from None  # the request was validated before
        _require_allowed_now(decision, binding, consent, local_now)
        return binding, row[9]

    def _eligible_for_snapshot(self, request: MatchRequest) -> list[tuple[ReferenceBinding, object]]:
        """With a newly read stamp, every live (binding, stored key id) that check_match allows, by reference id.

        A per-reference policy refusal leaves that reference out; any other problem raises _Denied for the whole
        snapshot. The caller holds the read transaction, so all rows come from one database state.
        """
        stamp, local_now = self._stamp_matching_applied()
        ledger = _evidence(stamp, self._applied())
        tombstones = self._tombstones()
        try:
            _tombstoned_ids(tombstones)  # validates the whole list once
        except ReuseEligibilityInputError:
            raise _Denied("stored_metadata_invalid") from None
        # check_match only asks whether its own reference id is ended. Passing just that reference's tombstones
        # keeps the snapshot linear in references plus tombstones instead of their product.
        tombstones_by_id: dict[str, list[ReferenceTombstone]] = {}
        for tombstone in tombstones:
            tombstones_by_id.setdefault(tombstone.reference_id, []).append(tombstone)
        eligible = []
        for binding, stored_key_id in self._live_rows():
            consent = self._consent(binding.consent_id)
            try:
                decision = check_match(binding, consent, request=request,
                                       tombstones=tombstones_by_id.get(binding.reference_id, []), ledger=ledger,
                                       now_ms=stamp.observed_at_ms)
            except ReuseEligibilityInputError:
                raise _Denied("stored_metadata_invalid") from None  # the request was validated before
            try:
                _require_allowed_now(decision, binding, consent, local_now)
            except _Denied as refused:
                if refused.code in _PER_REFERENCE_REFUSALS:
                    continue
                raise
            eligible.append((binding, stored_key_id))
        return eligible

    def _stamp_matching_applied(self) -> tuple[TrustedCheckpointStamp, int]:
        """A newly read, valid, fresh stamp that equals this file's applied checkpoint in the open transaction."""
        stamp, local_now = _read_stamp(self._source, self._store_id, self._clock_ms)
        applied = self._applied()
        if not _checkpoint_is_well_formed(applied):
            raise _Denied("stored_metadata_invalid")
        if applied.sequence < stamp.checkpoint.sequence:
            raise _Denied("store_behind_authority")  # for example a restored older copy
        if applied != stamp.checkpoint:
            raise _Denied("checkpoint_mismatch")
        return stamp, local_now

    def _open_envelope(self, binding: ReferenceBinding, *, key: bytes, key_id: str) -> bytes:
        """Only after an allowed decision. Checks type and size first, then selects and opens the bytes."""
        return _open_selected(self._select_envelope(binding), binding, key=key, key_id=key_id)

    def _select_envelope(self, binding: ReferenceBinding) -> bytes:
        """Only after an allowed decision. Checks type and size before selecting the bytes."""
        shape = self._conn.execute(f"SELECT typeof(envelope), length(envelope) FROM {ENVELOPE_TABLE}"
                                   " WHERE reference_id = ?", (binding.reference_id,)).fetchone()
        if shape is None or shape[0] != "blob" or not MIN_ENVELOPE_BYTES <= shape[1] <= MAX_ENVELOPE_BYTES:
            raise _Denied("envelope_invalid")
        (envelope,) = self._conn.execute(f"SELECT envelope FROM {ENVELOPE_TABLE} WHERE reference_id = ?",
                                         (binding.reference_id,)).fetchone()
        return envelope

    # --- metadata reads ----------------------------------------------------------------------------------------

    def _applied(self) -> LedgerCheckpoint:
        rows = self._conn.execute("SELECT sequence, digest FROM vrs_applied_checkpoint LIMIT 2").fetchall()
        if len(rows) != 1:
            raise _Denied("stored_metadata_invalid")
        return LedgerCheckpoint(sequence=rows[0][0], digest=rows[0][1])

    def _consent(self, consent_id: str) -> ReuseConsent | None:
        row = self._conn.execute("SELECT consent_id, subject_person_id, purposes, expires_at_ms, revoked_at_ms"
                                 " FROM vrs_consents WHERE consent_id = ?", (consent_id,)).fetchone()
        if row is None or not isinstance(row[2], str):
            return None  # absent or malformed: no consent, never repaired
        return ReuseConsent(row[0], row[1], frozenset(row[2].split(",")), row[3], row[4])

    def _live_bindings(self) -> list[ReferenceBinding]:
        return [binding for binding, _ in self._live_rows()]

    def _live_rows(self) -> list[tuple[ReferenceBinding, object]]:
        """Every reference without a tombstone and its stored key id, ordered by reference id; bounded."""
        rows = self._conn.execute(f"SELECT {_BINDING_COLUMNS}, key_id FROM vrs_references WHERE reference_id NOT IN"
                                  " (SELECT reference_id FROM vrs_tombstones) ORDER BY reference_id LIMIT ?",
            (PROPOSED_MAX_REFERENCES_TOTAL + 1,),
        ).fetchall()
        if len(rows) > PROPOSED_MAX_REFERENCES_TOTAL:
            raise _Denied("stored_metadata_invalid")
        return [(_binding_from_row(row), row[9]) for row in rows]

    def _tombstones(self) -> list[ReferenceTombstone]:
        rows = self._conn.execute(
            "SELECT reference_id, reason, ended_at_ms FROM vrs_tombstones LIMIT ?", (MAX_TOMBSTONES + 1,),
        ).fetchall()
        if len(rows) > MAX_TOMBSTONES:
            raise _Denied("stored_metadata_invalid")
        return [ReferenceTombstone(*row) for row in rows]


def _binding_from_row(row: tuple) -> ReferenceBinding:
    return ReferenceBinding(row[0], row[1], row[2], row[3], row[4], ExtractorSpec(row[5], row[6], row[7]), row[8])


def _open_selected(envelope: bytes, binding: ReferenceBinding, *, key: bytes, key_id: str) -> bytes:
    try:
        return open_reference_payload(envelope, binding, key=key, key_id=key_id)
    except ReferenceEnvelopeOpenError:
        raise _Denied("envelope_rejected") from None


def _require_gate_allows(binding_gate: BindingGate, bindings: tuple[ReferenceBinding, ...]) -> None:
    """Refuses the whole snapshot unless the caller's gate answers exactly True. Runs before any decryption."""
    try:
        allowed = binding_gate(bindings)
    except Exception:  # the gate's own data (for example another database) is unreadable: fail closed
        raise _Denied("binding_gate_unavailable") from None
    if allowed is not True:
        raise _Denied("binding_gate_refused")


def _check_stop(stop: object) -> None:
    well_formed = (
        isinstance(stop, ConsentRevocationStop)
        and isinstance(stop.consent_id, str) and _CONSENT_ID.fullmatch(stop.consent_id) is not None
        and _is_ms(stop.revoked_at_ms)
        and _checkpoint_is_well_formed(stop.previous) and _checkpoint_is_well_formed(stop.checkpoint)
        and stop.checkpoint.sequence == stop.previous.sequence + 1
    )
    if not well_formed:
        raise StopNotApplicable("stop is malformed")


def _check_max_references(max_references: object) -> None:
    if not _is_ms(max_references) or not 1 <= max_references <= PROPOSED_MAX_REFERENCES_TOTAL:
        raise ReuseEligibilityInputError(f"max_references must be an integer in [1, {PROPOSED_MAX_REFERENCES_TOTAL}]")


def _evidence(stamp: TrustedCheckpointStamp, applied: LedgerCheckpoint) -> LedgerFreshnessEvidence:
    # The authoritative side and its read time come only from the stamp; the applied side only from this file.
    return LedgerFreshnessEvidence(authoritative=stamp.checkpoint, authoritative_read_at_ms=stamp.observed_at_ms,
                                   applied=applied)


def _read_stamp(
    source: TrustedCheckpointSource, store_id: str, clock_ms: Callable[[], int]
) -> tuple[TrustedCheckpointStamp, int]:
    """Returns a valid stamp and the local clock reading. Unavailable, malformed, foreign, future or stale: refused."""
    try:
        stamp = source.read_stamp(store_id)
    except Exception:
        raise _Denied("trusted_stamp_unavailable") from None
    if (
        not isinstance(stamp, TrustedCheckpointStamp)
        or stamp.store_id != store_id
        or not _checkpoint_is_well_formed(stamp.checkpoint)
        or not _is_ms(stamp.observed_at_ms)
        or (stamp.replay_from_genesis is not None
            and (not _checkpoint_is_well_formed(stamp.replay_from_genesis)
                 or stamp.replay_from_genesis.sequence != 0))
    ):
        raise _Denied("trusted_stamp_invalid")
    try:
        local_now = clock_ms()
    except Exception:
        raise _Denied("trusted_stamp_stale") from None
    if not _is_ms(local_now) or not 0 <= local_now - stamp.observed_at_ms <= MAX_TRUSTED_STAMP_AGE_MS:
        raise _Denied("trusted_stamp_stale")
    return stamp, local_now


def _require_allowed_now(
    decision: EligibilityDecision, binding: ReferenceBinding, consent: ReuseConsent | None, local_now: int
) -> None:
    if not decision.allowed:
        raise _Denied(decision.code)
    # An allowed decision implies a ReuseConsent. The policy ran at the stamp's earlier time; the local clock must
    # not already be past either deadline.
    if not isinstance(consent, ReuseConsent) or local_now >= consent.expires_at_ms:
        raise _Denied("reuse_consent_expired")
    if local_now >= binding.audio_deadline_ms:
        raise _Denied("audio_expired")


def _connect(path: Path) -> sqlite3.Connection:
    # mode=rw never creates a file. Autocommit mode, so every transaction above is explicit.
    conn = None
    try:
        conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=rw", uri=True, isolation_level=None)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
    except sqlite3.Error:
        if conn is not None:
            conn.close()
        raise ReferenceStoreError("reference store file cannot be opened") from None
    return conn


def _check_store_id(store_id: object) -> None:
    if not isinstance(store_id, str) or not _STORE_ID.fullmatch(store_id):
        raise ReferenceStoreError(f"store_id must match {STORE_ID_PATTERN}")
