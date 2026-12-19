"""Archive intent check for retained voice references before a speaker candidate (Issue #66, library only).

Nothing in the worker, API, MCP server or scheduler imports this module; only the default-off operator pilot
(``agentch voice-reference-pilot``, agentch/voice_reference_pilot.py) does. It adds no setting, route, schema,
default or dependency, it writes nothing, and it never opens a store, loads a key or picks a clock on its own.

Why
---
A retained reference (``vrr_``) was derived under ONE admin-granted voice reference intent (``vri_``) in the main
database. The intent can end after enrollment: an admin revokes it, the slot is unlinked or relinked, the person is
changed or deleted, the segment is revised or erased, the transcript is erased, or the recording's audio is purged
or its expiry changes. The encrypted store does not see any of this; it only sees stops for retention consent. This
module lets the candidate flow refuse such a reference before a name is proposed.

What it checks
--------------
:class:`ArchiveIntentGate` judges the whole set of bindings in ONE read snapshot of the main database. For each
binding, in reference-id order:

1. The intent named by ``source_intent_id`` still exists (``archive_intent_missing``). Erasure and person deletion
   delete intents, so a vanished intent never counts as usable.
2. The intent's person, recording and audio deadline are exactly the binding's (``archive_binding_changed``).
3. ``voice_reference_intents.fresh_check`` answers usable at the archive clock: the intent is active, its audio
   deadline has not passed, and every bound fact still holds (``archive_intent_not_usable``).

The first failing binding refuses the whole set. A failing reference is never dropped on its own, so the scored set
stays exactly the store's set and the store recheck keeps comparing like with like. A database error propagates;
the callers below turn it into a refusal.

:func:`archive_checked_reference_source` returns a
:class:`~agentch.voice_reference_snapshot_source.StoreAuthorizedReferenceSource` that runs this gate twice: inside
the store's snapshot read before any envelope is opened, and after the store recheck allowed, as the last step
before the candidate is released.

What it does not guarantee
--------------------------
The two checks narrow the race with archive writes but do not make the store and the main database atomic. An
intent that ends after the last check is not seen by a caller that already holds the candidate. A refused reference
keeps blocking every candidate until the operator stops it in the store (see ``purge-references``).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

from agentch import voice_reference_intents as intents
from agentch.db import read_snapshot
from agentch.timeutil import Clock, to_ms
from agentch.voice_reference_eligibility import ReferenceBinding, ReuseEligibilityInputError, _check_reference
from agentch.voice_reference_snapshot_source import StoreAuthorizedReferenceSource
from agentch.voice_reference_store import ReferenceStore

ARCHIVE_ALLOWED = "allowed"
ARCHIVE_GATE_CODES = (
    "archive_intent_missing",     # the source intent no longer exists (erased, or its person was deleted)
    "archive_binding_changed",    # the intent names another person, recording or audio deadline than the binding
    "archive_intent_not_usable",  # revoked, invalidated, expired, or a bound fact changed
)


@dataclass(frozen=True)
class ArchiveGateDecision:
    """Whether every binding is still backed by its usable intent, and one fixed code. No id or name."""

    allowed: bool
    code: str


class ArchiveIntentGate:
    """Checks retained references against their original intents in the main database. Read-only.

    ``conn`` is a main-database connection that must be outside a transaction whenever the gate runs. ``clock`` is
    the main database's clock; its time decides intent expiry, as in enrollment.
    """

    def __init__(self, conn: sqlite3.Connection, *, clock: Clock) -> None:
        if not isinstance(conn, sqlite3.Connection):
            raise TypeError("conn must be a sqlite3.Connection")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._conn = conn
        self._clock = clock

    def __call__(self, bindings: tuple[ReferenceBinding, ...]) -> bool:
        """The :data:`~agentch.voice_reference_store.BindingGate` form: True only if :meth:`check` allows."""
        return self.check(bindings).allowed

    def check(self, bindings: Sequence[ReferenceBinding]) -> ArchiveGateDecision:
        """Judges every binding in one read snapshot. Raises on malformed input or any database error."""
        if isinstance(bindings, (str, bytes)) or not isinstance(bindings, Sequence):
            raise ReuseEligibilityInputError("bindings must be a sequence of ReferenceBinding")
        for binding in bindings:
            _check_reference("binding", binding)
        if self._conn.in_transaction:
            raise ValueError("the archive gate requires a connection outside a transaction")
        ordered = sorted(bindings, key=lambda binding: binding.reference_id)
        with read_snapshot(self._conn):
            now_ms = to_ms(self._clock())
            for binding in ordered:
                code = _intent_code(self._conn, binding, now_ms)
                if code != ARCHIVE_ALLOWED:
                    return ArchiveGateDecision(allowed=False, code=code)
        return ArchiveGateDecision(allowed=True, code=ARCHIVE_ALLOWED)


def _intent_code(conn: sqlite3.Connection, binding: ReferenceBinding, now_ms: int) -> str:
    row = intents.get(conn, binding.source_intent_id)
    if row is None:
        return "archive_intent_missing"
    intent_facts = (row["person_id"], row["recording_id"], row["audio_expires_at_ms"])
    if intent_facts != (binding.person_id, binding.source_recording_id, binding.audio_deadline_ms):
        return "archive_binding_changed"
    if intents.fresh_check(conn, row, now_ms=now_ms)["usable"] is not True:
        return "archive_intent_not_usable"
    return ARCHIVE_ALLOWED


def archive_checked_reference_source(
    store: ReferenceStore, conn: sqlite3.Connection, *, clock: Clock, key: bytes, key_id: str,
) -> StoreAuthorizedReferenceSource:
    """A single-use store-backed candidate source that also requires every reference's intent to be usable.

    The gate runs before any envelope is opened and again after the store recheck. Either refusal withholds the
    candidate: the first gives ``references_unavailable``, the second ``authorization_not_confirmed``.
    """
    return StoreAuthorizedReferenceSource(store, key=key, key_id=key_id,
                                          binding_gate=ArchiveIntentGate(conn, clock=clock))
