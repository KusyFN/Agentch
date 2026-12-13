"""Single-use AuthorizedReferenceSource backed by the encrypted reference store (Issue #66, library only, not wired in).

Nothing in the worker, API, MCP server, CLI or scheduler imports this module. It adds no setting, route, schema,
default or dependency, and it never opens a store, loads a key or chooses a trusted source on its own: the caller
passes an open :class:`~agentch.voice_reference_store.ReferenceStore` (with its injected trusted checkpoint source and
clock), the key and the key id. It needs the optional ``voice-references`` extra through the store.

What it does
------------
:class:`StoreAuthorizedReferenceSource` adapts the store's one-transaction snapshot read to the
:class:`~agentch.voice_speaker_candidate.AuthorizedReferenceSource` contract used by
:func:`~agentch.voice_speaker_candidate.propose_speaker_candidate`:

* ``read_authorized`` calls :meth:`ReferenceStore.read_match_snapshot` once. A refused snapshot raises
  :class:`ReferenceSnapshotUnavailable` with the store's fixed code, so the candidate flow answers
  ``references_unavailable``. Each opened payload is decoded with
  :func:`~agentch.voice_reference_payload.decode_reference_payload`; the person and the span quality therefore come
  from the stored binding and the authenticated payload, never from the caller. A payload that does not decode
  raises as well: no reference is ever dropped from the set.
* ``confirm_still_authorized`` answers ``True`` only if the request and the id list are exactly those of the
  snapshot it read, and :meth:`ReferenceStore.confirm_match_snapshot` allows in a new transaction with new stamps.

An optional ``binding_gate`` (a :data:`~agentch.voice_reference_store.BindingGate`) is passed to the snapshot read,
so it judges the whole allowed set before any envelope is opened. After the store recheck allows, it is asked again
with the same bindings as the last step before ``True``. Any answer other than ``True`` refuses, and the gate never
removes single references. ``agentch.voice_reference_archive_gate`` uses it to check each reference's original
archive intent.

One instance serves one ``propose_speaker_candidate`` call: a second ``read_authorized`` raises, so a snapshot can
never be confirmed for another query. The adapter drops its snapshot when the exact recheck is attempted;
Python cannot wipe the payloads or decoded vectors from memory.
"""

from __future__ import annotations

from collections.abc import Sequence

from agentch.voice_reference_eligibility import MatchRequest
from agentch.voice_reference_envelope import _check_key, _check_key_id
from agentch.voice_reference_payload import VoiceReferencePayloadError, decode_reference_payload
from agentch.voice_reference_store import BindingGate, MatchSnapshot, ReferenceStore
from agentch.voice_speaker_candidate import AuthorizedReference


class ReferenceSnapshotUnavailable(RuntimeError):
    """The store gave no usable snapshot. ``code`` is a fixed store or adapter code; no id, path or key."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class StoreAuthorizedReferenceSource:
    """Reads one coherent, authorized snapshot from ``store`` and confirms it once. Not reusable across queries."""

    def __init__(
        self, store: ReferenceStore, *, key: bytes, key_id: str, binding_gate: BindingGate | None = None,
    ) -> None:
        if not isinstance(store, ReferenceStore):
            raise TypeError("store must be a ReferenceStore")
        if binding_gate is not None and not callable(binding_gate):
            raise TypeError("binding_gate must be callable")
        _check_key(key)
        _check_key_id(key_id)
        self._store = store
        self._key = key  # used only for the one snapshot read; never stored elsewhere or logged
        self._key_id = key_id
        self._binding_gate = binding_gate
        self._read_attempted = False
        self._snapshot: MatchSnapshot | None = None

    def read_authorized(self, request: MatchRequest, *, max_references: int) -> Sequence[AuthorizedReference]:
        if self._read_attempted:
            raise ReferenceSnapshotUnavailable("source_already_used")
        self._read_attempted = True
        snapshot = self._store.read_match_snapshot(request, key=self._key, key_id=self._key_id,
                                                   max_references=max_references, binding_gate=self._binding_gate)
        if not snapshot.decision.allowed:
            raise ReferenceSnapshotUnavailable(snapshot.decision.code)
        references = []
        for item in snapshot.references:
            try:
                decoded = decode_reference_payload(item.payload, extractor=item.binding.extractor)
            except VoiceReferencePayloadError:
                raise ReferenceSnapshotUnavailable("payload_invalid") from None
            references.append(AuthorizedReference(binding=item.binding, span=decoded.span, vector=decoded.vector))
        self._snapshot = snapshot
        return references

    def confirm_still_authorized(self, request: MatchRequest, reference_ids: tuple[str, ...]) -> bool:
        snapshot = self._snapshot
        if snapshot is None or request != snapshot.request:
            return False
        # The candidate flow sends the ids sorted; the snapshot is ordered by reference id as well.
        if tuple(reference_ids) != snapshot.reference_ids:
            return False
        self._snapshot = None  # consume before rechecking, including on denial or error
        if self._store.confirm_match_snapshot(snapshot).allowed is not True:
            return False
        if self._binding_gate is None:
            return True
        # The last step before release: the same bindings, judged again now. An exception reaches the candidate
        # flow, which withholds the candidate.
        return self._binding_gate(tuple(item.binding for item in snapshot.references)) is True
