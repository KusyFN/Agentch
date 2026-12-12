# Speaker-name candidate for one diarized slot (Issue #66, library only, not wired in)

[日本語](voice-speaker-candidate.ja.md)

`agentch/voice_speaker_candidate.py` holds one function, `propose_speaker_candidate`. For one provider-labeled slot
of the recording under review, it proposes at most one confirmed `person_id` for an admin to check. It uses only
references of other recordings that a source has authorized, and the existing
[match preview](voice-match-preview.md) decides with its default thresholds. The function has no thresholds
parameter, so a caller cannot loosen those conservative, uncalibrated defaults. Nothing in the worker, API, MCP
server, CLI or scheduler calls it. It adds no setting, route, schema or default, it opens no database or file, and
it writes and logs nothing.

## Behavior

| Situation | Code | Person |
| --- | --- | --- |
| `enabled` is not exactly `True` (the default) | `disabled` | none; no reference is read |
| The current span is short, overlapped or noisy | `query_not_eligible` | none; no reference is read |
| The source raises, for example when the trusted stamp is missing, stale or ahead of the store, or when more than 500 references are eligible | `references_unavailable` | none |
| The snapshot holds a reference of the current recording, another extractor, a repeated id, a malformed binding or span, or more than 500 references | `references_invalid` | none; the whole snapshot is discarded |
| A reference cannot be scored: its vector is not a finite, bounded, non-zero vector of the declared dimension, its span is short, overlapped or noisy, or the preview still excludes it (for example one sample confirmed for two people) | `references_unusable` | none; the whole snapshot is discarded before a candidate is formed |
| The preview abstains: a stranger, a lookalike rival, a tie, or support from fewer than two recordings | `no_match` | none |
| The recheck before release does not answer exactly `True`, for example after a revocation, a tombstone, a checkpoint advance or a newly eligible reference | `authorization_not_confirmed` | none |
| Every gate passed | `candidate` | the opaque `person_id` |

`references_unusable` exists because the preview silently leaves out a reference it cannot score. If that
reference belonged to a rival, leaving it out could put the wrong person on top. The function therefore refuses the
whole snapshot instead. When a snapshot both breaks the contract and holds an unusable reference,
`references_invalid` is returned.

The result holds only the code, the slot's own `speaker_id`, the candidate `person_id` and the fixed flags
`requires_human_confirmation=True` and `calibrated=False`. It holds no name, label, score, vector, reference id or
other recording id. A candidate never links a slot, sets a display name or owner label, or sends a notification.
The confirmation goes through the existing link operation in [confirmed-people.md](confirmed-people.md).

## Source contract

The function reads references through `AuthorizedReferenceSource`, which has two methods:

- `read_authorized` returns every reference authorized for the request, read as one coherent snapshot. It leaves
  out refused references and never leaves out an allowed one. If more than `max_references` (500) are allowed, it
  raises instead of truncating, because a dropped reference may be the rival that blocks a name.
- `confirm_still_authorized` receives the ids of the whole returned set, rivals included, not only the candidate's
  references. With a new trusted stamp, it answers `True` only if the references allowed now are exactly that set,
  each with an unchanged binding, span and vector. A removed, changed or newly eligible reference gives `False`.

Give each invocation its own source or isolate its captured snapshot from concurrent calls. IDs alone do not
prove the contents are unchanged.

## Gap: no production reference source

No production implementation of the source exists, because the [encrypted store](voice-reference-store.md)
cannot meet the contract today:

- It has no public way to list the references that are live for a query.
- `open_for_match` returns only the payload, not the stored binding. The reference's `person_id` therefore cannot be
  taken from an authorized read.
- Each `open_for_match` runs in its own transaction with its own trusted stamps. Several references are never read
  as one snapshot.
- Span quality is not persisted, and no payload encoding of the vector is defined.

This change does not work around these points. Closing the gap needs a store read that returns stored bindings,
opened vectors and recorded span quality for every eligible reference in one bounded transaction with a fresh
trusted stamp before and after, plus a recheck of that whole set. That read needs its own review.

## Tests

`tests/test_voice_speaker_candidate.py` uses synthetic 8-dimensional vectors only. The staging tests retain
references in a new store file through `ReferenceStore.retain` and read them back only through `open_for_match`.
Consent, tombstones, extractor binding, same-recording refusal and trusted-stamp freshness are therefore decided by
the existing eligibility policy and store. The test-only staging adapter takes each reference's person and span
quality from the test's own fixtures, because the store cannot return them. On both the read and the recheck, it
opens every reference in its full synthetic set, so a test can show that a rival retained between the read and the
recheck withholds the candidate. Each open is still a separate transaction, so the adapter proves the set-equality
rule only, not transactional consistency.

Scripted sources cover the snapshot contract: self-matches, extractor mismatch, repeated ids, malformed entries, the
size bound, unusable rival vectors and spans, a sample confirmed for two people, a recheck that receives the whole
set, and a recheck that is not exactly `True`.
