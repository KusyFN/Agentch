# Voice recognition measurement checklist (Issue #66, separate future pilot)

[日本語](voice-recognition-measurement-checklist.ja.md)

This checklist is for a later, separately approved pilot that measures how well the voice reference pilot recognizes
real speakers. Nothing on this page has been run. The current CI
([pilot image smoke, step 7](voice-reference-pilot-image.md#ci-smoke)) uses sine tones, a mocked provider and a test-only
embedding stand-in, so it shows that the code is wired correctly. It says nothing about recognition accuracy.

This page does not authorize collecting personal data, fetching a model, using a VPS or calling an external API. Each
of those needs its own approval before the pilot starts.

## Before the pilot

- [ ] The pilot has a written approval that names its owner, its host and its end date.
- [ ] Every speaker has given written consent to recording, enrollment, measurement and deletion. Consent can be
      withdrawn at any time, and withdrawal is tested with `revoke-consent`.
- [ ] The archive is a dedicated canary archive. The production data volume is never mounted.
- [ ] The embedding model was chosen and copied in by the operator, and its SHA-256 is recorded. Agentch never fetches it.
- [ ] The measurement host runs offline (network `none`). If a cloud diarization provider is part of the design, it has
      a separate approval.

## Data design

- [ ] Each enrolled person has at least two enrollment recordings from separate sessions.
- [ ] Test recordings are held out: they come from other sessions and are never used for enrollment.
- [ ] The test set includes speakers who are not enrolled, so that wrong and missing candidates can be counted.
- [ ] The test set includes similar-sounding speakers, noise, overlapping speech and short turns, with counts recorded
      for each condition.
- [ ] Thresholds and settings are fixed before the test set is scored, and are never tuned on it.

## What to record per query span

| Outcome | Meaning |
| --- | --- |
| correct candidate | An enrolled speaker is proposed as themselves. |
| wrong candidate (attribution error) | A speaker is proposed as a different enrolled person. |
| missing candidate | An enrolled speaker gets `no_match` or another non-candidate code. |
| false accept | A speaker who is not enrolled is proposed as an enrolled person. |
| correct abstain | A speaker who is not enrolled gets `no_match`. |

- [ ] Report counts per outcome, the attribution error rate (wrong candidates divided by all candidates), the miss rate
      and the false accept rate, each with its sample size and a confidence interval.
- [ ] Report the distribution of refusal codes such as `span_overlapped` and `query_not_eligible`.

## Resources

- [ ] Record the host CPU model, core count and RAM, and the container limits used.
- [ ] Record model load time, CPU time, peak memory (RSS) and wall time for each `enroll` and each candidate query.

## Review and cleanup

- [ ] Every candidate is reviewed by a person. Nothing is named, linked or assigned automatically.
- [ ] After the pilot, consent is revoked, the store and the key are deleted, and the test recordings are erased.
      What was deleted, and when, is recorded.
- [ ] Reports contain aggregated numbers only. They contain no names, audio, vectors, person ids or recording ids.
