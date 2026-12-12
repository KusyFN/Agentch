# Offline voice-match preview (Issue #66, building block, not wired in)

`agentch/voice_match_preview.py` holds one pure function, `preview_voice_match`. It compares one
speaker vector against vectors of people that a human confirmed earlier. It then proposes at most
one `person_id`, or it abstains with `unknown`. Tests use only hand-made synthetic vectors
(`tests/test_voice_match_preview.py`).

**This is not end-to-end speaker recognition.** The worker, API, MCP server, database and CLI do not call this
code. It adds no configuration, model, download, persistence or HTTP route. Default and Docker behavior are
unchanged. Nothing links a slot automatically, and confirmed links still come only from the admin endpoint
in [confirmed-people.md](confirmed-people.md).

## What the function decides

| Step | Rule |
| --- | --- |
| Enrollment source | Only templates marked `Confirmation.HUMAN_LINK` are used. A `MATCH_SUGGESTION` (any matcher output) is excluded, so suggestions never become training examples. |
| Same extractor | `namespace`, model `fingerprint` and `dimension` must equal the query's. Vectors from another model are excluded. |
| Same recording | A template from the query's own recording is excluded. |
| Span quality | Query and templates need at least 3 s of speech (`MIN_SPEECH_MS`) and no overlap or noise flag. An ineligible query returns `unknown` without scores. |
| Vector sanity | Each vector must be finite, have the declared dimension, have components within 1e6 and a norm of at least 1e-6. A bad query raises `VoiceMatchInputError`. A bad template is excluded and counted. |
| Duplicates | A repeated `sample_id` or identical normalized vector counts once per person. A sample confirmed for two people, or an ID reused for conflicting vectors, is dropped entirely. Clips from one source recording are averaged into one vote. |
| Score | Each person's score is the mean cosine similarity over that person's source recordings, rounded to 6 decimals. `support` is the number of distinct source recordings. |
| Decision | `candidate` only if top-1 score >= `min_similarity`, top-1 support >= `min_support_recordings`, and top-1 minus runner-up (negative runner-up counts as 0) >= `min_margin`. Otherwise `unknown` with a reason. Every person competes as a runner-up, so a near tie is `unknown` even though ordering is deterministic. |

The result has `candidate_person_id`, rounded scores, counts and the fixed values
`requires_human_confirmation=True` and `calibrated=False`. It contains no names, labels or vectors. There is
no name or label input, so the function cannot infer aliases from "A"/"B" letters or display names. Vector
fields are hidden from `repr`, and error messages name fields, never values.

## Thresholds are not calibrated

The defaults (`min_similarity=0.75`, `min_margin=0.10`, `min_support_recordings=2`) are placeholders chosen
only to make the synthetic tests meaningful. Their accuracy on real speech is unknown. Before any live use,
measure false accept and false reject rates on labeled Japanese recordings with realistic noise, overlap
and devices. Include speakers who are not enrolled, and then set the thresholds from those measurements.

## Relation to the existing diarizer

`agentch.diarizer_sherpa` loads an operator-provided speaker-embedding model, but only for clustering inside
one recording. Its embeddings stay inside sherpa-onnx and are never returned or stored. Before this preview
can run on real audio, the following separate pieces need their own review:

1. A bounded vector extractor with a fixed model fingerprint that returns vectors for clean, long enough spans.
   A first, unwired version exists; see [voice-span-embedding.md](voice-span-embedding.md).
2. Human-approved enrollment: consent, which confirmed slots may become templates, and where vectors are stored
   and how they are encrypted and retained. The authorization part exists, default off and unused:
   [voice-reference-intents.md](voice-reference-intents.md). Vector storage, encryption and retention do not.
3. Revocation: unlinking or deleting a person, or erasing a transcript or segment, must delete the derived
   templates too.
4. The calibration above, then a review flow where an admin confirms or rejects each proposal through the
   existing link endpoint.

The goal of #66 is automatic reuse of confirmed person tags. This module covers only the comparison
step of that goal and does not deliver it.
