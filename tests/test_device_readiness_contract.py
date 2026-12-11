"""Server-contract regression for the device readiness pass (issues #4, #6).

Synthetic WAV and the fake provider only; no network, credentials or real recordings. This is
the server side of the generic async contract, not evidence of Auday compatibility. Chunk
splitting/resume is covered elsewhere and deliberately not repeated here.
"""

from __future__ import annotations

from conftest import Harness, standard_wav

from agentch.providers import ChunkContext, FakeTranscriptionProvider, TranscriptionResult, TranscriptSegment

MARKER = "合成マーカー"


def _marker(context: ChunkContext) -> TranscriptionResult:
    return TranscriptionResult(segments=(TranscriptSegment(0, context.duration_ms, MARKER),))


def test_async_202_has_no_text_retry_keeps_identity_and_fake_worker_yields_cited_result(harness: Harness) -> None:
    audio = standard_wav(seed=410)
    first = harness.upload(audio, idempotency_key="readiness-0001")

    # (1) Accepted asynchronously: no transcript text, not even an empty placeholder.
    assert first.status_code == 202
    body = first.json()
    assert "text" not in body
    job = body["agentch"]
    assert (job["status"], job["duplicate"]) == ("queued", False)
    assert harness.get(job["status_url"]).json()["status"] == "queued"
    assert harness.search(MARKER)["results"] == []

    # (2) A client retry with the same key and bytes maps to the same receipt, before and after work.
    retry = harness.upload(audio, idempotency_key="readiness-0001").json()["agentch"]
    assert (retry["recording_id"], retry["job_id"], retry["duplicate"]) == (job["recording_id"], job["job_id"], True)

    provider = FakeTranscriptionProvider(script=_marker)
    harness.drain(harness.make_worker(provider))
    calls_after_work = len(provider.calls)
    assert calls_after_work >= 1

    late = harness.upload(audio, idempotency_key="readiness-0001").json()["agentch"]
    assert (late["recording_id"], late["job_id"], late["duplicate"]) == (job["recording_id"], job["job_id"], True)
    harness.drain(harness.make_worker(provider))
    assert len(provider.calls) == calls_after_work  # no second provider pass for the retry

    # (3) Finished result is only observable through read APIs, with a citation on the source timeline.
    assert harness.get(job["status_url"]).json()["status"] == "transcribed"
    assert harness.job_for(job["recording_id"])["status"] == "succeeded"
    hits = harness.search(MARKER)["results"]
    assert hits and {h["citation"]["recording_id"] for h in hits} == {job["recording_id"]}
    for hit in hits:
        citation = hit["citation"]
        assert 0 <= citation["start_ms"] < citation["end_ms"]
        assert citation["ref"].startswith(f"agentch:{job['recording_id']}/segments/")
