"""An exact number of transcribed turns over two synthetic speech chunks."""

from conftest import standard_wav
from test_speakers_and_tasks import SequenceDiarizer

from agentch.providers import FakeTranscriptionProvider, TranscriptionResult, TranscriptSegment


def record_turns(harness, texts, *, recorded_at, seed, speakers=None):
    assert len(texts) >= 2
    if speakers is not None:
        assert len(speakers) == len(texts)
    midpoint = len(texts) // 2
    parts = texts[:midpoint], texts[midpoint:]

    def script(context):
        turns = parts[context.chunk_index]
        width = context.duration_ms // len(turns)
        assert width > 0
        return TranscriptionResult(segments=tuple(
            TranscriptSegment(i * width, (i + 1) * width, text) for i, text in enumerate(turns)
        ))

    rid = harness.upload_ok(standard_wav(seed), recorded_at=recorded_at)
    diarizer = SequenceDiarizer(speakers) if speakers is not None else None
    harness.drain(harness.make_worker(FakeTranscriptionProvider(script=script), diarizer=diarizer))
    original = harness.get(f"/v1/recordings/{rid}/segments", limit=500).json()["segments"]
    assert [turn["text"] for turn in original] == texts
    return rid
