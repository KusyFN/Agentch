"""Silence clipping keeps soft speech, and transcript offsets refer to the original recording."""

from __future__ import annotations

import shutil

import pytest
from conftest import LOUD, SILENCE, SOFT, STANDARD_PARTS, Harness, synth_samples, wav_bytes

from agentch.audio import (
    FfmpegDecoder,
    PcmAudio,
    SpeechRegion,
    chunk_offset_to_original_ms,
    detect_speech_regions,
    plan_chunks,
)
from agentch.config import VadSettings
from agentch.providers import ChunkContext, FakeTranscriptionProvider, TranscriptionResult, TranscriptSegment

FRAME_TOLERANCE_MS = 40


def test_long_silence_is_clipped_while_loud_and_soft_speech_are_kept() -> None:
    pcm = PcmAudio(synth_samples(STANDARD_PARTS), 16_000)

    result = detect_speech_regions(pcm, VadSettings())

    assert len(result.regions) == 2
    loud, soft = result.regions
    # Speech at 2000-3000 ms and 6000-7000 ms, padded by 400 ms on both sides.
    assert abs(loud.start_ms - 1600) <= FRAME_TOLERANCE_MS
    assert abs(loud.end_ms - 3400) <= FRAME_TOLERANCE_MS
    assert abs(soft.start_ms - 5600) <= FRAME_TOLERANCE_MS
    assert abs(soft.end_ms - 7400) <= FRAME_TOLERANCE_MS
    assert result.speech_ms < pcm.duration_ms - 3000


def test_fragmented_soft_syllables_survive_as_one_region() -> None:
    syllables = [(100, SOFT), (200, SILENCE)] * 5  # each blip is shorter than min_speech_ms
    pcm = PcmAudio(synth_samples([(1000, SILENCE), *syllables, (1000, SILENCE)]), 16_000)

    result = detect_speech_regions(pcm, VadSettings())

    assert len(result.regions) == 1
    region = result.regions[0]
    assert region.start_ms <= 1000 - 300
    assert region.end_ms >= 1000 + 5 * 300 - 200 + 300


def test_all_silence_produces_no_regions() -> None:
    pcm = PcmAudio(synth_samples([(3000, SILENCE)]), 16_000)

    assert detect_speech_regions(pcm, VadSettings()).regions == ()


def test_short_silence_inside_speech_is_kept() -> None:
    pcm = PcmAudio(synth_samples([(500, SILENCE), (800, LOUD), (900, SILENCE), (800, LOUD), (500, SILENCE)]), 16_000)

    regions = detect_speech_regions(pcm, VadSettings()).regions

    assert len(regions) == 1  # the 900 ms pause is shorter than min_silence_ms


def test_long_region_is_split_into_contiguous_bounded_chunks() -> None:
    plans = plan_chunks([SpeechRegion(1000, 26_000)], max_chunk_ms=10_000)

    assert [plan.index for plan in plans] == [0, 1, 2]
    assert plans[0].start_ms == 1000 and plans[-1].end_ms == 26_000
    assert all(a.end_ms == b.start_ms for a, b in zip(plans, plans[1:]))
    assert all(plan.duration_ms <= 10_000 for plan in plans)


def test_chunk_offsets_map_and_clamp_to_original_timeline() -> None:
    assert chunk_offset_to_original_ms(5600, 7400, 250) == 5850
    assert chunk_offset_to_original_ms(5600, 7400, 99_999) == 7400
    assert chunk_offset_to_original_ms(5600, 7400, -10) == 5600


def test_pipeline_sends_only_speech_and_stores_original_offsets(harness: Harness) -> None:
    pcm = PcmAudio(synth_samples(STANDARD_PARTS), 16_000)
    expected_regions = detect_speech_regions(pcm, harness.settings.vad).regions

    def script(context: ChunkContext) -> TranscriptionResult:
        return TranscriptionResult(segments=(TranscriptSegment(100, 500, f"区間{context.chunk_index}"),))

    provider = FakeTranscriptionProvider(script=script)
    recording_id = harness.upload_ok(wav_bytes(pcm.samples))
    harness.drain(harness.make_worker(provider))

    sent_ms = sum(call.duration_ms for call in provider.calls)
    assert [call.duration_ms for call in provider.calls] == [r.end_ms - r.start_ms for r in expected_regions]
    assert sent_ms < pcm.duration_ms

    segments = harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]
    starts = [segment["citation"]["start_ms"] for segment in segments]
    ends = [segment["citation"]["end_ms"] for segment in segments]
    assert starts == [region.start_ms + 100 for region in expected_regions]
    assert ends == [region.start_ms + 500 for region in expected_regions]

    recording = harness.get(f"/v1/recordings/{recording_id}").json()
    assert recording["duration_ms"] == pcm.duration_ms
    assert recording["speech_ms"] == sent_ms


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_ffmpeg_decoder_reads_synthetic_wav(tmp_path) -> None:
    samples = synth_samples(STANDARD_PARTS)
    path = tmp_path / "synthetic.wav"
    path.write_bytes(wav_bytes(samples))

    pcm = FfmpegDecoder().decode(path)

    assert pcm.sample_rate == 16_000
    assert abs(len(pcm.samples) - len(samples)) <= 16  # resampler may add or drop a few samples
    assert len(detect_speech_regions(pcm, VadSettings()).regions) == 2
