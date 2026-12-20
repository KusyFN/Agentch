"""Generated codec fixtures for general upload and M4A ZIP import, never a device test."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess

import pytest
from conftest import Harness, standard_wav, texts_script
from test_auday_async import AsyncHarness, a, async_settings, key_env
from test_auday_import import make_zip
from test_daily_recall import recall
from test_intake_status import status
from test_retention import _audio_files, _purge

from agentch.auday_import import import_auday_zip
from agentch.audio import FfmpegDecoder, max_samples_for_duration
from agentch.config import VadSettings
from agentch.providers import FakeTranscriptionProvider
from agentch.storage import AudioStore
from agentch.streaming_chunks import FfmpegBlockSource
from agentch.worker import Worker

_FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(not _FFMPEG or os.name != "posix", reason="requires FFmpeg on POSIX")
_START = "2026-11-30T23:59:56+09:00"


def _compressed(tmp_path: Path, suffix: str) -> bytes:
    """Encode the same two separated tones at different input rates and channel counts."""
    codec, rate, channels = {
        "m4a": ("aac", 44100, 2), "aac": ("aac", 48000, 1), "opus": ("libopus", 48000, 1),
    }[suffix]
    target = tmp_path / f"generated.{suffix}"
    subprocess.run(
        [_FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0",
         "-c:a", codec, "-ar", str(rate), "-ac", str(channels), str(target)],
        input=standard_wav(seed=9622), check=True, timeout=15,
    )
    return target.read_bytes()


def _worker(harness: Harness, rid: str, mode: str) -> tuple[Worker, FakeTranscriptionProvider]:
    settings = replace(harness.settings, vad=VadSettings(mode=mode, max_chunk_ms=60_000))
    decoder = FfmpegDecoder(_FFMPEG, 30, max_duration_seconds=60)
    source = FfmpegBlockSource(
        decoder, max_samples=max_samples_for_duration(60), idle_timeout_seconds=10, absolute_timeout_seconds=30,
    )
    provider = FakeTranscriptionProvider(script=texts_script({rid: ["牛乳を買いに行く。", "牛乳を買った。"]}))
    worker = Worker(settings=settings, store=AudioStore(settings.audio_dir), decoder=decoder, block_source=source,
                    provider=provider, clock=harness.clock)
    harness.workers.append(worker)
    return worker, provider


@pytest.mark.parametrize("mode", ["energy", "preserve"])
@pytest.mark.parametrize("suffix,media_type", [("m4a", "audio/mp4"), ("aac", "audio/aac"), ("opus", "audio/ogg")])
def test_compressed_recording_spans_two_jst_days_without_moving_the_quiet_turn(
    harness: Harness, tmp_path: Path, suffix: str, media_type: str, mode: str,
) -> None:
    data = _compressed(tmp_path, suffix)

    def post():
        response = harness.client.post(
            "/v1/audio/transcriptions", headers=harness.auth("ingest"),
            data={"model": "synthetic", "recorded_at": _START, "source": "auday"},
            files={"file": (f"test.{suffix}", data, media_type)},
        )
        assert response.status_code == 202
        return response.json()["agentch"]

    receipt = post()
    rid = receipt["recording_id"]
    worker, provider = _worker(harness, rid, mode)
    assert harness.drain(worker) == 1
    assert harness.job_for(rid)["status"] == "succeeded"
    sent = tuple(provider.calls)
    assert len(sent) in (2, 3)
    if len(sent) == 3:
        # Some encoders leave a partial frame. Preserve keeps that frame
        # and 450 ms before it, even on a clip ending in near silence.
        assert mode == "preserve" and 450 <= sent[-1].duration_ms < 480
    retry = post()
    assert retry["duplicate"] and retry["recording_id"] == rid
    assert harness.drain(worker) == 0 and tuple(provider.calls) == sent

    recording = harness.get(f"/v1/recordings/{rid}").json()
    clock = recording["recording_time"]
    assert clock["source_start"] == "2026-11-30T14:59:56.000Z"
    assert clock["received_at"] == "2026-12-01T03:00:00.000Z"
    # Container padding and the decoder's treatment of encoder delay vary.
    assert 8900 <= clock["measured_duration_ms"] <= 9100
    yesterday, = recall(harness, day="昨日")["results"]
    today, = recall(harness, day="今日")["results"]
    assert yesterday["snippet"] == "牛乳を買いに行く。"
    assert today["snippet"] == "牛乳を買った。"
    assert yesterday["spoken_within"]["end"] < "2026-11-30T15:00:00.000Z" < today["spoken_within"]["start"]
    for item, midpoint in [(yesterday, 2500), (today, 6500)]:
        ref = item["citation"]
        assert ref["recording_id"] == rid and ref["start_ms"] < midpoint < ref["end_ms"]
        assert item["time_precision"] == "chunk" and item["recorded_at"] == clock["source_start"]
    assert today["citation"]["start_ms"] > 5000

    files = 1 + len(sent)
    assert len(_audio_files(harness)) == files
    harness.clock.advance(days=10)
    assert _purge(harness)["files_deleted"] == files and not _audio_files(harness)
    for item, day in [(yesterday, "2026-11-30"), (today, "2026-12-01")]:
        surviving, = recall(harness, day=day)["results"]
        assert surviving["citation"] == item["citation"]
        assert surviving["snippet"] == item["snippet"]


@pytest.mark.parametrize("mapped", [True, False])
def test_real_m4a_zip_retry_preserves_the_original_clock_even_with_a_date_in_the_name(
    harness: Harness, tmp_path: Path, mapped: bool,
) -> None:
    member = "2026-12-01_10-00-00.m4a"
    archive = make_zip(tmp_path / "export.zip", [(member, _compressed(tmp_path, "m4a"))])

    def ingest(timestamp):
        return import_auday_zip(archive, harness.client, harness.tokens["ingest"],
                                timestamps={member: timestamp} if timestamp else None)

    first = ingest(_START if mapped else None)
    assert first.summary() == {"uploaded": 1}
    rid = first.entries[0]["recording_id"]
    worker, provider = _worker(harness, rid, "preserve")
    assert harness.drain(worker) == 1
    sent = tuple(provider.calls)
    replay = ingest("2026-12-01T10:00:00+09:00")
    assert replay.summary() == {"duplicate": 1}
    assert replay.entries[0]["mapping_applied"] is False and replay.entries[0]["recording_id"] == rid
    assert harness.drain(worker) == 0 and tuple(provider.calls) == sent
    if mapped:
        assert len(recall(harness, day="昨日")["results"]) == len(recall(harness, day="今日")["results"]) == 1
    else:
        assert not recall(harness, day="昨日")["results"] and not recall(harness, day="今日")["results"]
        hits = harness.search("牛乳")["results"]
        assert len(hits) == 2 and all(h["spoken_within"] == {"start": None, "end": None} for h in hits)


def test_compressed_bytes_named_as_wav_are_still_refused_on_the_native_async_route(
    a: AsyncHarness, tmp_path: Path,
) -> None:
    response = a.post(_compressed(tmp_path, "m4a"))
    assert response.status_code == 422 and response.json()["detail"]["code"] == "invalid_async_audio"
    assert a.count("recordings") == 0 and not a.provider.calls


def test_unreadable_general_upload_is_a_worker_failure_not_a_missing_receipt(
    harness: Harness, tmp_path: Path,
) -> None:
    broken = _compressed(tmp_path, "m4a")[:24]  # Header only: no audio payload.
    assert status(harness, expected=1)["missing"] == 1
    rid = harness.upload_ok(broken, filename="incomplete.m4a", source="auday", recorded_at=_START)
    assert status(harness, expected=1)["counts"]["queued"] == 1
    worker, provider = _worker(harness, rid, "preserve")
    assert harness.drain(worker) == 1
    report = status(harness, expected=1)
    assert report["received"] == 1 and report["missing"] == 0 and report["counts"]["failed"] == 1
    assert not provider.calls
    assert not recall(harness, day="今日")["results"] and not recall(harness, day="昨日")["results"]
