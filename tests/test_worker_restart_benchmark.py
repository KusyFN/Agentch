"""CLI-sized integration checks on disposable generated audio and fresh worker processes."""

import shutil

import pytest

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def test_stop_during_wav_write_and_again_after_commit_preserves_quiet_tones_and_never_repeats_a_call():
    from scripts.benchmark_worker_restart import run

    report = run(hours=1, split=False, scenario="resume")
    assert report["source_ms"] == 3_600_000
    assert report["quiet_hits"] == 6 and report["quiet_total"] == 6
    assert report["fake_calls"] == 12 and report["duplicate_calls"] == 0
    assert report["stages"][0]["decoded_ms"] == [3_600_000, 1_800_000]
    assert report["stages"][1]["decoded_ms"] == [3_600_000]
    assert report["stages"][2]["decoded_ms"] == []
    assert report["stages"][2]["first_chunk_index"] == 6
    assert report["stages"][2]["calls"] == 6
    assert report["last_original_offset_ms"] >= 3_122_000
    assert report["derived_wav_bytes"] == report["kept_ms"] * 32 + 12 * 44
    assert report["worker_peak_mib"] > 0 and report["decoder_peak_mib"] > 0


def test_stop_after_fake_response_before_commit_keeps_uncertain_request_for_review_without_a_second_call():
    from scripts.benchmark_worker_restart import run

    report = run(hours=1, split=False, scenario="uncertain")
    assert report["state"] == "held_for_review"
    assert report["fake_calls"] == 1 and report["saved_calls"] == report["duplicate_calls"] == 0
    assert report["stages"][-1]["decoded_ms"] == []
    assert report["stages"][-1]["calls"] == 0


def test_benchmark_does_not_inherit_live_settings_or_credentials(monkeypatch, tmp_path):
    from scripts.benchmark_worker_restart import _environment

    monkeypatch.setenv("AGENTCH_TRANSCRIPTION_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("AGENTCH_DATA_DIR", "/not-the-fixture")
    env = _environment(tmp_path)
    assert env["AGENTCH_TRANSCRIPTION_PROVIDER"] == "fake"
    assert env["AGENTCH_DATA_DIR"] == str(tmp_path / "data")
    assert not any("KEY" in k or "TOKEN" in k for k in env)


def test_matching_timestamps_cannot_hide_a_silent_replacement_of_the_quiet_tone(tmp_path):
    from conftest import wav_bytes
    from agentch.storage import AudioStore
    from scripts.benchmark_worker_restart import _quiet_tone
    import numpy as np

    store = AudioStore(tmp_path)
    path = tmp_path / "quiet.wav"
    path.write_bytes(wav_bytes(np.zeros(32000, dtype=np.int16)))
    assert not _quiet_tone(store, path.name, 0)
    tone = np.round(32.767 * np.sin(np.arange(32000) * 2 * np.pi * 220 / 16000)).astype(np.int16)
    path.write_bytes(wav_bytes(tone))
    assert _quiet_tone(store, path.name, 0)
    tone[16000:24000] = 0
    path.write_bytes(wav_bytes(tone))
    assert not _quiet_tone(store, path.name, 0)


def test_unsupported_scenarios_do_not_create_an_archive():
    from scripts.benchmark_worker_restart import run

    with pytest.raises(ValueError):
        run(hours=12, split=True, scenario="uncertain")
    with pytest.raises(ValueError):
        run(hours=36, split=False, scenario="steady")
