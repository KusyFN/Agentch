"""Offline fixture tests for the opt-in long-timeline resource measurement.

A fake sherpa-shaped engine replaces the real model, and small window configs keep each test
fast. Nothing here measures real inference cost or diarization quality; that only comes from
the manual-only step of the Linux model smoke workflow (see docs/diarization-resource-eval.md).
"""

from __future__ import annotations

import json
import sys
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentch import diarization_resource_eval as rev
from agentch.pcm_windows import PcmWindowConfig, window_count

SR = 16_000
REPO = Path(__file__).resolve().parents[1]
WORKFLOW = REPO / ".github" / "workflows" / "diarization-model-smoke.yml"
GENEROUS = rev.Caps(wall_budget_seconds=10_000, rss_abstain_kib=10**9, hard_timeout_seconds=10_300)


class FakeEngine:
    """One turn covering every window; records the audio lengths it was actually given."""

    def __init__(self) -> None:
        self.lengths: list[int] = []

    def process(self, audio: np.ndarray) -> SimpleNamespace:
        assert audio.dtype == np.float32 and audio.ndim == 1
        self.lengths.append(len(audio))
        turn = SimpleNamespace(start=0.0, end=len(audio) / SR / 2, speaker=0)
        return SimpleNamespace(sort_by_start_time=lambda: [turn])


def small_config(total_samples: int, window_s: int = 60, overlap_s: int = 4) -> PcmWindowConfig:
    return PcmWindowConfig(
        window_samples=window_s * SR, overlap_samples=overlap_s * SR, max_source_samples=total_samples,
        max_block_samples=SR, max_windows=window_count(total_samples, window_s * SR, overlap_s * SR),
    )


def fake_clock(step: float = 0.01):
    ticks = count()
    return lambda: next(ticks) * step


# --- generated timeline ----------------------------------------------------------------------


def test_profiles_are_fixed_and_cover_at_least_65_minutes() -> None:
    assert rev.PROFILES["control-5min"].total_seconds == 300
    assert rev.PROFILES["timeline-60min"].total_seconds == 3600
    assert sum(p.total_seconds for p in rev.PROFILES.values()) >= 65 * 60
    for profile in rev.PROFILES.values():
        assert profile.max_wall_budget_seconds <= 3000


def test_timeline_is_deterministic_contiguous_and_stateless_across_block_sizes() -> None:
    total = 30 * SR
    first = np.concatenate([b.samples for b in rev.SyntheticTimeline(total).blocks()])
    odd = rev.SyntheticTimeline(total, block_samples=7_919)
    starts, pieces = [], []
    for block in odd.blocks():
        starts.append(block.start_sample)
        pieces.append(block.samples)
    assert np.array_equal(first, np.concatenate(pieces))  # block edges do not change the signal
    assert starts == list(range(0, total, 7_919))
    assert odd.generated_samples == total
    assert odd.voiced_samples == int((rev.voice_activity(0, total) != 0).sum())
    assert first.dtype == np.int16 and np.abs(first).max() > 5_000


def test_pauses_and_cycle_silence_are_exact_zeros() -> None:
    codes = rev.voice_activity(0, rev.PATTERN_SAMPLES)
    samples, _ = rev.render_block(0, rev.PATTERN_SAMPLES)
    assert not samples[codes == 0].any()
    assert set(np.unique(codes)) == {0, *rev.VOICE_CODES.values()}
    silence_start = rev.SPEECH_SECONDS_PER_CYCLE * SR
    silent, voiced = rev.render_block(silence_start, (rev.SPEECH_CYCLE_SECONDS - rev.SPEECH_SECONDS_PER_CYCLE) * SR)
    assert voiced == 0 and not silent.any()


def test_control_profile_has_no_silent_window_and_60min_profile_has_some() -> None:
    def silent_windows(total_seconds: int) -> int:
        codes = rev.voice_activity(0, total_seconds * SR)
        cfg = rev.window_config(total_seconds * SR)
        starts = range(0, total_seconds * SR, cfg.stride_samples)
        return sum(not codes[s : s + cfg.window_samples].any() for s in starts)

    assert silent_windows(300) == 0
    assert silent_windows(3600) >= 6  # at least one fully silent window per 600 s cycle


def test_planned_split_matches_the_constants_pinned_in_the_workflow_and_docs() -> None:
    # (windows, all-silent windows). The 60 min tail [3584 s, 3600 s) lies in digital silence.
    for name, (windows, silent) in {"control-5min": (6, 0), "timeline-60min": (65, 14)}.items():
        profile = rev.PROFILES[name]
        cfg = rev.window_config(profile.total_samples)
        assert window_count(profile.total_samples, cfg.window_samples, cfg.overlap_samples) == windows
        assert rev.planned_silent_windows(profile.total_samples, cfg) == silent, name


# --- measure_profile with a fake engine ------------------------------------------------------


def test_measured_record_counts_windows_calls_and_skips() -> None:
    profile = rev.PROFILES["timeline-60min"]
    engine = FakeEngine()
    record = rev.measure_profile(profile, lambda: engine, GENEROUS, clock=fake_clock(), rss_reader=lambda: 1234)
    w = record["windows"]
    assert record["outcome"] == "measured" and record["abstention"] is None
    assert w["planned"] == w["attempted"] == window_count(profile.total_samples, 60 * SR, 4 * SR)
    assert w["silent_skipped"] == w["planned_silent"] == 14
    assert w["non_silent_attempted"] == w["attempted"] - w["silent_skipped"]
    assert record["model_calls"] == w["non_silent_attempted"] == w["planned_model_calls"] == len(engine.lengths)
    # Only audio actually given to the engine counts as model input; skipped windows stay apart.
    assert w["model_input_samples"] == sum(engine.lengths)
    assert w["silent_skipped_samples"] == sum(r[2] - r[1] for r in w["per_window"] if r[3] == "silent_skipped")
    assert all(r[4] is None and r[5] is None for r in w["per_window"] if r[3] == "silent_skipped")
    assert rev.call_accounting_problems(record) == []
    assert record["source_timeline"]["covered_samples"] == profile.total_samples
    assert record["source_timeline"]["generated_samples"] == profile.total_samples
    assert record["accuracy_claim"] == "none" and record["extrapolation"] == "none"
    assert record["synthetic_input"] is True
    assert record["engine_type"].endswith("FakeEngine")
    # Bounded: the full 60-minute record fits well under the child stdout cap (64 KiB).
    assert len(json.dumps(record)) < 32 * 1024


def test_control_profile_calls_the_engine_for_every_window() -> None:
    engine = FakeEngine()
    record = rev.measure_profile(rev.PROFILES["control-5min"], lambda: engine, GENEROUS, rss_reader=lambda: None)
    assert record["windows"]["silent_skipped"] == 0
    assert record["model_calls"] == record["windows"]["planned"] == 6
    assert engine.lengths == [60 * SR] * 5 + [20 * SR]  # 0..60, 56..116, ..., tail 280..300 s
    assert record["rss_kib"]["last_vmrss"] is None  # absent readings stay null, never invented


def test_wall_budget_abstains_before_the_next_window() -> None:
    engine = FakeEngine()
    caps = rev.Caps(wall_budget_seconds=5, rss_abstain_kib=10**9, hard_timeout_seconds=305)
    record = rev.measure_profile(
        rev.PROFILES["control-5min"], lambda: engine, caps, clock=fake_clock(1.0), rss_reader=lambda: 1,
    )
    assert record["outcome"] == "abstained"
    assert record["abstention"]["reason"] == "wall_budget_exceeded"
    assert record["windows"]["attempted"] < record["windows"]["planned"]
    assert record["source_timeline"]["covered_samples"] < record["source_timeline"]["total_samples"]
    assert record["model_calls"] == len(engine.lengths) == record["windows"]["non_silent_attempted"]


def test_rss_cap_abstains_after_the_window_that_crossed_it() -> None:
    readings = iter([100, 100, 100, 5_000])
    caps = rev.Caps(wall_budget_seconds=10_000, rss_abstain_kib=1_000, hard_timeout_seconds=10_300)
    record = rev.measure_profile(
        rev.PROFILES["control-5min"], FakeEngine, caps, rss_reader=lambda: next(readings, 5_000),
    )
    assert record["abstention"] == {"reason": "rss_cap_exceeded", "after_window": 1, "vmrss_kib": 5_000}
    assert record["windows"]["attempted"] == 2


def test_engine_failure_raises_instead_of_returning_a_partial_record() -> None:
    class Broken(FakeEngine):
        def process(self, audio):  # noqa: ANN001, ANN201
            raise RuntimeError("/secret/model/path")

    with pytest.raises(rev.DiarizationError) as info:
        rev.measure_profile(rev.PROFILES["control-5min"], Broken, GENEROUS, rss_reader=lambda: None)
    assert "/secret" not in str(info.value)


# --- parent -------------------------------------------------------------------------------------


def test_parent_maps_hard_timeout_to_abstention() -> None:
    sleeper = [sys.executable, "-I", "-c", "import time; time.sleep(30)"]
    record = rev.run_profile_isolated(rev.PROFILES["control-5min"], [], 1, command=sleeper)
    assert record["outcome"] == "abstained" and record["abstention"]["reason"] == "hard_timeout"
    assert record["parent_observed"]["wall_seconds"] < 10
    assert "model_calls" not in record  # nothing invented for the killed child


def test_parent_reports_child_failure_without_masking() -> None:
    failing = [sys.executable, "-I", "-c", "print('{\"result\": \"fail\", \"reason\": \"ConfigError\"}')"]
    record = rev.run_profile_isolated(rev.PROFILES["control-5min"], [], 30, command=failing)
    assert record == {**record, "outcome": "fail", "reason": "ConfigError"}


@pytest.fixture(scope="module")
def fake_60min_record() -> dict:
    """One measured timeline-60min record from the fake engine (rendered once; tests copy it)."""
    return rev.measure_profile(rev.PROFILES["timeline-60min"], FakeEngine, GENEROUS, rss_reader=lambda: None)


def test_summary_passes_only_when_every_profile_was_measured_by_a_real_engine(fake_60min_record: dict) -> None:
    measured = {**fake_60min_record, "engine_type": "sherpa_onnx.X"}
    abstained = {"profile": "control-5min", "outcome": "abstained"}
    ok = rev.summarize([measured], ["lo"], require_real_engine=True)
    assert ok["result"] == "pass" and ok["problems"] == []
    assert ok["covered_timeline_seconds"] == 3600
    assert ok["counted_model_calls"] == 51 and ok["silent_windows_skipped_without_model"] == 14
    # The audio sent to the model excludes the skipped windows, so it is not the covered timeline.
    assert ok["model_input_seconds"] == measured["windows"]["model_input_samples"] / SR
    assert ok["accuracy_claim"] == "none" and ok["synthetic_input"] is True
    partial = rev.summarize([measured, abstained], ["lo"], require_real_engine=True)
    assert partial["result"] == "abstained" and partial["covered_timeline_seconds"] == 3600
    fake = rev.summarize([fake_60min_record], ["lo"], require_real_engine=True)  # engine_type ...FakeEngine
    assert fake["result"] == "fail"
    assert any("extrapolation" in item for item in ok["not_measured"])
    assert any("silent windows" in item for item in ok["not_measured"])


def test_summary_fails_when_counted_calls_disagree_with_rows_or_plan(fake_60min_record: dict) -> None:
    base = {**fake_60min_record, "engine_type": "sherpa_onnx.X"}
    w = base["windows"]
    inflated = {**base, "model_calls": base["model_calls"] + 1}  # a call the rows do not show
    relabelled_rows = [[*row[:3], "model", *row[4:]] if row[3] == "silent_skipped" else row
                       for row in w["per_window"]]
    silent_as_model = {**base, "windows": {**w, "per_window": relabelled_rows}}  # silence claimed as inference
    off_plan = {**base, "windows": {**w, "planned_silent": w["planned_silent"] - 1}}
    for record in (inflated, silent_as_model, off_plan):
        summary = rev.summarize([record], ["lo"], require_real_engine=True)
        assert summary["result"] == "fail" and summary["problems"], summary["problems"]
        assert summary["counted_model_calls"] == record["model_calls"]  # reported, but the run fails


def test_cli_rejects_unknown_profiles_and_out_of_range_caps(tmp_path: Path) -> None:
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    base = ["--segmentation-model", str(model), "--embedding-model", str(model)]
    for bad in (["--profile", "timeline-18h"], ["--profile", "control-5min", "--wall-budget-seconds", "99999"],
                ["--profile", "control-5min", "--rss-abstain-mib", "1"]):
        with pytest.raises(SystemExit):
            rev.build_parser().parse_args([*bad, *base])


def test_parent_rejects_digest_mismatch_before_starting_a_child(tmp_path: Path) -> None:
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    args = rev.build_parser().parse_args(
        ["--profile", "control-5min", "--segmentation-model", str(model), "--embedding-model", str(model),
         "--segmentation-sha256", "0" * 64]
    )
    summary = rev.run(args)
    assert summary["result"] == "fail" and summary["reason"] == "segmentation model digest mismatch"
    assert str(tmp_path) not in json.dumps(summary)


def test_digest_pins_must_be_full_sha256_and_are_required_for_the_real_engine(tmp_path: Path) -> None:
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    base = ["--profile", "control-5min", "--segmentation-model", str(model), "--embedding-model", str(model)]
    for bad in ("abc", "0" * 63, "g" * 64, "0" * 65):  # prefixes and non-hex are never matched
        with pytest.raises(SystemExit):
            rev.build_parser().parse_args([*base, "--segmentation-sha256", bad])
    unpinned = rev.run(rev.build_parser().parse_args([*base, "--require-real-engine", "--segmentation-sha256", "A" * 64]))
    assert unpinned["result"] == "fail" and "--embedding-sha256" in unpinned["reason"]


# --- manual resource step in the smoke job (static) ------------------------------------------


def _steps(text: str) -> dict[str, str]:
    """Step name -> step text for the single job in the workflow file."""
    body = text[text.index("    steps:\n"):]
    chunks = body.split("\n      - ")[1:]
    return {chunk.splitlines()[0].removeprefix("name: "): chunk for chunk in chunks}


def test_workflow_has_one_job_and_the_resource_step_is_manual_only() -> None:
    text = WORKFLOW.read_text()
    assert "pull_request_target" not in text and "schedule:" not in text and "push:" not in text
    assert "      resource_profile:\n" in text and "        default: none\n" in text
    jobs = text[text.index("\njobs:\n"):]
    assert [line for line in jobs.splitlines() if line.startswith("  ") and not line.startswith("   ")] == [
        "  diarization-model-smoke:"
    ]  # no second job duplicating the model download, build or Compose setup
    assert text.count("Fetch and verify the two public model files") == 1
    assert text.count("docker compose build worker") == 1
    assert "      RESOURCE_PROFILE: ${{ github.event_name == 'workflow_dispatch' && inputs.resource_profile || 'none' }}\n" in text
    step = _steps(text)["Manual resource measurement on the smoke-verified image and models"]
    assert "        if: github.event_name == 'workflow_dispatch' && env.RESOURCE_PROFILE != 'none'\n" in step
    # Runs after the smoke step and before failure reporting and cleanup.
    names = list(_steps(text))
    assert names.index("Run the real-model smoke in the offline worker container") < names.index(
        "Manual resource measurement on the smoke-verified image and models"
    ) < names.index("Show state on failure") < names.index("Remove only this run's project and model files")


def test_resource_step_reuses_the_smoke_image_and_models_with_explicit_limits() -> None:
    text = WORKFLOW.read_text()
    step = _steps(text)["Manual resource measurement on the smoke-verified image and models"]
    for required in (
        "image=$(docker inspect --format '{{.Image}}' \"$smoke_ctr\")",
        '[ "$head" = "$GITHUB_SHA" ]',
        'sha256sum --strict -c -',
        "--network none --user 10001:10001 --read-only",
        "--pull never",
        "--tmpfs /data:ro,noexec,nosuid,nodev,size=1m",
        '[ "$GITHUB_REF" = refs/heads/main ]',
        "--cap-drop ALL --security-opt no-new-privileges:true",
        "--cpus 1.0 --memory 4g --memory-swap 4g --pids-limit 64",
        "target=/models/diarization/segmentation.onnx,readonly",
        "target=/models/diarization/embedding.onnx,readonly",
        "python -I -m agentch.diarization_resource_eval",
        '--segmentation-sha256 "$SEG_MODEL_SHA256" --embedding-sha256 "$EMB_MODEL_SHA256"',
        "--require-no-network --require-real-engine",
        'timeout "${wait_s}s" docker wait',
        'assert c["Config"]["Env"] == img["Config"]["Env"]',
        'expected = {"control-5min": (6, 0), "timeline-60min": (65, 14)}',
    ):
        assert required in step, required
    for forbidden in ("curl", "docker build", "compose build", "--publish", " -p ", "docker.sock", "--env",
                      "secrets.", "actions/cache", "upload-artifact", "huggingface", "--privileged"):
        assert forbidden not in step, forbidden
    cleanup = _steps(text)["Remove only this run's project and model files"]
    assert cleanup.index('docker rm -f "$RESOURCE_CONTAINER"') < cleanup.index("docker compose down")
