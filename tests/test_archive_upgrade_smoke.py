"""Archive upgrade smoke harness (scripts/archive_upgrade_smoke.py) and its workflow. No Docker, network or old checkout.

The cross-version run is .github/workflows/archive-upgrade-smoke.yml: the pinned old release seeds the archive in
its own image. Here both phases run as subprocesses of the CURRENT build, and between them the archive is rewound
to the schema 15 layout with the shared conftest helper, as the migration tests do. That keeps the harness working
on every change; it does not by itself prove compatibility with the old code.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import drop_schema_16_objects

from agentch.db import SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "archive_upgrade_smoke.py"
WORKFLOW = ROOT / ".github" / "workflows" / "archive-upgrade-smoke.yml"
OLD_SHA = "599c7c0234c7b21d812ac263ca21cd02221d0448"
REWOUND_SCHEMA = 15
PHASE_TIMEOUT_SECONDS = 180


def load_harness():
    spec = importlib.util.spec_from_file_location("archive_upgrade_smoke", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def run_phase(*args: str) -> dict:
    completed = subprocess.run(
        [sys.executable, "-I", "-c",
         "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); script=sys.argv[1]; "
         "sys.argv.pop(0); runpy.run_path(script, run_name='__main__')", str(ROOT), str(SCRIPT), *args],
        capture_output=True, text=True, timeout=PHASE_TIMEOUT_SECONDS, stdin=subprocess.DEVNULL,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_workflow_pins_the_old_release_and_runs_each_phase_offline() -> None:
    text = WORKFLOW.read_text()
    assert "pull_request_target" not in text
    assert re.search(r"^permissions:\n  contents: read\n", text, re.M)
    assert not re.search(r"\$\{\{\s*secrets(?:\.|\[)", text) and "GITHUB_TOKEN" not in text
    assert re.search(r"^    timeout-minutes: \d+$", text, re.M)
    assert f"      OLD_SHA: {OLD_SHA}\n" in text and '      OLD_SCHEMA: "15"\n' in text
    assert "          ref: ${{ env.OLD_SHA }}\n" in text
    assert text.count("persist-credentials: false") == 2
    # Both images come from their own unchanged Dockerfile (default target); nothing is installed on top.
    assert len(re.findall(r'^          timeout \d+s docker build --tag "\$(OLD|NEW)_IMAGE" (old|new)$', text, re.M)) == 2
    assert "--target" not in text and "pip install" not in text
    runs = re.findall(r"timeout \d+s docker run --rm .*?\n(?:.*\\\n)*.*\n", text)
    assert len(runs) == 2 and text.count("docker run") == 2
    for run in runs:
        assert "--network none" in run and "--user 10001:10001" in run and "--read-only" in run
        assert "--cap-drop ALL" in run and "no-new-privileges:true" in run
        assert "archive_upgrade_smoke.py,readonly" in run and "result.key,readonly" in run
    seed_run, upgrade_run = runs
    assert '"$OLD_IMAGE"' in seed_run and " seed " in seed_run
    assert '"$NEW_IMAGE"' in upgrade_run and " upgrade" in upgrade_run
    assert "target=/upgrade/old,readonly" in upgrade_run and "target=/upgrade/state,readonly" in upgrade_run


def test_preserved_answers_may_gain_fields_but_not_lose_or_change_them() -> None:
    harness = load_harness()
    old = {"status": "completed", "segments": [{"text": "a", "start": 0.0}]}
    extended = {"status": "completed", "segments": [{"text": "a", "start": 0.0, "chunk_speaker": None}], "extra": 2}
    harness.assert_preserved(old, extended, "extended")
    for changed in ({"status": "completed", "segments": [{"text": "a"}]},
                    {"status": "queued", "segments": [{"text": "a", "start": 0.0}]},
                    {"status": "completed", "segments": []}):
        with pytest.raises(harness.SmokeFailure):
            harness.assert_preserved(old, changed, "changed")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed (the harness decodes with it)")
def test_harness_upgrades_a_schema_15_layout_in_two_processes_and_keeps_the_old_archive(tmp_path: Path) -> None:
    harness = load_harness()
    old, work, state = tmp_path / "old", tmp_path / "work", tmp_path / "state.json"
    work.mkdir()
    key = tmp_path / "result.key"
    key.touch(mode=0o600)
    key.write_text("ab" * 16 + "cd" * 16 + "\n", encoding="ascii")  # synthetic, not a repeated single byte
    common = ("--state", str(state), "--key-file", str(key))

    seeded = run_phase("seed", "--archive", str(old), "--expect-schema", str(SCHEMA_VERSION), *common)
    assert seeded.pop("archive_files") > 0
    assert seeded == {"result": "pass", "phase": "seed", "schema": SCHEMA_VERSION,
                      "states": {"A": "completed", "B": "completed", "C": "queued"}}

    # Stand-in for the old release: the same rows in the schema 15 layout. The manifest is re-taken because
    # the rewind is a deliberate change made outside the harness.
    db_path = harness.settings_for(old).db_path
    conn = sqlite3.connect(db_path)
    try:
        drop_schema_16_objects(conn)
        conn.execute("UPDATE schema_meta SET version = ?", (REWOUND_SCHEMA,))
        conn.commit()
    finally:
        conn.close()
    harness.checkpoint_wal(db_path)
    seeded_state = json.loads(state.read_text())
    seeded_state.update(old_schema=REWOUND_SCHEMA, manifest=harness.archive_manifest(old))
    state.write_text(json.dumps(seeded_state))
    old_manifest = harness.archive_manifest(old)

    upgraded = run_phase("upgrade", "--old-archive", str(old), "--work", str(work), "--expect-old-schema",
                         str(REWOUND_SCHEMA), "--expect-new-schema", str(SCHEMA_VERSION), *common)
    assert upgraded == {"result": "pass", "phase": "upgrade", "old_schema": REWOUND_SCHEMA,
                        "new_schema": SCHEMA_VERSION, "provider_calls": {"C:0": 1, "C:1": 1},
                        "old_archive_unchanged": True}
    assert harness.archive_manifest(old) == old_manifest
    assert harness.frozen_schema_version(old) == REWOUND_SCHEMA
    assert harness.live_schema_version(work / "upgraded") == SCHEMA_VERSION
