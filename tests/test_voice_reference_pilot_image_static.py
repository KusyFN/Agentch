"""Static checks for the optional `voice-reference-pilot` Dockerfile target and its image smoke workflow.

No Docker, network or model: these read the Dockerfile, Compose files, workflow and operator guides only.
The live container behaviour is exercised by .github/workflows/voice-reference-pilot-image-smoke.yml.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "Dockerfile"
WORKFLOW = ROOT / ".github" / "workflows" / "voice-reference-pilot-image-smoke.yml"
GUIDES = (ROOT / "docs" / "voice-reference-pilot-image.md", ROOT / "docs" / "voice-reference-pilot-image.ja.md")
E2E_DOCKERFILE = ROOT / "ci" / "voice-chunk-hint-e2e" / "Dockerfile"
CHUNK_HINT_TEST = ROOT / "tests" / "test_voice_chunk_hint_pilot.py"
TARGET = "voice-reference-pilot"


def _instructions(stage_text: str) -> list[str]:
    return [line for line in stage_text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def _pilot_stage() -> str:
    text = DOCKERFILE.read_text()
    return text.split(f"FROM diarization AS {TARGET}", 1)[1].split("FROM base AS runtime", 1)[0]


def test_pilot_stage_reuses_pinned_diarization_stage_and_returns_to_non_root() -> None:
    stage = _pilot_stage()
    lines = _instructions(stage)
    assert lines[0] == "USER root"
    assert '".[diarization,voice-references]"' in stage and "--only-binary=:all:" in stage
    assert "m.version('sherpa-onnx')" in stage and "s != '1.13.7'" in stage
    assert "m.version('cryptography')" in stage and "< 46" in stage
    assert 'python -I -c "import agentch.voice_reference_pilot"' in stage and "pip check" in stage
    # The build never runs a pilot action and never imports the sherpa-onnx native module.
    assert "import sherpa_onnx" not in stage and "agentch voice-reference-pilot init" not in stage
    assert lines[-2:] == ["USER agentch", 'CMD ["agentch", "voice-reference-pilot", "--help"]']
    for forbidden in ("COPY", "ADD", "EXPOSE", "ENV ", "VOLUME", "curl", "wget", "http"):
        assert forbidden not in "\n".join(lines), forbidden


def test_default_runtime_and_compose_stay_independent_of_the_pilot_target() -> None:
    text = DOCKERFILE.read_text()
    stages = re.findall(r"^FROM (\S+) AS (\S+)$", text, re.M)
    assert stages[-1] == ("base", "runtime")  # `docker build .` still builds plain base
    assert [name for parent, name in stages if parent == TARGET] == []  # nothing derives from the pilot
    assert "--from=" not in text
    assert not _instructions(text.split("FROM base AS runtime", 1)[1])
    for compose in sorted(ROOT.glob("docker-compose*.yml")):
        assert TARGET not in compose.read_text(), compose.name


def test_workflow_builds_only_the_target_and_runs_it_offline_and_unprivileged() -> None:
    text = WORKFLOW.read_text()
    assert "pull_request_target" not in text and re.search(r"^  workflow_dispatch:\n", text, re.M)
    assert re.search(r"^permissions:\n  contents: read\n", text, re.M)
    assert "persist-credentials: false" in text
    for forbidden in ("secrets.", "GITHUB_TOKEN", "actions/cache", "upload-artifact", "curl", "wget",
                      "docker compose", "--privileged", "--publish", " -p ", " -P ", "docker.sock"):
        assert forbidden not in text, forbidden
    builds = re.findall(r"docker build .*", text)
    assert builds == ['docker build --target voice-reference-pilot --tag "$IMAGE" .',
                      'docker build --build-arg "PILOT_IMAGE=$IMAGE" --tag "$TEST_IMAGE" "$ctx"']
    for forbidden in ("docker push", "docker login", "docker tag", "--push"):
        assert forbidden not in text, forbidden
    # Every docker run uses the hardening array, which pins network none, uid 10001 and the rest.
    runs = re.findall(r"docker run (?:--rm|--detach --name \"\$name\") \"\$\{harden\[@\]\}\"", text)
    assert len(runs) == len(re.findall(r"docker run ", text)) == 6
    assert text.count("harden=(--pull never --network none --user 10001:10001 --read-only --cap-drop ALL") == 3
    assert text.count("--security-opt no-new-privileges:true") == 3
    for path in (".github/workflows/voice-reference-pilot-image-smoke.yml", "Dockerfile", "pyproject.toml",
                 "agentch/cli.py", "agentch/voice_*.py"):
        assert f"      - {path}\n" in text, path


def test_workflow_uses_separate_mounts_and_checks_key_secrecy_and_cleanup() -> None:
    text = WORKFLOW.read_text()
    for target in ("target=/data", "target=/voice/store", "target=/voice/witness", "target=/voice/key$key_opt",
                   "target=/voice/model,readonly", "target=/voice/config/pilot.json,readonly"):
        assert target in text, target
    assert 'run_pilot init-disabled 0 rw init --create-key' in text
    assert 'run_pilot init 1 rw init --create-key' in text
    assert 'run_pilot reinit 1 ro init' in text and 'run_pilot replay 0 ro replay' in text
    assert '"key_absent_from_logs"' in text and '"archive_unchanged"' in text
    assert "if: always()" in text and 'docker image rm -f "$IMAGE"' in text
    assert 'sudo rm -rf -- "$RUNNER_TEMP/vrp-smoke"' in text
    # The generated key is only read by the final host check, never printed or copied into the log directory.
    assert "cat \"$VRP_ROOT/key" not in text and "pilot.key\" >" not in text


def test_ci_test_layer_is_separate_from_every_production_build_and_adds_only_pytest_and_tests() -> None:
    layer = E2E_DOCKERFILE.read_text()
    lines = _instructions(layer)
    assert lines[:2] == ["ARG PILOT_IMAGE", "FROM ${PILOT_IMAGE}"]  # no default base: built only from the CI image
    assert len(re.findall(r"^FROM ", layer, re.M)) == 1
    assert '"pytest==8.3.5"' in layer and "--only-binary=:all:" in layer and "pip check" in layer
    assert [line for line in lines if line.startswith(("COPY", "ADD"))] == ["COPY tests /opt/agentch-tests/tests"]
    # The tests run as uid 10001 (agentch), never as the root used for the pip install.
    users = [line for line in lines if line.startswith("USER ")]
    assert users == ["USER root", "USER agentch"]
    assert lines.index("USER agentch") > lines.index("COPY tests /opt/agentch-tests/tests")
    (cmd,) = [index for index, line in enumerate(lines) if line.startswith("CMD ")]
    assert cmd > lines.index("USER agentch") and "tests/test_voice_chunk_hint_pilot.py" in layer
    for forbidden in ("EXPOSE", "VOLUME", "curl", "wget", "KEY=", "TOKEN", "SECRET", ".onnx", "sherpa_onnx"):
        assert forbidden not in "\n".join(lines), forbidden
    # Nothing in the production build refers to the CI layer, and its tests stay out of production contexts.
    assert "ci/" not in DOCKERFILE.read_text() and "pytest" not in DOCKERFILE.read_text()
    assert re.search(r"^tests$", (ROOT / ".dockerignore").read_text(), re.M)
    for compose in sorted(ROOT.glob("docker-compose*.yml")):
        assert "voice-chunk-hint-e2e" not in compose.read_text(), compose.name


def test_workflow_runs_the_e2e_layer_offline_with_tmpfs_only_and_cleans_it_up() -> None:
    text = WORKFLOW.read_text()
    e2e = text.split("- name: Offline synthetic chunk-hint end-to-end tests", 1)[1].split("- name: Remove", 1)[0]
    assert "--mount" not in e2e and " -v " not in e2e and "--volume" not in e2e
    assert '--tmpfs "/data:ro,noexec,nosuid,nodev,size=1m"' in e2e
    assert '--tmpfs "/tmp:rw,noexec,nosuid,nodev,size=512m"' in e2e and "--memory 1g --memory-swap 1g" in e2e
    assert 'assert not host["Binds"] and all(m["Type"] == "tmpfs"' in e2e
    assert "passed(," in e2e  # the run must end with only passes (no skip, error or failure)
    assert 'docker image rm -f "$TEST_IMAGE"' in text and '"$RUNNER_TEMP/vrp-e2e-context"' in text


def test_chunk_hint_e2e_inputs_are_synthetic_mocked_and_deterministic() -> None:
    # What the container run proves is wiring on Linux, not recognition accuracy: guard the synthetic inputs.
    source = CHUNK_HINT_TEST.read_text()
    for needle in ("np.sin(2 * np.pi * hz * t)", "httpx.MockTransport", 'base_url="https://transcription.invalid/v1"',
                   'FAKE_KEY = "sk-test-not-a-real-key"', "class ToneVoiceBackend", "hashlib.sha256",
                   '"Synthetic Voice X"', "revoke-consent", "erase_segment", "confirm_erasure",
                   '"requires_human_confirmation": True', "assert world.archive_state() == before"):
        assert needle in source, needle
    for forbidden in ("import sherpa_onnx", ".onnx", "OPENAI_API_KEY", "/Users/", "/home/", "/srv/"):
        assert forbidden not in source, forbidden


def test_operator_guides_match_and_use_no_real_host_paths_or_published_ports() -> None:
    english, japanese = (path.read_text() for path in GUIDES)
    for guide in (english, japanese):
        for needle in ("--target voice-reference-pilot", "--network none", "--read-only", "--cap-drop ALL",
                       "no-new-privileges:true", "--user 10001:10001", "target=/voice/witness",
                       "target=/voice/key", "target=/voice/model,readonly",
                       "target=/voice/config/pilot.json,readonly", "target=/data"):
            assert needle in guide, needle
        for forbidden in ("/Users/", "/home/", " -p ", "--publish", "-P ", "/v1/admin", "docker compose up"):
            assert forbidden not in guide, forbidden
    # Both languages show the same commands.
    code = re.compile(r"```sh\n(.*?)```", re.S)
    assert code.findall(english) == code.findall(japanese)


def test_workflow_log_name_is_preserved_after_shifting_cli_arguments() -> None:
    text = (ROOT / ".github/workflows/voice-reference-pilot-image-smoke.yml").read_text()
    run = text.split("run_pilot() {", 1)[1].split("run_pilot init-disabled", 1)[0]
    assert "local label=$1 enabled=$2 key_mode=$3; shift 3" in run
    assert '"$logs/$label.rc"' in run and '"$logs/$1.rc"' not in run
    assert 'cat "$logs/$label.' not in run  # do not release output before checking for key material
