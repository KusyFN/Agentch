#!/usr/bin/env python3
"""Synthetic Compose smoke for the native Auday async overlay: durable restart and duplicate uploads.

Runs the real `docker-compose.yml` + `docker-compose.auday-async.yml` stack under a NEW, throwaway
Compose project (own volume, own network, loopback-only port) with the fake provider and a
generated tone. Nothing external is contacted; no real key, audio or user is involved.

Scenario:
  1. config: the result-key secret reaches the api only (worker/retention get no secret, no key var);
  2. api alone (worker not started): async upload -> 202, status queued, result 409;
     same bytes again -> identical receipt, still one recording/job/task;
  3. restart api (same volume, same key file): same task/status, replay -> identical receipt;
     wrong result token / other ingest token -> 404 (cheap capability check);
  4. start worker + retention: bounded poll until completed; result has text and sane segment ranges;
  5. restart api and worker: result byte-identical, replay identical, still one recording/job/task.

Prerequisite (done by the CI workflow): a throwaway 64-hex key file readable by UID 10001 and not
world-readable. This script never reads or prints its content, nor tokens, task ids or env values.

Usage: python3 scripts/auday_async_compose_smoke.py --project NAME --key-file PATH --work-dir DIR [--port N]
Standard library only. Tears down its own project (containers, network, volume, local images) on exit.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import stat
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SECRET_TARGET = "/run/secrets/agentch_auday_result_key"
PATH = "/v1/audio/transcriptions"
JOBS = "/v1/audio/transcriptions/jobs"
API_UID = 10001
COUNT_SQL = (
    "import json,sqlite3;"
    "c=sqlite3.connect('file:/data/agentch.sqlite3?mode=ro',uri=True);"
    "print(json.dumps({t:c.execute('SELECT COUNT(*) FROM '+t).fetchone()[0]"
    " for t in ('recordings','jobs','auday_async_tasks')}))"
)


class SmokeError(AssertionError):
    pass


def check(cond: bool, message: str) -> None:
    if not cond:
        raise SmokeError(message)


def step(message: str) -> None:
    print(f"[auday-async-smoke] {message}", flush=True)


class Stack:
    def __init__(self, project: str, key_file: Path, work: Path, port: int) -> None:
        self.project, self.port = project, port
        self.owns_project = False
        env_file = work / "async-ci.env"
        override = work / "async-ci-override.yml"
        # Explicit env file: a stray .env in the checkout is never read.
        env_file.write_text(
            "AGENTCH_TRANSCRIPTION_PROVIDER=fake\nAGENTCH_TIMEZONE=UTC\nAGENTCH_OPENAI_MODEL=\n"
            f"AGENTCH_AUDAY_ASYNC_RESULT_KEY_HOST_FILE={key_file}\n", encoding="ascii")
        override.write_text(
            f'services:\n  api:\n    ports: !override\n      - "127.0.0.1:{port}:8080"\n', encoding="ascii")
        self.base = ["docker", "compose", "-p", project, "--project-directory", str(REPO),
                     "--env-file", str(env_file), "-f", str(REPO / "docker-compose.yml"),
                     "-f", str(REPO / "docker-compose.auday-async.yml"), "-f", str(override)]
        # The shell otherwise overrides --env-file. Never inherit application or Compose settings.
        self.env = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("AGENTCH_", "OPENAI_", "COMPOSE_"))
        }
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.url = f"http://127.0.0.1:{port}"

    def compose(self, *args: str, capture: bool = False, timeout: float = 600) -> str:
        # Output of commands that may carry tokens is captured, never echoed.
        result = subprocess.run([*self.base, *args], cwd=REPO, env=self.env, timeout=timeout,
                                stdout=subprocess.PIPE if capture else None, text=True)
        check(result.returncode == 0, f"docker compose {args[0]} failed (exit {result.returncode})")
        return result.stdout if capture else ""

    def container(self, service: str) -> str:
        cid = self.compose("ps", "-aq", service, capture=True).strip()
        check(bool(cid), f"no {service} container")
        return cid

    def inspect(self, service: str) -> dict:
        out = subprocess.run(["docker", "inspect", self.container(service)], stdout=subprocess.PIPE,
                             text=True, check=True, timeout=60).stdout
        return json.loads(out)[0]

    def counts(self) -> dict:
        return json.loads(self.compose("exec", "-T", "api", "python", "-c", COUNT_SQL, capture=True))

    def new_ingest_token(self, name: str) -> str:
        out = subprocess.run([*self.base, "exec", "-T", "api", "agentch", "token", "create", "--scope", "ingest",
                              "--name", name], cwd=REPO, env=self.env, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, timeout=60)
        token = out.stdout.strip()
        check(out.returncode == 0 and token and "\n" not in token, "could not create a synthetic ingest token")
        return token

    def request(self, method: str, path: str, *, body: bytes | None = None,
                headers: dict | None = None) -> tuple[int, bytes]:
        req = urllib.request.Request(self.url + path, data=body, method=method, headers=headers or {})
        try:
            with self.opener.open(req, timeout=40) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read()

    def wait_healthy(self, timeout: float = 120) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if self.request("GET", "/healthz")[0] == 200:
                    return
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            time.sleep(2)
        raise SmokeError("api did not become healthy in time")


def tone_wav() -> bytes:
    rate = 16000
    samples = [0] * (rate // 2) + [int(8000 * math.sin(2 * math.pi * 523 * i / rate)) for i in range(rate * 5 // 2)]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def multipart(audio: bytes) -> tuple[bytes, str]:
    boundary = "agentch-smoke-" + uuid.uuid4().hex
    parts = []
    for name, value in (("model", "whisper-1"), ("response_format", "verbose_json"), ("source", "auday")):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="tone.wav"\r\n'
                 "Content-Type: audio/wav\r\n\r\n".encode() + audio + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def code_of(body: bytes) -> str:
    try:
        return str(json.loads(body)["detail"]["code"])
    except (ValueError, KeyError, TypeError):
        return "<no code>"


class Client:
    def __init__(self, stack: Stack, token: str, audio: bytes) -> None:
        self.s, self.token = stack, token
        self.body, self.ctype = multipart(audio)

    def upload(self) -> dict:
        status, body = self.s.request("POST", PATH, body=self.body, headers={
            "Authorization": f"Bearer {self.token}", "X-Auday-Async": "1", "Content-Type": self.ctype})
        check(status == 202, f"async upload: HTTP {status} {code_of(body)}, want 202")
        receipt = json.loads(body)
        check(set(receipt) == {"auday_async", "task_id", "result_token", "duration_seconds"}, "receipt fields")
        check(receipt["auday_async"] == 1 and len(receipt["task_id"]) == 64 and len(receipt["result_token"]) == 64,
              "receipt shape")
        check(abs(receipt["duration_seconds"] - 3.0) <= 0.01, "receipt duration")
        return receipt

    def status(self, task: str, wait: int = 0) -> dict:
        status, body = self.s.request("POST", f"{JOBS}/{task}/status?wait_seconds={wait}")
        check(status == 200, f"status: HTTP {status} {code_of(body)}")
        return json.loads(body)

    def result(self, task: str, result_token: str, token: str | None = None) -> tuple[int, bytes]:
        return self.s.request("GET", f"{JOBS}/{task}/result", headers={
            "Authorization": f"Bearer {token or self.token}", "X-Auday-Result-Token": result_token})


def check_secret_scope(stack: Stack, key_file: Path) -> None:
    st = key_file.stat()
    check(st.st_uid == API_UID, "key file must be owned by the api UID 10001")
    check(not st.st_mode & (stat.S_IRWXG | stat.S_IRWXO), "key file must not be group/world accessible")
    cfg = json.loads(stack.compose("config", "--format", "json", capture=True))["services"]
    check([s["source"] for s in cfg["api"].get("secrets") or []] == ["agentch_auday_result_key"], "api secrets")
    check(cfg["api"]["environment"]["AGENTCH_AUDAY_ASYNC_ENABLED"] == "true", "async not enabled")
    for name in ("worker", "retention"):
        check(not cfg[name].get("secrets"), f"{name} receives a secret")
        check(not any("AUDAY_ASYNC" in k for k in cfg[name].get("environment") or {}), f"{name} has async vars")
    check(cfg["worker"]["environment"]["AGENTCH_TRANSCRIPTION_PROVIDER"] == "fake", "expected fake provider")
    ports = cfg["api"].get("ports") or []
    check(len(ports) == 1 and ports[0]["host_ip"] == "127.0.0.1"
          and str(ports[0]["published"]) == str(stack.port), "expected loopback-only API")
    step("config: fake provider, loopback API and API-only result key")


def check_mounts(stack: Stack) -> None:
    # Mount targets and variable NAMES only; secret content is never read.
    api = stack.inspect("api")
    secret_mounts = [m for m in api["Mounts"] if m["Destination"].startswith("/run/secrets")]
    check([m["Destination"] for m in secret_mounts] == [SECRET_TARGET], "api secret mount target")
    check(secret_mounts[0]["RW"] is False, "api secret mount must be read-only")
    data = [m for m in api["Mounts"] if m["Destination"] == "/data"]
    check(len(data) == 1 and data[0]["Name"] == f"{stack.project}_agentch-data", "api data volume")
    for name in ("worker", "retention"):
        c = stack.inspect(name)
        check(not any(m["Destination"].startswith("/run/secrets") for m in c["Mounts"]), f"{name} has a secret mount")
        keys = [e.split("=", 1)[0] for e in c["Config"]["Env"]]
        check(not any("AUDAY_ASYNC" in k for k in keys), f"{name} received an async/result-key variable")
    step("inspect: only the api mounts the result key; worker/retention do not")


def run(args: argparse.Namespace, stack: Stack) -> None:
    key_file = Path(args.key_file).resolve()
    check_secret_scope(stack, key_file)
    label = f"label=com.docker.compose.project={stack.project}"
    resources = [
        ("ps", "-aq", "--filter", label),
        ("network", "ls", "-q", "--filter", label),
        ("volume", "ls", "-q", "--filter", label),
        ("volume", "ls", "-q", "--filter", f"name=^{stack.project}_agentch-data$"),
    ]
    for command in resources:
        existing = subprocess.run(["docker", *command], env=stack.env, stdout=subprocess.PIPE,
                                  text=True, check=True, timeout=60).stdout.strip()
        check(not existing, "Compose project already has resources; leaving them untouched")
    # Only clean up after a clear ownership check, including when build or startup fails.
    stack.owns_project = True
    stack.compose("build")
    # Worker deliberately not started.
    stack.compose("up", "-d", "--no-deps", "api")
    stack.wait_healthy()
    uid = stack.compose("exec", "-T", "api", "id", "-u", capture=True).strip()
    check(uid == str(API_UID), "api must run as uid 10001")
    readable = subprocess.run([*stack.base, "exec", "-T", "api", "test", "-r", SECRET_TARGET],
                              cwd=REPO, env=stack.env, timeout=60).returncode
    check(readable == 0, "result key not readable by the api user")
    step("api healthy as uid 10001 with a readable result key; worker not started")

    ingest = stack.new_ingest_token("ci-async-smoke")
    other = stack.new_ingest_token("ci-async-other")
    client = Client(stack, ingest, tone_wav())

    first = client.upload()
    task, rtoken = first["task_id"], first["result_token"]
    st = client.status(task)
    check(st["state"] == "queued" and st["processed_seconds"] == 0, f"status before worker: {st.get('state')}")
    code, body = client.result(task, rtoken)
    check(code == 409 and code_of(body) == "result_not_ready", f"result before worker: {code} {code_of(body)}")
    check(client.upload() == first, "duplicate upload before restart changed the receipt")
    one = {"recordings": 1, "jobs": 1, "auday_async_tasks": 1}
    check(stack.counts() == one, "duplicate upload created extra rows")
    step("worker stopped: 202 receipt, queued, result 409, duplicate -> same receipt, 1/1/1 rows")

    stack.compose("restart", "api")
    stack.wait_healthy()
    check(client.status(task) == st, "status changed across api restart")
    check(client.upload() == first, "replay after api restart changed the receipt")
    code, body = client.result(task, rtoken)
    check(code == 409 and code_of(body) == "result_not_ready", "result after api restart")
    check(stack.counts() == one, "rows changed across api restart")
    bad = ("0" if rtoken[0] != "0" else "1") + rtoken[1:]
    for label, (c, b) in (("wrong result token", client.result(task, bad)),
                          ("other ingest token", client.result(task, rtoken, token=other))):
        check(c == 404 and code_of(b) == "task_not_found", f"{label}: HTTP {c} {code_of(b)}")
    step("api restarted: same task/status, identical replay receipt, wrong capabilities -> 404")

    stack.compose("up", "-d", "--no-deps", "worker", "retention")
    check_mounts(stack)
    deadline = time.monotonic() + args.complete_timeout
    state = ""
    while time.monotonic() < deadline:
        state = client.status(task, wait=5)["state"]
        if state in ("completed", "failed"):
            break
        time.sleep(1)
    check(state == "completed", f"task did not complete in time: {state}")
    code, result_body = client.result(task, rtoken)
    check(code == 200, f"result after completion: HTTP {code} {code_of(result_body)}")
    result = json.loads(result_body)
    check(isinstance(result.get("text"), str) and result["text"].strip(), "result text empty")
    segments = result.get("segments")
    check(isinstance(segments, list) and segments, "no segments")
    for seg in segments:
        check(set(seg) == {"start", "end", "text"}, "segment fields")
        check(0 <= seg["start"] < seg["end"] <= 3.0 + 0.05, "segment range outside the file")
        check(isinstance(seg["text"], str), "segment text")
    check(client.result(task, rtoken)[1] == result_body, "repeated result read differs")
    step(f"worker started: completed, {len(segments)} segment(s) within the file")

    stack.compose("restart", "api", "worker")
    stack.wait_healthy()
    check(client.status(task)["state"] == "completed", "status after full restart")
    code, again = client.result(task, rtoken)
    check(code == 200 and again == result_body, "result not byte-identical after api/worker restart")
    check(client.upload() == first, "replay after full restart changed the receipt")
    time.sleep(3)  # give a restarted worker a moment; a duplicate must not have queued anything
    check(stack.counts() == one, "duplicate after restart created a recording/job/task")
    check(client.result(task, rtoken)[1] == result_body, "result changed after replay")
    step("api+worker restarted: byte-identical result, identical receipt, still 1/1/1 rows")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True)
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--complete-timeout", type=float, default=180)
    parser.add_argument("--keep", action="store_true", help="skip teardown (local debugging only)")
    args = parser.parse_args()
    if not re.fullmatch(r"agentch-ci-[a-z0-9][a-z0-9_-]{0,60}", args.project):
        parser.error("project name must be a dedicated agentch-ci-* name")
    if not 1024 <= args.port <= 65535:
        parser.error("port must be in 1024..65535")
    stack = None
    try:
        work = Path(args.work_dir).resolve()
        work.mkdir(parents=True, exist_ok=True)
        stack = Stack(args.project, Path(args.key_file).resolve(), work, args.port)
        run(args, stack)
        step("OK")
        return 0
    except (SmokeError, subprocess.TimeoutExpired) as err:
        print(f"[auday-async-smoke] FAILED: {err}", file=sys.stderr)
        if stack is not None and stack.owns_project:
            # Service logs only (access logs redact task ids); no env, config or token output.
            subprocess.run([*stack.base, "ps", "-a"], cwd=REPO, env=stack.env, timeout=60)
            subprocess.run([*stack.base, "logs", "--no-color", "--tail", "80", "api", "worker"],
                           cwd=REPO, env=stack.env, timeout=60)
        return 1
    finally:
        if stack is not None and stack.owns_project and not args.keep:
            # Only this synthetic project: its containers, network, volume and locally built images.
            subprocess.run([*stack.base, "down", "--volumes", "--remove-orphans", "--rmi", "local",
                            "--timeout", "20"], cwd=REPO, env=stack.env, timeout=300)


if __name__ == "__main__":
    sys.exit(main())
