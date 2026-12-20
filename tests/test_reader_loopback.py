"""A disposable archive, two loopback HTTP servers and fresh clients for each read.

Only generated speech and a local fake provider. No device, hosted connector, model
download, external notification, inherited read credentials or external endpoint.
"""

from contextlib import contextmanager
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Thread
import time

import uvicorn
from test_personal_tasks import mark, record
from test_reminder_preview import owner_task
from test_transcript_feed import _activate, _correct_segment, _erase_transcript, _segment_ids

from agentch.api import create_app
from agentch.api.feed import create_feed_app
from agentch.daily_recall import JST
from agentch.timeutil import utc_now


@contextmanager
def _serve(app):
    """Keep the OS-selected loopback port reserved until the server owns its socket."""
    config = uvicorn.Config(app, loop="asyncio", log_config=None, access_log=False, ws="none")
    server = uvicorn.Server(config)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not worker.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("test server failed to start")
                time.sleep(0.02)
            yield str(port)
        finally:
            server.should_exit = True
            worker.join(timeout=10)
            if worker.is_alive():
                raise RuntimeError("test server failed to stop")


def test_hourly_poll_and_fresh_cli_and_mcp_clients_use_current_evidence(harness, tmp_path, monkeypatch):
    # Disabling Uvicorn access logs changes this process-wide logger. Restore it on teardown.
    access = logging.getLogger("uvicorn.access")
    monkeypatch.setattr(access, "handlers", [])
    monkeypatch.setattr(access, "propagate", False)
    # Freeze server time at JST noon. A promise due tomorrow still qualifies if the
    # subprocess clock passes midnight while the test is running.
    now = utc_now().astimezone(JST).replace(hour=12, minute=0, second=0, microsecond=0)
    harness.clock.now = now
    feed_token = _activate(harness)
    read_token = harness.tokens["read"]
    rid = record(harness, "ソラマートへ牛乳を買いに行く。", "さっき牛乳を買ったよ。",
                 recorded_at=now.replace(hour=9).isoformat())
    mark(harness, rid)
    task_rid, task_id = owner_task(harness, recorded_at=now.replace(hour=10).isoformat())
    directory = tmp_path / "reader"
    summaries = str(directory / "summaries")
    api = create_app(harness.settings, clock=harness.clock)
    feed = create_feed_app(replace(harness.settings, transcript_feed_enabled=True))

    with _serve(api) as api_port, _serve(feed) as feed_port:
        def command(*args: str, line: str = "") -> dict:
            env = {
                "PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHONUTF8": "1",
                "AGENTCH_DATA_DIR": str(tmp_path / "unused"), "AGENTCH_TRANSCRIPTION_PROVIDER": "fake",
                "AGENTCH_API_URL": f"http://127.0.0.1:{api_port}", "AGENTCH_READ_TOKEN": read_token,
            }
            if args[0] == "sync-once":
                env["AGENTCH_FEED_TOKEN"] = feed_token
            process = subprocess.run(
                [sys.executable, "-m", "agentch", *args], cwd=Path(__file__).resolve().parents[1],
                env=env, input=line + "\n", capture_output=True, encoding="utf-8", timeout=30,
            )
            if any(value in process.stdout + process.stderr for value in (read_token, feed_token, "audio_url")):
                raise AssertionError("client disclosed a credential or audio link")
            if any(value in process.stderr for value in ("牛乳", rid, task_rid, "http://")):
                raise AssertionError("client logged private data")
            assert process.returncode == 0
            return json.loads(process.stdout)

        def poll():
            report = command("sync-once", "--api-port", api_port, "--feed-port", feed_port, "--expected", "3",
                             "--reader-dir", str(directory), "--refresh-summaries", "--preview-reminders")
            assert not any(value in str(report) for value in (rid, task_rid, "牛乳", "tfe_", "tfc2_"))
            return report

        def ask(text):
            return command("ask", "--api-port", api_port, "--summary-dir", summaries, "--json", line=text)

        first = poll()
        assert first["sync"] == "new" and first["added"] == 2 and first["summaries"]["saved"] == 2
        assert first["intake"]["received"] == 2 and first["intake"]["missing"] == 1
        assert first["preview"] == {"recorded": 1, "duplicates": 0}
        day = ask("今日何をした？")
        assert day["retrieval"] == "saved" and day["day"] == now.date().isoformat()
        assert {s["recording_id"] for s in day["sources"]} == {rid, task_rid}
        assert "買ったよ" in ask("今日ソラマードで牛乳買った？")["answer"]

        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "answer_question", "arguments": {"question": "あの会話で誰が何を言った？", "recording_id": rid},
        }}
        reply = command("mcp", "--summary-dir", summaries, line=json.dumps(request))["result"]
        assert not reply["isError"]
        conversation = json.loads(reply["content"][0]["text"])
        assert "録音者本人" in conversation["answer"] and "話者B" in conversation["answer"]
        assert all(s["ref"].startswith(f"agentch:{rid}/segments/") for s in conversation["sources"])
        task, = ask("自分がやることは？")["sources"]
        assert task["task_id"] == task_id and task["recording_id"] == task_rid
        retry = poll()
        assert retry["sync"] == "no_new" and retry["summaries"]["validated"] == 2
        assert retry["intake"]["missing"] == 1
        assert retry["preview"] == {"recorded": 0, "duplicates": 1}

        _correct_segment(harness, rid, _segment_ids(harness, rid)[1], "牛乳は買えなかった。")
        changed = ask("今日何をした？")
        assert "買ったよ" not in str(changed) and "買えなかった" in changed["answer"]
        assert any(s["evidence_ref"] for s in changed["sources"])
        assert poll()["updated"] == 1
        _erase_transcript(harness, rid)
        _erase_transcript(harness, task_rid)
        assert ask("今日何をした？")["status"] == "no_evidence"
        assert ask("自分がやることは？")["sources"] == []
        final = poll()
        assert final["removed"] == 2 and final["preview"] == {"recorded": 0, "duplicates": 0}
        assert ask("今日何をした？")["retrieval"] == "saved"
        assert not (tmp_path / "unused").exists()
