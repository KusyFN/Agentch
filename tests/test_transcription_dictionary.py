"""Synthetic checks: field-shape only, bounded operator vocabulary, no network."""
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from conftest import Harness, standard_wav

from agentch.config import ConfigError, Settings
from agentch.providers import ChunkContext, OpenAITranscriptionProvider
from agentch.runtime import build_provider, load_transcription_keywords

LOG = "agentch.api.ingest"
MARKER = "SYNTHETIC_PRIVATE_VALUE"
PATH = "/v1/audio/transcriptions"


def test_auday_diagnostics_default_off_and_no_sensitive_data(harness: Harness, caplog):
    caplog.set_level("INFO", logger=LOG)
    fields = {"keywords[]": ["FableWidget", "架空用語"], "prompt": MARKER, MARKER: MARKER}
    def upload(seed: int, *, scope: str = "ingest", source: str = "auday"):
        return harness.client.post(PATH, headers=harness.auth(scope),
            data={**fields, "source": source},
            files={"file": ("private-name.wav", standard_wav(seed=seed), "audio/wav")})
    assert upload(301).status_code == 202
    assert "auday_form_shape" not in caplog.text
    harness.client.app.state.settings = replace(harness.settings, auday_form_diagnostics=True)
    assert upload(302, scope="read").status_code == 403
    assert upload(303, source="manual").status_code == 202
    assert "auday_form_shape" not in caplog.text
    assert upload(304).status_code == 202
    rows = [rec.getMessage() for rec in caplog.records if "auday_form_shape" in rec.getMessage()]
    assert len(rows) == 1
    assert "'keywords[]': 2" in rows[0]
    assert "'prompt': 1" in rows[0] and "unknown_parts=1" in rows[0]
    assert "'file': 1" in rows[0]
    for sensitive in (MARKER, "private-name.wav", "FableWidget", "架空用語", harness.tokens["ingest"]):
        assert sensitive not in rows[0]


def test_worker_passes_exact_operator_keywords_without_extra_calls(harness: Harness, tmp_path: Path):
    path = tmp_path / "vocab.txt"
    path.write_text("FableWidget\n架空用語\nFableWidget\n", encoding="utf-8")
    hints = load_transcription_keywords({"AGENTCH_TRANSCRIPTION_KEYWORDS_FILE": str(path)})
    assert hints == ("FableWidget", "架空用語")
    sent = []
    def mock(request):
        sent.append(request.read())
        return httpx.Response(200, json={"text": "合成結果"})
    provider = OpenAITranscriptionProvider(api_key="synthetic", model="gpt-transcribe",
        base_url="https://synthetic.invalid/v1", timeout_seconds=2,
        keywords=hints, http_client=httpx.Client(transport=httpx.MockTransport(mock)))
    worker = harness.make_worker(provider)
    rid = harness.upload_ok(standard_wav(seed=305))
    harness.drain(worker)
    assert harness.job_for(rid)["status"] == "succeeded"
    assert sent
    assert len(sent) == 2
    for body in sent:
        assert body.count(b'name="keywords[]"') == 2
        assert b"FableWidget" in body and "架空用語".encode() in body
        assert b'name="prompt"' not in body
        assert b'name="language"' not in body
    assert "FableWidget" not in repr(provider)
    assert len(sent) == 2


@pytest.mark.parametrize("content", [b"<bad>", b"bad\rhidden", b"bad\x00", b"x"*4097, b"x"*81,
    ("\n".join(f"term{i}" for i in range(33))).encode(), b"\xff"])
def test_invalid_dictionary_fails_without_echo(tmp_path: Path, content: bytes):
    path = tmp_path / MARKER
    path.write_bytes(content)
    with pytest.raises(ConfigError, match="invalid AGENTCH_TRANSCRIPTION_KEYWORDS_FILE") as error:
        load_transcription_keywords({"AGENTCH_TRANSCRIPTION_KEYWORDS_FILE": str(path)})
    assert MARKER not in str(error.value)
    assert error.value.__cause__ is None


def test_no_dictionary_by_default_and_wrong_model_rejected(tmp_path: Path):
    assert load_transcription_keywords({}) == ()
    path = tmp_path / "terms.txt"
    path.write_text("synthetic", encoding="utf-8")
    settings = Settings(data_dir=tmp_path, transcription_provider="openai", openai_model="whisper-1")
    with pytest.raises(ConfigError, match="require"):
        build_provider(settings, {"AGENTCH_TRANSCRIPTION_KEYWORDS_FILE":str(path), "OPENAI_API_KEY":"synthetic"})
    settings = replace(settings, openai_model="gpt-transcribe")
    provider = build_provider(settings, {"AGENTCH_TRANSCRIPTION_KEYWORDS_FILE":str(path), "OPENAI_API_KEY":"synthetic"})
    assert provider.model == "gpt-transcribe"
    assert "synthetic" not in repr(provider)


def test_native_async_shape_keeps_receipt_and_result_contract(settings, clock, caplog):
    import secrets
    from fastapi.testclient import TestClient
    from agentch.api import create_app
    from agentch.auday_async import KEY_ENV
    from agentch.auth import SCOPES, create_token
    from agentch.db import connect
    from agentch.timeutil import to_ms

    settings = replace(settings, auday_async_enabled=True, auday_sync_enabled=True,
                       auday_form_diagnostics=True)
    app = create_app(settings, clock=clock, env={KEY_ENV: secrets.token_hex(32)})
    conn = connect(settings.db_path)
    try:
        tokens = {s: create_token(conn, name=f"test-{s}", scope=s, now_ms=to_ms(clock()))[1]
                  for s in SCOPES}
    finally:
        conn.close()
    caplog.set_level("INFO", logger=LOG)
    with TestClient(app) as client:
        h = Harness(settings=settings, clock=clock, client=client, tokens=tokens)
        result = client.post(PATH,
            headers={**h.auth("ingest"), "X-Auday-Async": "1"},
            data={"model": "whisper-1", "response_format": "verbose_json", "prompt": MARKER},
            files={"file": ("private-filename.wav", standard_wav(seed=306), "audio/wav")})
        assert result.status_code == 202
        receipt = result.json()
        assert "result_token" in receipt and "task_id" in receipt
        assert "'prompt': 1" in caplog.text and "async_header=True" in caplog.text
        assert MARKER not in caplog.text and "private-filename.wav" not in caplog.text
        worker = h.make_worker()
        try:
            h.drain(worker)
            returned = client.get(f"{PATH}/jobs/{receipt['task_id']}/result",
                headers={**h.auth("ingest"), "X-Auday-Result-Token": receipt["result_token"]})
            assert returned.status_code == 200
            assert "segments" in returned.json()
        finally:
            worker.close()
