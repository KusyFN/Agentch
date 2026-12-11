"""Ingest, read and admin scopes are isolated from each other."""

from __future__ import annotations

import pytest
from conftest import Harness, standard_wav

from agentch.auth import revoke_token
from agentch.db import connect
from agentch.timeutil import to_ms

PROTECTED = [
    ("GET", "/v1/search?q=abc", "read"),
    ("GET", "/v1/recordings", "read"),
    ("GET", "/v1/tasks", "read"),
    ("GET", "/v1/follow-ups", "read"),
    ("GET", "/v1/admin/jobs", "admin"),
    ("GET", "/v1/admin/usage", "admin"),
    ("POST", "/v1/admin/retention/purge", "admin"),
]


@pytest.mark.parametrize(("method", "path", "required_scope"), PROTECTED)
@pytest.mark.parametrize("scope", ["ingest", "read", "admin"])
def test_each_endpoint_accepts_only_its_own_scope(
    harness: Harness, method: str, path: str, required_scope: str, scope: str
) -> None:
    response = harness.client.request(method, path, headers=harness.auth(scope))

    if scope == required_scope:
        assert response.status_code == 200, response.text
    else:
        assert response.status_code == 403
        assert response.json()["detail"]["code"] == "insufficient_scope"


@pytest.mark.parametrize(("method", "path", "required_scope"), PROTECTED)
def test_missing_or_malformed_credentials_are_unauthorized(
    harness: Harness, method: str, path: str, required_scope: str
) -> None:
    assert harness.client.request(method, path).status_code == 401
    bad = {"Authorization": "Bearer agentch_not-a-real-token"}
    assert harness.client.request(method, path, headers=bad).status_code == 401
    basic = {"Authorization": f"Basic {harness.tokens[required_scope]}"}
    assert harness.client.request(method, path, headers=basic).status_code == 401


@pytest.mark.parametrize("scope", ["read", "admin"])
def test_non_ingest_tokens_cannot_upload(harness: Harness, scope: str) -> None:
    response = harness.upload(standard_wav(seed=40), scope=scope)

    assert response.status_code == 403
    assert harness.get("/v1/admin/jobs", scope="admin").json()["jobs"] == []


def test_ingest_token_cannot_read_what_it_uploaded(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=41))

    assert harness.get(f"/v1/recordings/{recording_id}", scope="ingest").status_code == 403
    assert harness.get(f"/v1/recordings/{recording_id}", scope="read").status_code == 200


def test_revoked_token_is_rejected(harness: Harness) -> None:
    conn = connect(harness.settings.db_path)
    try:
        token_id = conn.execute("SELECT id FROM api_tokens WHERE scope = 'read'").fetchone()["id"]
        assert revoke_token(conn, token_id, to_ms(harness.clock()))
    finally:
        conn.close()

    assert harness.get("/v1/recordings").status_code == 401


def test_tokens_are_stored_only_as_hashes(harness: Harness) -> None:
    database_files = [harness.settings.db_path, harness.settings.db_path.with_name("agentch.sqlite3-wal")]
    raw_database = b"".join(path.read_bytes() for path in database_files if path.exists())
    assert b"api_tokens" in raw_database  # sanity check: we are reading the real database
    # Count instead of asserting per token so a failure never prints a token value.
    leaked = sum(token.encode() in raw_database for token in harness.tokens.values())
    assert leaked == 0, f"{leaked} raw token(s) found in the database"


def test_health_needs_no_token_and_no_web_ui_or_audio_routes_exist(harness: Harness) -> None:
    assert harness.client.get("/healthz").json() == {"status": "ok"}
    assert harness.client.get("/docs").status_code == 404
    # Uses the public OpenAPI schema rather than app.routes, whose entry types are a
    # FastAPI internal (newer releases include router entries without `.path`).
    paths = set(harness.client.get("/openapi.json").json()["paths"])
    assert "/v1/audio/transcriptions" in paths
    assert not any("audio" in path and path != "/v1/audio/transcriptions" for path in paths)
    assert not any(word in path for path in paths for word in ("download", "play", "stream", "media"))
    # Routes hidden from the schema are checked directly.
    for path in ("/v1/audio/download", "/v1/audio/stream", "/v1/recordings/rec_x/audio", "/media"):
        assert harness.client.get(path, headers=harness.auth("read")).status_code in (404, 405, 422)
