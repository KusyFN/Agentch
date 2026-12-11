"""OpenAI-compatible multipart intake used by the Auday candidate adapter and manual uploads.

The Auday request schema is unverified. This endpoint accepts the fields an
OpenAI-compatible transcription client sends (file, model, language,
response_format, ...) and ignores unknown fields. Transcription is
asynchronous, so the response is 202 Accepted with job details and no `text`.
"""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, Depends, File, Form, Header, UploadFile
from fastapi.responses import JSONResponse, Response

from agentch.api.deps import api_error, get_clock, get_connection, get_settings, get_store, require_ingest
from agentch.auth import Principal
from agentch.config import Settings
from agentch.intake import (
    IDEMPOTENCY_KEY_PATTERN,
    SOURCES,
    EmptyUpload,
    IdempotencyConflict,
    IntakeRequest,
    RecordingAlreadyExpired,
    UploadTooLarge,
    register_upload,
    stage_upload,
)
from agentch.storage import AudioStore
from agentch.timeutil import Clock, to_ms

router = APIRouter()
_RESPONSE_FORMATS = ("json", "text")
# Shared with agentch.api.upload_limit so the pre-parse guard cannot drift from the route.
INTAKE_PATH = "/v1/audio/transcriptions"
INTAKE_METHOD = "POST"
INTAKE_SCOPE = "ingest"


@router.post(INTAKE_PATH)
def create_transcription(
    file: UploadFile = File(...),
    model: str | None = Form(default=None, max_length=100),
    response_format: str = Form(default="json"),
    recorded_at: str | None = Form(default=None, max_length=64),
    recorded_end_at: str | None = Form(default=None, max_length=64),
    source: str = Form(default="auday"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    principal: Principal = Depends(require_ingest),
    conn: sqlite3.Connection = Depends(get_connection),
    settings: Settings = Depends(get_settings),
    store: AudioStore = Depends(get_store),
    clock: Clock = Depends(get_clock),
) -> Response:
    if source not in SOURCES:
        raise api_error(422, "invalid_source", f"source must be one of {list(SOURCES)}")
    if response_format not in _RESPONSE_FORMATS:
        raise api_error(422, "unsupported_response_format", "response_format must be 'json' or 'text'")
    if idempotency_key is not None and not IDEMPOTENCY_KEY_PATTERN.match(idempotency_key):
        raise api_error(422, "invalid_idempotency_key", "Idempotency-Key must be 1-200 characters of [A-Za-z0-9._:-]")

    file.file.seek(0)
    try:
        staged = stage_upload(file.file, store, settings.max_upload_bytes)
    except UploadTooLarge as exc:
        raise api_error(413, "upload_too_large", f"The file exceeds {settings.max_upload_bytes} bytes.") from exc
    except EmptyUpload as exc:
        raise api_error(422, "empty_upload", "The uploaded file is empty.") from exc

    request = IntakeRequest(
        source=source,
        ingest_token_id=principal.token_id,
        idempotency_key=idempotency_key,
        client_recorded_at=recorded_at,
        original_filename=file.filename,
        client_model=model,
        client_recorded_end_at=recorded_end_at,
    )
    try:
        result = register_upload(conn, store, settings, staged, request, to_ms(clock()))
    except IdempotencyConflict as exc:
        raise api_error(409, "idempotency_key_reused", str(exc)) from exc
    except RecordingAlreadyExpired as exc:
        raise api_error(422, "recording_already_expired", str(exc)) from exc

    # 202 Accepted with no `text` field: an OpenAI-style client must not mistake an
    # accepted upload for a finished, empty transcript. response_format is still
    # validated for client compatibility, but both formats get the same job metadata.
    status_path = f"/v1/recordings/{result.recording_id}"
    headers = {
        "X-Agentch-Recording-Id": result.recording_id,
        "X-Agentch-Job-Id": result.job_id,
        "Location": status_path,
    }
    return JSONResponse(
        status_code=202,
        content={
            "object": "agentch.transcription_job",
            "agentch": {
                "recording_id": result.recording_id,
                "job_id": result.job_id,
                "status": result.status,
                "duplicate": result.duplicate,
                "status_url": status_path,
                "note": "Accepted for asynchronous transcription. Poll status_url with a read-scope token.",
            },
        },
        headers=headers,
    )
