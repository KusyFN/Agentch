"""OpenAI-compatible multipart intake used by the Auday candidate adapter and manual uploads.

The Auday request schema is unverified. This endpoint accepts the fields an
OpenAI-compatible transcription client sends (file, model, language,
response_format, ...) and ignores unknown fields. Transcription is
asynchronous, so the response is 202 Accepted with job details and no `text`.

Exception (opt-in, AGENTCH_AUDAY_SYNC_ENABLED): response_format=verbose_json waits briefly
for the result and answers 200 with timestamped JSON, or an explicit error (see agentch.auday_sync).
"""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, Depends, File, Form, Header, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from agentch.api.deps import api_error, get_clock, get_connection, get_settings, get_store, require_ingest
from agentch.auday_sync import SyncError, SyncWaiter, check_provenance, validate_sync_wav, wait_for_result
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
# Only honored when AGENTCH_AUDAY_SYNC_ENABLED is set; diarized_json is not supported.
SYNC_RESPONSE_FORMAT = "verbose_json"
# Shared with agentch.api.upload_limit so the pre-parse guard cannot drift from the route.
INTAKE_PATH = "/v1/audio/transcriptions"
INTAKE_METHOD = "POST"
INTAKE_SCOPE = "ingest"


@router.post(INTAKE_PATH)
def create_transcription(
    request: Request,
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
    synchronous = settings.auday_sync_enabled and response_format == SYNC_RESPONSE_FORMAT
    if response_format not in _RESPONSE_FORMATS and not synchronous:
        allowed = "'json', 'text' or 'verbose_json'" if settings.auday_sync_enabled else "'json' or 'text'"
        raise api_error(422, "unsupported_response_format", f"response_format must be {allowed}")
    if idempotency_key is not None and not IDEMPOTENCY_KEY_PATTERN.match(idempotency_key):
        raise api_error(422, "invalid_idempotency_key", "Idempotency-Key must be 1-200 characters of [A-Za-z0-9._:-]")
    if synchronous:
        if source != "auday":
            raise api_error(422, "invalid_source", "Synchronous verbose_json is only available for source 'auday'.")
        waiter: SyncWaiter = request.app.state.auday_sync
        if not waiter.slots.acquire(blocking=False):
            raise api_error(
                503, "sync_capacity_exhausted", "Too many synchronous transcriptions are in progress.",
                {"Retry-After": "5"},
            )
        try:
            return _create_synchronous(file, model, recorded_at, recorded_end_at, idempotency_key,
                                       principal, conn, settings, store, clock, waiter)
        finally:
            waiter.slots.release()

    file.file.seek(0)
    try:
        staged = stage_upload(file.file, store, settings.max_upload_bytes)
    except UploadTooLarge as exc:
        raise api_error(413, "upload_too_large", f"The file exceeds {settings.max_upload_bytes} bytes.") from exc
    except EmptyUpload as exc:
        raise api_error(422, "empty_upload", "The uploaded file is empty.") from exc

    intake = IntakeRequest(
        source=source,
        ingest_token_id=principal.token_id,
        idempotency_key=idempotency_key,
        client_recorded_at=recorded_at,
        original_filename=file.filename,
        client_model=model,
        client_recorded_end_at=recorded_end_at,
    )
    try:
        result = register_upload(conn, store, settings, staged, intake, to_ms(clock()))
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


def _create_synchronous(
    file: UploadFile,
    model: str | None,
    recorded_at: str | None,
    recorded_end_at: str | None,
    idempotency_key: str | None,
    principal: Principal,
    conn: sqlite3.Connection,
    settings: Settings,
    store: AudioStore,
    clock: Clock,
    waiter: SyncWaiter,
) -> Response:
    """Opt-in Auday verbose_json: same intake, then a bounded wait for THIS recording's result.

    Every failure is an explicit 4xx/5xx; a generic 202 is never returned in this mode.
    X-Auday-Async is ignored: the request always finishes synchronously.
    """
    byte_limit = min(settings.auday_sync_max_upload_bytes, settings.max_upload_bytes)
    file.file.seek(0)
    try:
        staged = stage_upload(file.file, store, byte_limit)
    except UploadTooLarge as exc:
        raise api_error(413, "upload_too_large", f"Synchronous mode accepts at most {byte_limit} bytes.") from exc
    except EmptyUpload as exc:
        raise api_error(422, "empty_upload", "The uploaded file is empty.") from exc

    try:
        validate_sync_wav(staged.path, settings.auday_sync_max_audio_seconds)
    except SyncError as exc:
        staged.path.unlink(missing_ok=True)
        raise api_error(exc.status_code, exc.code, exc.message) from exc
    except BaseException:
        staged.path.unlink(missing_ok=True)
        raise

    intake = IntakeRequest(
        source="auday",
        ingest_token_id=principal.token_id,
        idempotency_key=idempotency_key,
        client_recorded_at=recorded_at,
        original_filename=file.filename,
        client_model=model,
        client_recorded_end_at=recorded_end_at,
    )
    try:
        result = register_upload(conn, store, settings, staged, intake, to_ms(clock()))
    except IdempotencyConflict as exc:
        raise api_error(409, "idempotency_key_reused", str(exc)) from exc
    except RecordingAlreadyExpired as exc:
        raise api_error(422, "recording_already_expired", str(exc)) from exc

    try:
        # Dedupe is global across tokens: only this token's own auday recording may be waited on.
        check_provenance(conn, result.recording_id, principal.token_id, "auday")
        body = wait_for_result(
            conn, waiter, result.recording_id,
            token_id=principal.token_id,
            wait_seconds=settings.auday_sync_wait_seconds,
            max_audio_ms=settings.auday_sync_max_audio_seconds * 1000,
        )
    except SyncError as exc:
        raise api_error(exc.status_code, exc.code, exc.message, exc.headers) from exc
    return JSONResponse(status_code=200, content=body, headers={"X-Agentch-Recording-Id": result.recording_id})
