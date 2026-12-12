"""Admin routes for voice reference intents (scope: admin; see agentch.voice_reference_intents).

Default off: with AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED unset or false, preflight and grant answer
404 voice_reference_intents_disabled and write nothing. Listing, reading (with a fresh check) and revoking
existing intents stay available in every mode, so disabling the feature never prevents a revocation.
Authentication is the same bearer admin token as every other admin route (no cookies, so no CSRF surface).
Nothing here reads audio, extracts or stores a vector, or is exposed to read scope or MCP.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from agentch import people
from agentch import voice_reference_intents as intents
from agentch.api.deps import (
    RECORDING_ID_PATTERN,
    SPEAKER_ID_PATTERN,
    SPEAKER_LABEL_PATTERN,
    api_error,
    get_clock,
    get_connection,
    get_settings,
    require_admin,
)
from agentch.auth import Principal
from agentch.config import Settings
from agentch.db import read_snapshot, transaction
from agentch.timeutil import Clock, iso_from_ms, to_ms

SQLITE_MAX_INT = (1 << 63) - 1

router = APIRouter(prefix="/v1/admin/voice-reference-intents", dependencies=[Depends(require_admin)])


class SpanRequestBody(BaseModel):
    """Every identity the admin verified, repeated explicitly; nothing is inferred or defaulted."""

    model_config = ConfigDict(extra="forbid")
    person_id: str = Field(pattern=people.PERSON_ID_PATTERN)
    expected_person_revision: StrictInt = Field(ge=1, le=SQLITE_MAX_INT)
    recording_id: str = Field(pattern=RECORDING_ID_PATTERN)
    label: str = Field(pattern=SPEAKER_LABEL_PATTERN)
    speaker_id: str = Field(pattern=SPEAKER_ID_PATTERN)
    segment_id: StrictInt = Field(ge=1, le=SQLITE_MAX_INT)
    # Latest revision version of the segment the admin read (0 = never revised).
    expected_segment_revision_version: StrictInt = Field(ge=0, le=SQLITE_MAX_INT)
    # Centiseconds on the original recording timeline (1 cs = 10 ms = 160 samples).
    start_cs: StrictInt = Field(ge=0, le=intents.MAX_OFFSET_CS)
    end_cs: StrictInt = Field(ge=1, le=intents.MAX_OFFSET_CS)

    def to_request(self) -> intents.SpanRequest:
        return intents.SpanRequest(**self.model_dump(include=set(SpanRequestBody.model_fields)))


class GrantBody(SpanRequestBody):
    preflight_token: str = Field(pattern=intents.PREFLIGHT_TOKEN_PATTERN)
    # The admin listened and confirms that only the linked person speaks in the whole span.
    confirm_single_speaker: Literal[True]
    # The admin confirms that the person agreed to this span being kept as a future voice reference.
    confirm_consent: Literal[True]

    @field_validator("confirm_single_speaker", "confirm_consent", mode="before")
    @classmethod
    def require_json_true(cls, value: object) -> object:
        if value is not True:
            raise ValueError("must be the JSON boolean true")
        return value


class RevokeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Must repeat the path, so a mistyped or copied URL alone cannot revoke another intent.
    intent_id: str = Field(pattern=intents.INTENT_ID_PATTERN)
    confirm: Literal[True]

    @field_validator("confirm", mode="before")
    @classmethod
    def require_json_true(cls, value: object) -> object:
        if value is not True:
            raise ValueError("confirm must be the JSON boolean true")
        return value


def _require_enabled(settings: Settings) -> None:
    if not settings.voice_reference_intents_enabled:
        raise api_error(404, "voice_reference_intents_disabled",
                        "Voice reference intents are disabled (AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED).")


def _intent_error(exc: intents.IntentError) -> HTTPException:
    detail: dict[str, Any] = {"code": exc.code, "message": exc.message}
    if exc.blockers:
        detail["blockers"] = list(exc.blockers)
    return HTTPException(status_code=exc.status, detail=detail)


@router.post("/preflight")
def preflight_intent(
    body: SpanRequestBody,
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Read-only: reports blockers, or a preflight_token to grant this exact span. Writes nothing."""
    _require_enabled(settings)
    now_ms = to_ms(clock())
    try:
        with read_snapshot(conn):
            result = intents.preflight(conn, body.to_request(), now_ms=now_ms)
    except intents.IntentError as exc:
        raise _intent_error(exc) from None
    return {
        "kind": "voice_reference_intent_preflight",
        "eligible": not result.blockers,
        "blockers": list(result.blockers),
        "preflight_token": result.token,
        "span": intents.span_view(body.start_cs, body.end_cs),
        "audio_expires_at": iso_from_ms(result.snapshot.audio_expires_at_ms) if result.snapshot else None,
        "checked_at": iso_from_ms(now_ms),
        "notice": intents.NOTICE,
    }


@router.post("", status_code=201)
def grant_intent(
    body: GrantBody,
    response: Response,
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    settings: Settings = Depends(get_settings),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Grants one active intent if nothing changed since the preflight. A replay returns 200 changed false."""
    _require_enabled(settings)
    try:
        with transaction(conn):
            # A writer can wait on SQLite's lock; check expiry after getting it.
            now_ms = to_ms(clock())
            row, changed = intents.grant(conn, body.to_request(), body.preflight_token, now_ms=now_ms,
                                         token_id=principal.token_id)
    except intents.IntentError as exc:
        raise _intent_error(exc) from None
    if not changed:
        response.status_code = 200
    return {**intents.admin_view(row, now_ms), "changed": changed}


@router.get("")
def list_intents(
    person_id: str | None = Query(default=None, pattern=people.PERSON_ID_PATTERN),
    recording_id: str | None = Query(default=None, pattern=RECORDING_ID_PATTERN),
    limit: int = Query(default=50, ge=1, le=intents.MAX_PAGE),
    offset: int = Query(default=0, ge=0, le=10_000),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
) -> dict[str, Any]:
    now_ms = to_ms(clock())
    with read_snapshot(conn):
        rows = intents.list_intents(conn, person_id=person_id, recording_id=recording_id, limit=limit + 1,
                                    offset=offset)
    return {
        "intents": [intents.admin_view(row, now_ms) for row in rows[:limit]],
        "next_offset": offset + limit if len(rows) > limit else None,
    }


@router.get("/{intent_id}")
def get_intent(
    intent_id: str = Path(pattern=intents.INTENT_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """The stored intent plus a fresh, read-only check against the live state (check.usable)."""
    now_ms = to_ms(clock())
    try:
        with read_snapshot(conn):
            row = intents.require(conn, intent_id)
            if settings.voice_reference_intents_enabled:
                check = intents.fresh_check(conn, row, now_ms=now_ms)
            else:
                check = {"usable": False, "blockers": ["voice_reference_intents_disabled"],
                         "bound_facts_unchanged": False}
    except intents.IntentError as exc:
        raise _intent_error(exc) from None
    return {**intents.admin_view(row, now_ms), "check": {**check, "checked_at": iso_from_ms(now_ms)},
            "notice": intents.NOTICE}


@router.post("/{intent_id}/revoke")
def revoke_intent(
    body: RevokeBody,
    intent_id: str = Path(pattern=intents.INTENT_ID_PATTERN),
    conn: sqlite3.Connection = Depends(get_connection),
    clock: Clock = Depends(get_clock),
    principal: Principal = Depends(require_admin),
) -> dict[str, Any]:
    """Ends the intent for good. Already ended: changed false. Available even when the feature is disabled."""
    if body.intent_id != intent_id:
        raise api_error(422, "intent_id_mismatch", "intent_id in the body must equal the intent in the path.")
    now_ms = to_ms(clock())
    try:
        with transaction(conn):
            row, changed = intents.revoke(conn, intent_id, now_ms=now_ms, token_id=principal.token_id)
    except intents.IntentError as exc:
        raise _intent_error(exc) from None
    return {**intents.admin_view(row, now_ms), "changed": changed}
