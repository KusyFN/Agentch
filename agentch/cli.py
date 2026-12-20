"""Command line entry point: `agentch <command>`.

Tokens are created only here (never via HTTP), so issuing credentials requires
shell access to the host that owns the data directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sqlite3
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

from agentch.auday_import import (
    DEFAULT_MAX_MEMBER_BYTES,
    DEFAULT_MAX_MEMBERS,
    DEFAULT_MAX_TOTAL_BYTES,
    ImportAborted,
    ImportLimits,
    import_auday_zip,
    load_timestamp_mapping,
)
from agentch.auday_metadata import DEFAULT_MAX_BYTES as DEFAULT_PROJECTION_BYTES
from agentch.auday_metadata import DEFAULT_MAX_RECORDS as DEFAULT_PROJECTION_RECORDS
from agentch.auday_metadata import PreflightAborted, load_projection, preflight
from agentch.auth import SCOPES, create_token, list_tokens, revoke_token
from agentch.config import ConfigError, Settings
from agentch.db import connect, init_db, transaction
from agentch.due_recheck import recheck_legacy_due_dates
from agentch.retention import purge_expired_audio
from agentch.segment_erasure import MAX_MANIFEST_BYTES, ManifestError, apply_manifest, export_manifest
from agentch.storage import AudioStore
from agentch.timeutil import iso_from_ms, parse_aware_timestamp, to_ms, utc_now
from agentch.transcript_feed import FeedCredentialError
from agentch.transcript_feed import create_credential as create_feed_credential
from agentch.transcript_feed import list_credentials as list_feed_credentials
from agentch.transcript_feed import revoke_credential as revoke_feed_credential
from agentch.transcript_feed import rotate_credential as rotate_feed_credential

DEFAULT_API_URL = "http://127.0.0.1:8080"


def main(argv: list[str] | None = None, *, voice_pilot_dependencies: object | None = None) -> int:
    """``voice_pilot_dependencies`` (a ``agentch.voice_reference_pilot.PilotDependencies``) lets tests inject the
    clock and the embedding backend of ``voice-reference-pilot``; every other command ignores it."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)
    args.voice_pilot_dependencies = voice_pilot_dependencies
    try:
        return args.handler(args)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentch", description="Agent-first wearable audio archive")
    commands = parser.add_subparsers(required=True, metavar="command")

    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.set_defaults(handler=_serve)

    serve_feed = commands.add_parser(
        "serve-feed",
        help="run the opt-in incremental transcript feed on a loopback address (separate from the API)",
        description=(
            "Serves only the read-only transcript feed (docs/transcript-feed.md) for the single feed credential. "
            "Requires AGENTCH_TRANSCRIPT_FEED_ENABLED=true and an archive the main API or worker already upgraded. "
            "Refuses any non-loopback --host."
        ),
    )
    serve_feed.add_argument("--host", default="127.0.0.1")
    serve_feed.add_argument("--port", type=int, default=8090)
    serve_feed.set_defaults(handler=_serve_feed)

    sync = commands.add_parser(
        "sync-once", help="read the loopback feed once and print counts only; never sends a notification",
    )
    sync.add_argument("--reader-dir", type=Path, required=True, help="dedicated, private consumer directory")
    sync.add_argument("--api-port", type=int, default=8080)
    sync.add_argument("--feed-port", type=int, default=8090)
    sync.add_argument("--minutes", type=int, default=60, help="look back 1 to 1440 minutes for Auday receipts")
    sync.add_argument("--expected", type=int, help="known number of distinct Auday recordings expected")
    sync.add_argument("--preview-reminders", action="store_true", help="record local mock receipts only")
    sync.add_argument("--refresh-summaries", action="store_true", help="save two private JST briefs for MCP")
    sync.set_defaults(handler=_sync_once)

    feed_credential = commands.add_parser(
        "feed-credential", help="manage the single transcript feed credential (separate from API tokens)"
    )
    feed_commands = feed_credential.add_subparsers(required=True, metavar="action")
    feed_create = feed_commands.add_parser(
        "create", help="create the feed credential (printed once); it starts at the current feed head (no backfill)"
    )
    feed_create.add_argument("--name", required=True)
    feed_create.set_defaults(handler=_feed_credential_create)
    feed_list = feed_commands.add_parser("list", help="list feed credentials (never shows secrets)")
    feed_list.set_defaults(handler=_feed_credential_list)
    feed_rotate = feed_commands.add_parser(
        "rotate",
        help="replace the active feed credential with a new secret (printed once) that keeps its activation, "
        "so the reader's saved cursor stays valid",
    )
    feed_rotate.add_argument("credential_id")
    feed_rotate.set_defaults(handler=_feed_credential_rotate)
    feed_revoke = feed_commands.add_parser("revoke", help="revoke a feed credential by its tfk_ id")
    feed_revoke.add_argument("credential_id")
    feed_revoke.set_defaults(handler=_feed_credential_revoke)

    worker = commands.add_parser("worker", help="run the transcription worker and retention purge")
    worker.add_argument("--once", action="store_true", help="process ready jobs, then exit")
    worker.set_defaults(handler=_worker)

    token = commands.add_parser("token", help="manage API tokens")
    token_commands = token.add_subparsers(required=True, metavar="action")
    token_create = token_commands.add_parser("create", help="create a token (printed once)")
    token_create.add_argument("--scope", choices=SCOPES, required=True)
    token_create.add_argument("--name", required=True)
    token_create.set_defaults(handler=_token_create)
    token_list = token_commands.add_parser("list", help="list tokens (never shows secrets)")
    token_list.set_defaults(handler=_token_list)
    token_revoke = token_commands.add_parser("revoke", help="revoke a token by id")
    token_revoke.add_argument("token_id", type=int)
    token_revoke.set_defaults(handler=_token_revoke)

    purge = commands.add_parser("purge", help="delete expired audio now")
    purge.set_defaults(handler=_purge)

    retention = commands.add_parser(
        "retention",
        help="run the dedicated audio retention scheduler (no API, provider or key needed)",
        description=(
            "Purges expired audio at startup and then every AGENTCH_PURGE_INTERVAL_SECONDS (10-3600). "
            "Independent of the API and transcription worker. Set AGENTCH_RETENTION_MODE=dedicated on the "
            "worker so it skips its own periodic purge. Stops cleanly on SIGTERM/SIGINT."
        ),
    )
    retention_mode = retention.add_mutually_exclusive_group()
    retention_mode.add_argument("--once", action="store_true", help="run one cycle; exit 1 if it failed or could not delete some expired audio")
    retention_mode.add_argument(
        "--check", action="store_true", help="exit 0 if a scheduler cycle succeeded recently (for healthchecks)"
    )
    retention.set_defaults(handler=_retention)

    recheck = commands.add_parser(
        "recheck-due-dates",
        help="re-derive recording-date-dependent due dates of tasks created before schema 4",
        description=(
            "Re-derives '明日'/'12月15日'-style due dates of task candidates created before schema version 4 "
            "from the local date (AGENTCH_TIMEZONE) of their source chunk. A chunk spanning local midnight or a "
            "recording with unknown time gets no date. Review state, completion, text and citations are not "
            "changed. Already rechecked rows are skipped, so it is safe to run again. Prints a JSON report."
        ),
    )
    recheck.set_defaults(handler=_recheck_due_dates)

    ingest = commands.add_parser("ingest", help="upload a local audio file through the ingest API (manual intake)")
    ingest.add_argument("path", type=Path)
    ingest.add_argument("--recorded-at", help="ISO 8601 timestamp with UTC offset, e.g. 2026-12-01T10:00:00+09:00")
    ingest.add_argument(
        "--recorded-end-at",
        help="explicit source end, ISO 8601 with UTC offset; trusted only with a trusted --recorded-at",
    )
    ingest.add_argument("--idempotency-key")
    ingest.set_defaults(handler=_ingest)

    auday = commands.add_parser(
        "import-auday",
        help="fallback: upload M4A files from an Auday batch-export ZIP as source=auday",
        description=(
            "Uploads each .m4a member of an Auday batch-export ZIP through the ingest API (source=auday), "
            "using AGENTCH_INGEST_TOKEN and AGENTCH_API_URL. Members are streamed into a private temporary "
            "directory under generated names; archive paths are never used on disk. Non-M4A, symlink and "
            "encrypted members are skipped. Recording times are UNKNOWN (only the receive time is recorded) unless "
            "--timestamps supplies an authoritative mapping; dates are never inferred from filenames. "
            "Duplicates are detected by SHA-256 (Idempotency-Key). Prints a JSON receipt; exit 1 if any "
            "member failed or was rejected. Manual fallback only: not proof of unattended or device compatibility."
        ),
    )
    auday.add_argument("zip_path", type=Path, metavar="ZIP")
    auday.add_argument(
        "--timestamps",
        type=Path,
        metavar="JSON",
        help='authoritative mapping file {"<exact member name>": "2026-12-01T10:00:00+09:00", ...}',
    )
    auday.add_argument("--max-members", type=int, default=DEFAULT_MAX_MEMBERS, help="max ZIP entries (default %(default)s)")
    auday.add_argument(
        "--max-member-bytes", type=int, default=DEFAULT_MAX_MEMBER_BYTES, help="max decompressed bytes per member"
    )
    auday.add_argument(
        "--max-total-bytes", type=int, default=DEFAULT_MAX_TOTAL_BYTES, help="max decompressed bytes for the archive"
    )
    auday.set_defaults(handler=_import_auday)

    meta = commands.add_parser(
        "auday-metadata-preflight",
        help="read-only: verify a reviewed local Auday metadata projection (no network, no DB)",
        description=(
            "Validates ONE local, reviewed Agentch metadata projection JSON (schemaVersion 1). "
            "Native exports not explicitly prepared as an Agentch metadata projection are refused. Verified transcript/highlight "
            "records are printed with exact timezone-aware start/end and source ids; bodies and names are never "
            "printed. Highlights are AI-generated, not raw Watch marks. Raw-mark, speaker/voice, location and "
            "health fields are refused. Does not touch the archive or database; clip matching and applying are "
            "not implemented. Exit 0 if clean, 1 on rejected/conflicting records, 2 if the file is refused."
        ),
    )
    meta.add_argument("projection", type=Path, metavar="JSON")
    meta.add_argument("--max-bytes", type=int, default=DEFAULT_PROJECTION_BYTES, help="max input size (default %(default)s)")
    meta.add_argument("--max-records", type=int, default=DEFAULT_PROJECTION_RECORDS, help="max records (default %(default)s)")
    meta.add_argument("--counts-only", action="store_true", help="print counts and reasons, not verified records")
    meta.set_defaults(handler=_auday_metadata_preflight)

    manifest = commands.add_parser(
        "erasure-manifest",
        help="export or re-apply transcript erasures (offline; for restoring backups)",
        description=(
            "Identity-only list of recording-wide and per-segment transcript erasures plus id high-water marks "
            "(no text, notes or names). Run with the API, worker and every agent client stopped. 'apply' is all "
            "or nothing: any entry that does not match exactly is reported and nothing is changed."
        ),
    )
    manifest_commands = manifest.add_subparsers(required=True, metavar="action")
    manifest_export = manifest_commands.add_parser("export", help="write the manifest of this database (mode 0600)")
    manifest_export.add_argument("output", type=Path)
    manifest_export.set_defaults(handler=_manifest_export)
    manifest_apply = manifest_commands.add_parser("apply", help="re-apply a manifest to a restored database")
    manifest_apply.add_argument("input", type=Path)
    apply_mode = manifest_apply.add_mutually_exclusive_group()
    apply_mode.add_argument("--dry-run", action="store_true", help="report only; always rolls back (the default)")
    apply_mode.add_argument(
        "--confirm-to-apply", action="store_true", help="actually change the database (otherwise a dry run)"
    )
    manifest_apply.set_defaults(handler=_manifest_apply)

    mcp = commands.add_parser("mcp", help="run the read-only MCP server on stdio")
    mcp.add_argument("--summary-dir", type=Path, help="private summaries subdirectory populated by sync-once")
    mcp.set_defaults(handler=_mcp)

    ask = commands.add_parser(
        "ask", help="read one Japanese question or JSON object from stdin and print a cited local answer",
        description="Reads only from 127.0.0.1. The output contains sensitive quotes and citation IDs.",
    )
    ask.add_argument("--api-port", type=int, default=8080)
    ask.add_argument("--summary-dir", type=Path, help="private summaries subdirectory populated by sync-once")
    ask.add_argument("--json", action="store_true", help="print the structured answer with source and paging data")
    ask.set_defaults(handler=_ask)

    _add_voice_reference_pilot(commands)
    return parser


VOICE_PILOT_ID_PREFIXES = {"store": "vrs_", "consent": "vrc_", "reference": "vrr_", "stop": "vst_"}


def _add_voice_reference_pilot(commands: argparse._SubParsersAction) -> None:
    pilot = commands.add_parser(
        "voice-reference-pilot",
        help="default-off local operator pilot for consented voice references (needs the voice-references extra)",
        description=(
            "Local, operator-run steps for retained voice references (Issue #66): init, authorize-retention, enroll, "
            "candidate, chunk-hint-candidate, review-recording, revoke-consent, replay. Every step except new-id "
            "needs --config, a pilot config JSON owned by you. init, authorize-retention, enroll and all candidate commands "
            "also need \"enabled\": true in that config and "
            "AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED=1. revoke-consent and replay are never blocked by those "
            "switches. The key is read only from the config's key_file and is never printed. Nothing here links, "
            "names or relabels a speaker, runs in the background, or uses the network. Prints one JSON object; "
            "exit 0 if allowed, 1 if a policy refused (see 'code'), 2 for a refused config, path or input."
        ),
    )
    actions = pilot.add_subparsers(required=True, metavar="action")
    with_config = argparse.ArgumentParser(add_help=False)
    with_config.add_argument("--config", type=Path, required=True, metavar="JSON", help="the pilot config file")

    new_id = actions.add_parser("new-id", help="print a new random id (no config, touches nothing)")
    new_id.add_argument("kind", choices=sorted(VOICE_PILOT_ID_PREFIXES))
    new_id.set_defaults(handler=_voice_pilot_new_id)

    init = actions.add_parser("init", parents=[with_config],
                              help="create the private store, witness and key directories, then the witness and store")
    init.add_argument("--create-key", action="store_true",
                      help="also write a new random key to key_file (mode 0600; refused if it exists)")
    init.set_defaults(handler=_voice_pilot, pilot_action="init")

    authorize = actions.add_parser(
        "authorize-retention", parents=[with_config],
        help="register one retention consent for a person after naming and confirming one exact intent",
    )
    authorize.add_argument("--consent-id", required=True, help="vrc_ id chosen with 'new-id consent'")
    authorize.add_argument("--person-id", required=True, help="per_ id of the confirmed person who consented")
    authorize.add_argument("--intent", required=True, help="vri_ id of the granted source intent")
    authorize.add_argument("--confirm-intent", required=True, help="the same vri_ id again")
    authorize.add_argument("--expires-at", required=True, help="consent end, ISO 8601 with UTC offset")
    authorize.add_argument("--purpose", action="append", required=True,
                           choices=["retain_reference", "suggest_for_human_review"],
                           help="a consented purpose; repeat for both (retain_reference is required)")
    authorize.add_argument("--subject-consented", action="store_true",
                           help="you confirm the subject explicitly agreed to these purposes until --expires-at")
    authorize.set_defaults(handler=_voice_pilot, pilot_action="authorize-retention")

    enroll = actions.add_parser("enroll", parents=[with_config],
                                help="derive and seal one reference from a named, confirmed intent")
    enroll.add_argument("--intent", required=True)
    enroll.add_argument("--confirm-intent", required=True)
    enroll.add_argument("--consent-id", required=True)
    enroll.add_argument("--reference-id", required=True, help="vrr_ id; reuse the same id to retry safely")
    enroll.set_defaults(handler=_voice_pilot, pilot_action="enroll")

    candidate = actions.add_parser("candidate", parents=[with_config],
                                   help="read-only: propose a person for one bounded query span, for human review")
    candidate.add_argument("--recording-id", required=True)
    candidate.add_argument("--label", required=True, help="slot letter of the span, e.g. A")
    candidate.add_argument("--start-cs", type=int, required=True, help="span start, centiseconds")
    candidate.add_argument("--end-cs", type=int, required=True, help="span end, centiseconds (3-15 s after start)")
    candidate.set_defaults(handler=_voice_pilot, pilot_action="candidate")

    hint_candidate = actions.add_parser(
        "chunk-hint-candidate", parents=[with_config],
        help="read-only: propose a person for one span under one exact chunk-local provider hint (c<i>-s<n>), "
             "for human review",
    )
    hint_candidate.add_argument("--recording-id", required=True)
    hint_candidate.add_argument("--chunk-index", type=int, required=True, help="the i of hint key c<i>-s<n>")
    hint_candidate.add_argument("--ordinal", type=int, required=True,
                                help="the n of hint key c<i>-s<n>; meaningful only inside that one chunk")
    hint_candidate.add_argument("--start-cs", type=int, required=True, help="span start, centiseconds")
    hint_candidate.add_argument("--end-cs", type=int, required=True, help="span end, centiseconds (3-15 s after start)")
    hint_candidate.set_defaults(handler=_voice_pilot, pilot_action="chunk-hint-candidate")

    review = actions.add_parser(
        "review-recording", parents=[with_config],
        help="review one page of local 3–15 s comparisons without assigning or enrolling speakers",
    )
    review.add_argument("--recording-id", required=True)
    review.add_argument("--limit", type=int, default=8, help="maximum windows, 1–32 (default 8)")
    review.add_argument("--cursor", help="next_cursor of the same recording at the same source version")
    review.set_defaults(handler=_voice_pilot, pilot_action="review-recording")

    revoke = actions.add_parser("revoke-consent", parents=[with_config],
                                help="publish a consent stop to the witness and apply it to the store")
    revoke.add_argument("--consent-id", required=True)
    revoke.add_argument("--confirm-consent", required=True, help="the same vrc_ id again")
    revoke.add_argument("--stop-id", required=True, help="vst_ id; reuse the same id to retry safely")
    revoke.set_defaults(handler=_voice_pilot, pilot_action="revoke-consent")

    purge = actions.add_parser("purge-references", parents=[with_config], allow_abbrev=False,
                               help="preview expired references by count; --apply permanently stops them")
    purge.add_argument("--include-ended", action="store_true",
                       help="also check terminal source intents and whole transcript erasures in the archive")
    purge.add_argument("--confirm-erased-intent", metavar="vri_ID",
                       help="with --include-ended, attest that this missing source intent was erased")
    purge.add_argument("--apply", action="store_true",
                       help="publish individual stops and remove affected encrypted references")
    purge.set_defaults(handler=_voice_pilot, pilot_action="purge-references")

    replay = actions.add_parser("replay", parents=[with_config],
                                help="apply every published stop the store lacks (after a restart or restore)")
    replay.set_defaults(handler=_voice_pilot, pilot_action="replay")


def _voice_pilot_new_id(args: argparse.Namespace) -> int:
    print(json.dumps({"id": VOICE_PILOT_ID_PREFIXES[args.kind] + os.urandom(16).hex()}))
    return 0


def _voice_pilot(args: argparse.Namespace) -> int:
    try:
        from agentch import voice_reference_pilot as pilot
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("cryptography"):
            raise
        print("voice-reference-pilot: the optional 'voice-references' extra is not installed", file=sys.stderr)
        return 2
    from agentch.voice_chunk_hint_span import ChunkHintInputError, ChunkHintSpan
    from agentch.voice_query_span import QuerySpan, QuerySpanInputError
    from agentch.voice_reference_eligibility import ReuseEligibilityInputError
    from agentch.voice_reference_revocation_witness import WitnessError
    from agentch.voice_reference_store import ReferenceStoreError

    deps = args.voice_pilot_dependencies or pilot.PilotDependencies()
    settings = Settings.from_env()
    try:
        config = pilot.load_pilot_config(args.config, settings)
        action = args.pilot_action
        if action == "init":
            result = pilot.initialize(config, settings, deps, create_key=args.create_key)
        elif action == "authorize-retention":
            expires_at = parse_aware_timestamp(args.expires_at)
            if expires_at is None:
                raise pilot.PilotRefused("input_invalid", "--expires-at must be ISO 8601 with a UTC offset")
            result = pilot.authorize_retention(
                config, settings, deps, consent_id=args.consent_id, person_id=args.person_id, intent_id=args.intent,
                confirm_intent_id=args.confirm_intent, expires_at_ms=to_ms(expires_at),
                purposes=frozenset(args.purpose), subject_consented=args.subject_consented,
            )
        elif action == "enroll":
            result = pilot.enroll(config, settings, deps, intent_id=args.intent, confirm_intent_id=args.confirm_intent,
                                  consent_id=args.consent_id, reference_id=args.reference_id)
        elif action == "candidate":
            query = QuerySpan(args.recording_id, args.label, args.start_cs, args.end_cs)
            result = pilot.candidate(config, settings, deps, query=query)
        elif action == "review-recording":
            result = pilot.review_recording(config, settings, deps, recording_id=args.recording_id,
                                            limit=args.limit, cursor=args.cursor)
        elif action == "chunk-hint-candidate":
            hint_query = ChunkHintSpan(args.recording_id, args.chunk_index, args.ordinal, args.start_cs, args.end_cs)
            result = pilot.chunk_hint_candidate(config, settings, deps, query=hint_query)
        elif action == "revoke-consent":
            result = pilot.revoke_consent(config, deps, consent_id=args.consent_id,
                                          confirm_consent_id=args.confirm_consent, stop_id=args.stop_id)
        elif action == "purge-references":
            result = pilot.purge_references(config, settings, deps, apply=args.apply, include_ended=args.include_ended,
                                            confirm_erased_intent=args.confirm_erased_intent)
        else:
            result = pilot.replay(config, deps)
    except (pilot.PilotRefused, QuerySpanInputError, ChunkHintInputError, ReuseEligibilityInputError, WitnessError,
            ReferenceStoreError) as exc:
        # Fixed messages by contract: no key, path, vector or name.
        print(f"voice-reference-pilot: {exc}", file=sys.stderr)
        return 2
    except (sqlite3.DatabaseError, OSError):
        # A published stop survives a failed store write. Never echo a database error or a private file path.
        print(f"voice-reference-pilot {args.pilot_action}: storage unavailable; verify storage and run 'replay' "
              "before retrying", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 1


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from agentch.api import create_app

    # Uvicorn's default access log includes the query string, including private search terms.
    uvicorn.run(create_app(Settings.from_env()), host=args.host, port=args.port, access_log=False)
    return 0


def _serve_feed(args: argparse.Namespace) -> int:
    import uvicorn

    from agentch.api.feed import create_feed_app, require_loopback_host

    host = require_loopback_host(args.host)
    uvicorn.run(create_feed_app(Settings.from_env()), host=host, port=args.port, access_log=False)
    return 0


def _receipt_report(
    client: httpx.Client, token: str, minutes: int, expected: int | None,
) -> dict[str, object] | None:
    """Project only counts and canonical window bounds. A failed check is never a zero count."""
    params = {"minutes": minutes}
    if expected is not None:
        params["expected"] = expected
    try:
        response = client.get(
            "/v1/intake/status", params=params, headers={"Authorization": f"Bearer {token}"},
            follow_redirects=False,
        )
        if response.status_code != 200:
            return None
        data = response.json()
        active = ("queued", "processing", "failed")
        counts = {key: data["counts"][key] for key in (*active, "transcribed")}
        older = {key: data["older"][key] for key in active}
        if not all(type(n) is int and n >= 0 for n in (*counts.values(), *older.values())):
            return None
        since = parse_aware_timestamp(data["since_exclusive"])
        through = parse_aware_timestamp(data["through"])
        if since is None or through is None or to_ms(through) - to_ms(since) != minutes * 60_000:
            return None
        received = sum(counts.values())
        missing = max(0, expected - received) if expected is not None else None
        if (data["source"], data["received"], data["expected"], data["missing"]) != (
            "auday", received, expected, missing,
        ):
            return None
        return {
            "source": "auday", "since_exclusive": iso_from_ms(to_ms(since)), "through": iso_from_ms(to_ms(through)),
            "received": received, "counts": counts, "older": older, "expected": expected, "missing": missing,
        }
    except (httpx.HTTPError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
        return None


@contextmanager
def _suppress_request_urls() -> Iterator[None]:
    """HTTPX logs full URLs with topic terms, cursors and source ids at INFO."""
    logger = logging.getLogger("httpx")
    previous = logger.level
    logger.setLevel(max(logging.WARNING, logger.getEffectiveLevel()))
    try:
        yield
    finally:
        logger.setLevel(previous)


def _sync_once(args: argparse.Namespace) -> int:
    read_token = os.environ.get("AGENTCH_READ_TOKEN", "").strip()
    feed_token = os.environ.get("AGENTCH_FEED_TOKEN", "").strip()
    if not read_token or not feed_token or read_token == feed_token:
        raise ConfigError("set distinct AGENTCH_FEED_TOKEN and AGENTCH_READ_TOKEN credentials")
    if not (1 <= args.api_port <= 65535 and 1 <= args.feed_port <= 65535 and args.feed_port != args.api_port):
        raise ConfigError("provide two distinct loopback ports")
    if not 1 <= args.minutes <= 1440 or (args.expected is not None and not 1 <= args.expected < 2**31):
        raise ConfigError("invalid receipt window or expected count")
    with _suppress_request_urls():
        return _poll_loopback(args, read_token, feed_token)


def _poll_loopback(args: argparse.Namespace, read_token: str, feed_token: str) -> int:
    from agentch.feed_reader import FeedReader, SyncError

    # A separate client per credential, with fixed loopback hosts even if API_URL or a proxy is set.
    preview_status: dict[str, int] | None = None
    summaries: dict[str, int] | None = None
    with (
        httpx.Client(base_url=f"http://127.0.0.1:{args.api_port}", trust_env=False, timeout=20) as api,
        httpx.Client(base_url=f"http://127.0.0.1:{args.feed_port}", trust_env=False, timeout=20) as feed,
    ):
        intake = _receipt_report(api, read_token, args.minutes, args.expected)
        reader = FeedReader(feed, feed_token, args.reader_dir)
        try:
            changes = reader.sync()
        except SyncError as exc:
            print(f"sync failed: {exc}", file=sys.stderr)
            changes = None
        history = args.reader_dir / "summaries"
        history_failed = False
        if changes is not None:
            from agentch.saved_briefs import SavedBriefs

            saved = SavedBriefs(history, api, read_token)
            try:
                if args.refresh_summaries:
                    summaries = saved.refresh(reader)
                else:
                    saved.maintain_history(reader, preview=args.preview_reminders)
            except SyncError as exc:
                history_failed = True
                phase = "summary refresh" if args.refresh_summaries else "reader history"
                print(f"{phase} failed: {exc}", file=sys.stderr)
        if args.preview_reminders and changes is not None and intake is not None and not history_failed:
            from agentch.reminder_preview import preview

            try:
                result = preview(api, read_token, reader, args.reader_dir / "preview",
                                 prepared_history=history, clock=utc_now)
                preview_status = {"recorded": result.recorded, "duplicates": result.duplicates}
            except SyncError as exc:
                print(f"reminder preview failed: {exc}", file=sys.stderr)
    if intake is None:
        print("intake status unavailable", file=sys.stderr)
    outcome = "sync_failed"
    if changes is not None:
        outcome = "new" if changes.added else "no_new"
    print(json.dumps({
        "sync": outcome,
        "added": len(changes.added) if changes else None,
        "updated": len(changes.updated) if changes else None,
        "removed": len(changes.removed) if changes else None,
        "rewound": changes.rewound if changes else None,
        "intake": intake,
        **({"history": "failed"} if history_failed and not args.refresh_summaries else {}),
        **({"preview": preview_status} if args.preview_reminders else {}),
        **({"summaries": summaries} if args.refresh_summaries else {}),
    }))
    ok = (intake is not None and changes is not None and not history_failed
          and (not args.preview_reminders or preview_status is not None)
          and (not args.refresh_summaries or summaries is not None))
    return 0 if ok else 1


def _feed_credential_create(args: argparse.Namespace) -> int:
    _, conn = _open_db()
    try:
        credential_id, token, baseline = create_feed_credential(conn, name=args.name, now_ms=to_ms(utc_now()))
    except FeedCredentialError as exc:
        print(f"feed-credential: {exc}", file=sys.stderr)
        return 1
    print(
        f"feed credential {credential_id} (starts after event {baseline}). "
        "Store this secret now; it is not shown again:",
        file=sys.stderr,
    )
    print(token)
    return 0


def _feed_credential_rotate(args: argparse.Namespace) -> int:
    _, conn = _open_db()
    try:
        credential_id, token, baseline = rotate_feed_credential(conn, args.credential_id, now_ms=to_ms(utc_now()))
    except FeedCredentialError as exc:
        print(f"feed-credential: {exc}", file=sys.stderr)
        return 1
    print(
        f"feed credential {credential_id} replaces {args.credential_id} (keeps activation after event {baseline}; "
        "the reader keeps its saved cursor). Store this secret now; it is not shown again:",
        file=sys.stderr,
    )
    print(token)
    return 0


def _feed_credential_list(args: argparse.Namespace) -> int:
    _, conn = _open_db()
    for row in list_feed_credentials(conn):
        state = f"revoked {iso_from_ms(row['revoked_at_ms'])}" if row["revoked_at_ms"] else "active"
        rotated = f"\trotated from {row['rotated_from_credential_id']}" if row["rotated_from_credential_id"] else ""
        print(f"{row['credential_id']}\t{row['name']}\tbaseline {row['baseline_seq']}\t{state}{rotated}")
    return 0


def _feed_credential_revoke(args: argparse.Namespace) -> int:
    _, conn = _open_db()
    if not revoke_feed_credential(conn, args.credential_id, to_ms(utc_now())):
        print(f"feed credential {args.credential_id} not found or already revoked", file=sys.stderr)
        return 1
    print(f"feed credential {args.credential_id} revoked")
    return 0


def _worker(args: argparse.Namespace) -> int:
    from agentch.runtime import build_worker

    worker = build_worker(Settings.from_env(), os.environ)
    try:
        if args.once:
            while worker.run_once():
                pass
            return 0
        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        worker.run_forever(stop)
        return 0
    finally:
        worker.close()


def _open_db() -> tuple[Settings, sqlite3.Connection]:
    settings = Settings.from_env()
    init_db(settings.db_path)
    return settings, connect(settings.db_path)


def _token_create(args: argparse.Namespace) -> int:
    _, conn = _open_db()
    token_id, token = create_token(conn, name=args.name, scope=args.scope, now_ms=to_ms(utc_now()))
    print(f"token id {token_id} ({args.scope}). Store this secret now; it is not shown again:", file=sys.stderr)
    print(token)
    return 0


def _token_list(args: argparse.Namespace) -> int:
    _, conn = _open_db()
    for row in list_tokens(conn):
        state = f"revoked {iso_from_ms(row['revoked_at_ms'])}" if row["revoked_at_ms"] else "active"
        print(f"{row['id']}\t{row['scope']}\t{row['name']}\t{state}")
    return 0


def _token_revoke(args: argparse.Namespace) -> int:
    _, conn = _open_db()
    if not revoke_token(conn, args.token_id, to_ms(utc_now())):
        print(f"token {args.token_id} not found or already revoked", file=sys.stderr)
        return 1
    print(f"token {args.token_id} revoked")
    return 0


def _purge(args: argparse.Namespace) -> int:
    settings, conn = _open_db()
    report = purge_expired_audio(conn, AudioStore(settings.audio_dir), to_ms(utc_now()))
    print(json.dumps(report.__dict__))
    return 0


def _retention(args: argparse.Namespace) -> int:
    from agentch.retention_daemon import RetentionScheduler, check_status, retention_interval_seconds

    # Keep the configured final component intact for the scheduler's symlink check.
    settings = Settings.from_env(resolve_data_dir=False)
    retention_interval_seconds(settings)  # ConfigError (exit 2) before touching anything
    if args.check:
        healthy, summary = check_status(settings, to_ms(utc_now()))
        print(json.dumps(summary, sort_keys=True))
        return 0 if healthy else 1
    log = logging.getLogger("agentch.retention_daemon")
    # No init_db/ensure_layout here: the API or worker initializes a fresh archive. Each cycle checks
    # the archive preconditions first; until they hold, the service keeps retrying with backoff
    # (touching nothing) and --once exits 1.
    scheduler = RetentionScheduler(settings)
    if settings.retention_mode != "dedicated":
        log.info("AGENTCH_RETENTION_MODE is not 'dedicated' here; overlapping worker purges are safe (idempotent)")
    if args.once:
        return 0 if scheduler.run_cycle().state == "ok" else 1
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    scheduler.run_forever(stop)
    return 0


def _recheck_due_dates(args: argparse.Namespace) -> int:
    settings, conn = _open_db()
    report = recheck_legacy_due_dates(conn, settings.tz)
    print(json.dumps(report.__dict__))
    return 0


def _ingest(args: argparse.Namespace) -> int:
    token = os.environ.get("AGENTCH_INGEST_TOKEN", "").strip()
    if not token:
        raise ConfigError("AGENTCH_INGEST_TOKEN must hold an ingest-scope token")
    api_url = os.environ.get("AGENTCH_API_URL", DEFAULT_API_URL).rstrip("/")
    form = {"source": "manual", "model": "agentch-manual-intake"}
    if args.recorded_at:
        form["recorded_at"] = args.recorded_at
    if args.recorded_end_at:
        form["recorded_end_at"] = args.recorded_end_at
    headers = {"Authorization": f"Bearer {token}"}
    if args.idempotency_key:
        headers["Idempotency-Key"] = args.idempotency_key
    with args.path.open("rb") as audio:
        response = httpx.post(
            f"{api_url}/v1/audio/transcriptions",
            data=form,
            files={"file": (args.path.name, audio, "application/octet-stream")},
            headers=headers,
            timeout=600.0,
        )
    print(response.status_code, response.text)
    return 0 if response.is_success else 1


def _import_auday(args: argparse.Namespace, transport: httpx.BaseTransport | None = None) -> int:
    token = os.environ.get("AGENTCH_INGEST_TOKEN", "").strip()
    if not token:
        raise ConfigError("AGENTCH_INGEST_TOKEN must hold an ingest-scope token")
    try:
        limits = ImportLimits(args.max_members, args.max_member_bytes, args.max_total_bytes)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    try:
        timestamps = load_timestamp_mapping(args.timestamps) if args.timestamps else {}
    except ImportAborted as exc:
        print(f"import-auday: {exc}", file=sys.stderr)
        return 2
    api_url = os.environ.get("AGENTCH_API_URL", DEFAULT_API_URL).rstrip("/")
    with httpx.Client(base_url=api_url, timeout=600.0, transport=transport) as client:
        report = import_auday_zip(args.zip_path, client, token, limits=limits, timestamps=timestamps)
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    return 0 if report.ok else 1


def _auday_metadata_preflight(args: argparse.Namespace) -> int:
    if args.max_bytes <= 0 or args.max_records <= 0:
        raise ConfigError("limits must be positive")
    try:
        report = preflight(load_projection(args.projection, args.max_bytes), args.max_records)
    except PreflightAborted as exc:
        print(f"auday-metadata-preflight: {exc}", file=sys.stderr)
        return 2
    document = report.as_dict()
    if args.counts_only:
        document.pop("verified")
        document.pop("conflicting_ids")
        document["rejected"] = [{"index": row["index"], "reason": row["reason"]}
                                for row in document["rejected"]]
    print(json.dumps(document, ensure_ascii=True, indent=2))
    return 0 if report.ok else 1


class _DryRun(Exception):
    pass


def _manifest_export(args: argparse.Namespace) -> int:
    _, conn = _open_db()
    with transaction(conn):  # one consistent snapshot
        document = export_manifest(conn)
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        json.dump(document, out, indent=2, sort_keys=True)
    print(json.dumps({"recordings": len(document["recordings"]), "segments": len(document["segments"])}))
    return 0


def _manifest_apply(args: argparse.Namespace) -> int:
    dry_run = not args.confirm_to_apply
    try:
        with args.input.open("rb") as f:
            raw = f.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ValueError("manifest too large")
        document = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"erasure-manifest: cannot read manifest: {type(exc).__name__}", file=sys.stderr)
        return 2
    _, conn = _open_db()
    try:
        with transaction(conn):
            report = apply_manifest(conn, document, now_ms=to_ms(utc_now()))
            if dry_run:
                raise _DryRun
    except _DryRun:
        print(json.dumps({"dry_run": True, "applied": False, **report}, indent=2))
        return 0
    except ManifestError as exc:
        print(json.dumps({"applied": False, "problems": exc.problems}, indent=2))
        return 1
    print(json.dumps({"dry_run": False, "applied": True, **report}, indent=2))
    return 0


def _ask(args: argparse.Namespace) -> int:
    from agentch.answers import format_answer, parse_question_line
    from agentch.mcp_server import McpServer

    token = os.environ.get("AGENTCH_READ_TOKEN", "").strip()
    if not token:
        raise ConfigError("AGENTCH_READ_TOKEN must hold a read-scope token")
    if not 1 <= args.api_port <= 65535:
        raise ConfigError("provide a valid loopback port")
    try:
        question = parse_question_line(sys.stdin.readline(4097))
    except (ValueError, RecursionError):
        raise ConfigError("enter one question or a JSON object on one line") from None
    try:
        with _suppress_request_urls(), httpx.Client(
            base_url=f"http://127.0.0.1:{args.api_port}", trust_env=False, timeout=20,
        ) as api:
            answer = McpServer(api, token, summary_dir=args.summary_dir).ask(question)
        result = json.dumps(answer, ensure_ascii=False) if args.json else format_answer(answer)
    except (httpx.HTTPError, ValueError):
        # A transport exception can contain a question, a source id or a local path.
        print("Could not verify this answer. Check the question, read access and local services.", file=sys.stderr)
        return 1
    print(result)
    return 0


def _mcp(args: argparse.Namespace) -> int:
    from agentch.mcp_server import McpServer

    token = os.environ.get("AGENTCH_READ_TOKEN", "").strip()
    if not token:
        raise ConfigError("AGENTCH_READ_TOKEN must hold a read-scope token")
    api_url = os.environ.get("AGENTCH_API_URL", DEFAULT_API_URL).rstrip("/")
    # stdout carries the protocol. Restore the caller's handlers even if the stream fails.
    root = logging.getLogger()
    previous = list(root.handlers)
    try:
        root.handlers[:] = [logging.StreamHandler(sys.stderr)]
        with _suppress_request_urls(), httpx.Client(base_url=api_url, timeout=30.0) as client:
            McpServer(client, token, summary_dir=args.summary_dir).serve(sys.stdin, sys.stdout)
    finally:
        root.handlers[:] = previous
    return 0
