"""FastAPI application factory. There is intentionally no web UI and no audio playback route."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Mapping

from fastapi import FastAPI

from agentch import __version__
from agentch.auday_async import AsyncRuntime, TokenBucket, install_log_redaction, load_result_keys
from agentch.auday_sync import SyncWaiter
from agentch.api import admin, auday_async, ingest, read, voice_reference_intents
from agentch.api.upload_limit import UploadSizeLimitMiddleware
from agentch.config import Settings
from agentch.db import init_db
from agentch.storage import AudioStore
from agentch.timeutil import Clock, utc_now


def create_app(settings: Settings, *, clock: Clock = utc_now, env: Mapping[str, str] | None = None) -> FastAPI:
    """``env`` is read only when the native Auday async mode is enabled (its result-token key)."""
    # Load the secret first, so a missing or malformed key stops the process before anything is created.
    async_runtime = None
    if settings.auday_async_enabled:
        async_runtime = AsyncRuntime(
            keys=load_result_keys(os.environ if env is None else env),
            wait_slots=threading.BoundedSemaphore(settings.auday_async_max_concurrent_waits),
            limiter=TokenBucket(settings.auday_async_requests_per_second, time.monotonic),
            sleep=time.sleep,
            monotonic=time.monotonic,
        )
        install_log_redaction()

    init_db(settings.db_path)
    store = AudioStore(settings.audio_dir)
    store.ensure_layout()

    app = FastAPI(title="Agentch", version=__version__, docs_url=None, redoc_url=None)
    app.state.settings = settings
    app.state.store = store
    app.state.clock = clock
    # Bounded synchronous Auday waits; sleep/monotonic are replaceable by tests only.
    app.state.auday_sync = SyncWaiter(
        slots=threading.BoundedSemaphore(settings.auday_sync_max_concurrent),
        sleep=time.sleep,
        monotonic=time.monotonic,
    )
    # None unless the native async mode is enabled; its routes then answer 404 like an unknown task.
    app.state.auday_async = async_runtime
    app.add_middleware(UploadSizeLimitMiddleware)
    app.include_router(ingest.router)
    app.include_router(auday_async.router)
    app.include_router(read.router)
    app.include_router(admin.router)
    app.include_router(voice_reference_intents.router)

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app
