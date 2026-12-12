"""FastAPI application factory. There is intentionally no web UI and no audio playback route."""

from __future__ import annotations

import threading
import time

from fastapi import FastAPI

from agentch import __version__
from agentch.auday_sync import SyncWaiter
from agentch.api import admin, ingest, read
from agentch.api.upload_limit import UploadSizeLimitMiddleware
from agentch.config import Settings
from agentch.db import init_db
from agentch.storage import AudioStore
from agentch.timeutil import Clock, utc_now


def create_app(settings: Settings, *, clock: Clock = utc_now) -> FastAPI:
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
    app.add_middleware(UploadSizeLimitMiddleware)
    app.include_router(ingest.router)
    app.include_router(read.router)
    app.include_router(admin.router)

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app
