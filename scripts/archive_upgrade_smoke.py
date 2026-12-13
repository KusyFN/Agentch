"""Two-phase archive upgrade smoke: an archive written by an OLD Agentch build must keep working under a NEW one.

Each phase is a separate process (in CI: a separate offline container built from that version's own
Dockerfile) that imports whichever ``agentch`` package is installed. The same file therefore drives both
versions and may only use APIs present in both (the oldest pinned one is schema 15, commit 599c7c0):
``create_app`` behind a FastAPI ``TestClient``, ``create_token`` and the real ``Worker`` with the production
ffmpeg decode/streaming path. Only the transcription provider is replaced: a scripted
``FakeTranscriptionProvider``, so no network, key or real inference is involved.

``seed`` (old build) writes the archive:
  * A: native Auday async upload with a trusted ``recorded_at``, two speech chunks, transcribed.
  * B: native Auday async upload without ``recorded_at`` (unknown time), transcribed.
  * C: native Auday async upload with a trusted ``recorded_at``, two speech chunks, left queued.
  It records the receipts, statuses, results, recording views, segments, jobs and searches it observed,
  plus a SHA-256 manifest of the archive, in a state file kept OUTSIDE the archive.

``upgrade`` (new build) never writes to the old archive (CI mounts it read-only). It checks the manifest,
copies the archive, opens the copy with the new build (which migrates it) and checks that:
  * every field the old build returned is unchanged (new fields may be added), before any worker runs;
  * resending A, B and C returns the identical receipt and creates or touches no job;
  * the new worker processes only C, calling the provider exactly once per chunk, then is idle;
  * C becomes completed, dated and cited in a date-filtered search; B stays undated (unknown time);
  * after a restart (fresh app, client, connections and worker in this process) nothing is reprocessed;
  * the old archive still matches the manifest and still reports the old schema version (rollback copy).

The last stdout line is a JSON summary with ``"result": "pass"``. Any failed check raises and exits non-zero.
The state file holds throwaway test tokens for this run only; it must not be committed or uploaded.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sqlite3
import sys
import wave
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from agentch.api import create_app
from agentch.auday_async import KEY_FILE_ENV
from agentch.audio import FfmpegDecoder, max_samples_for_duration
from agentch.auth import create_token
from agentch.config import Settings
from agentch.db import SCHEMA_VERSION, connect, init_db
from agentch.providers import ChunkContext, FakeTranscriptionProvider, TranscriptionResult, TranscriptSegment
from agentch.storage import AudioStore
from agentch.streaming_chunks import FfmpegBlockSource
from agentch.timeutil import to_ms
from agentch.worker import Worker

INTAKE = "/v1/audio/transcriptions"
JOBS = "/v1/audio/transcriptions/jobs"
SEARCH_TERM = "upgradeprobe"
TIMEZONE = "Asia/Tokyo"
JST = timezone(timedelta(hours=9))
RECORDING_DATE = "2026-12-01"  # in TIMEZONE
# Fixed clocks keep retention, task expiry and dates deterministic; the upgrade happens one hour later.
SEED_NOW = datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc)  # 12:00 in Tokyo
UPGRADE_NOW = SEED_NOW + timedelta(hours=1)
SAMPLE_RATE = 16_000
# 9 s: two 1 s tone bursts split by 3 s of near silence, i.e. two VAD chunks (min_silence_ms is 1.5 s).
TWO_CHUNK_LAYOUT = [(2000, 0.0), (1000, 0.3), (3000, 0.0), (1000, 0.3), (2000, 0.0)]
# label -> (recorded_at or None for unknown time, noise seed for distinct bytes, transcribed by the old build)
RECORDINGS: dict[str, tuple[datetime | None, int, bool]] = {
    "A": (datetime(2026, 12, 1, 10, 0, tzinfo=JST), 1501, True),
    "B": (None, 1502, True),
    "C": (datetime(2026, 12, 1, 11, 0, tzinfo=JST), 1503, False),
}
SCOPES_USED = ("ingest", "read", "admin")


class SmokeFailure(AssertionError):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)


# --- inputs ----------------------------------------------------------------------------------------


def wav_for(label: str) -> bytes:
    rng = np.random.default_rng(RECORDINGS[label][1])
    pieces = []
    for duration_ms, amplitude in TWO_CHUNK_LAYOUT:
        t = np.arange(SAMPLE_RATE * duration_ms // 1000) / SAMPLE_RATE
        pieces.append(amplitude * np.sin(2 * np.pi * 220 * t) + rng.normal(0.0, 0.0003, t.size))
    samples = np.clip(np.round(np.concatenate(pieces) * 32767), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(samples.tobytes())
    return buffer.getvalue()


def planted_text(label: str, chunk_index: int) -> str:
    return f"{SEARCH_TERM} {label} chunk {chunk_index}"


class ScriptedText:
    """Provider script: planted text per (recording label, chunk). Unknown recordings fail loudly."""

    def __init__(self, labels_by_recording: dict[str, str]) -> None:
        self.labels_by_recording = labels_by_recording

    def __call__(self, context: ChunkContext) -> TranscriptionResult:
        text = planted_text(self.labels_by_recording[context.recording_id], context.chunk_index)
        return TranscriptionResult(segments=(TranscriptSegment(0, context.duration_ms, text),))


# --- archive helpers -------------------------------------------------------------------------------


def archive_manifest(archive: Path) -> dict[str, str]:
    """SHA-256 of every file below the archive, keyed by relative path."""
    return {
        str(path.relative_to(archive)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(archive.rglob("*")) if path.is_file()
    }


def checkpoint_wal(db_path: Path) -> None:
    """Folds the WAL into the database file, so the archive is complete without its -wal file. Required before
    the old archive is read with immutable=1, which ignores any WAL content."""
    conn = connect(db_path)
    try:
        busy, _, _ = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    finally:
        conn.close()
    check(busy == 0, "WAL checkpoint was blocked by another connection")
    wal = db_path.with_name(db_path.name + "-wal")
    check(not wal.exists() or wal.stat().st_size == 0, "WAL still holds frames after the checkpoint")


def frozen_schema_version(archive: Path) -> int:
    """schema_meta of a checkpointed archive on a read-only mount: immutable open, writes no -shm or -wal."""
    uri = f"{settings_for(archive).db_path.absolute().as_uri()}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    try:
        return conn.execute("SELECT version FROM schema_meta").fetchone()[0]
    finally:
        conn.close()


def live_schema_version(archive: Path) -> int:
    """schema_meta of an archive that a running app may hold open (sees WAL content)."""
    conn = connect(settings_for(archive).db_path)
    try:
        return conn.execute("SELECT version FROM schema_meta").fetchone()[0]
    finally:
        conn.close()


def settings_for(archive: Path) -> Settings:
    # The status/result rate limit is raised to its ceiling: this run reads several tasks within a second,
    # and the default 10/s would answer 429 by design, which is not what this smoke is about.
    return Settings(data_dir=archive, transcription_provider="fake", timezone=TIMEZONE,
                    auday_async_enabled=True, auday_async_requests_per_second=100.0)


def production_worker(settings: Settings, provider: FakeTranscriptionProvider, now: datetime) -> Worker:
    """The worker as agentch.runtime.build_worker composes it (ffmpeg decode + streaming chunks), with the
    scripted provider in place of the configured one and a fixed clock."""
    store = AudioStore(settings.audio_dir)
    store.ensure_layout()
    decoder = FfmpegDecoder(settings.ffmpeg_path, settings.ffmpeg_timeout_seconds,
                            settings.max_audio_duration_seconds)
    return Worker(
        settings=settings, store=store, decoder=decoder, provider=provider, clock=lambda: now,
        block_source=FfmpegBlockSource(
            decoder,
            max_samples=max_samples_for_duration(settings.max_audio_duration_seconds),
            idle_timeout_seconds=settings.ffmpeg_idle_timeout_seconds,
            absolute_timeout_seconds=settings.ffmpeg_timeout_seconds,
        ),
    )


def drain(worker: Worker) -> int:
    processed = 0
    while worker.run_once():
        processed += 1
        check(processed <= len(RECORDINGS), "worker did not settle")
    return processed


def calls_by_chunk(provider: FakeTranscriptionProvider, labels_by_recording: dict[str, str]) -> Counter[str]:
    return Counter(f"{labels_by_recording[c.recording_id]}:{c.chunk_index}" for c in provider.calls)


def assert_preserved(old: Any, new: Any, where: str) -> None:
    """Every value the old build returned is unchanged in the new answer; new dict keys may be added."""
    if isinstance(old, dict):
        check(isinstance(new, dict), f"{where}: object became {type(new).__name__}")
        for key, value in old.items():
            check(key in new, f"{where}: field {key!r} disappeared")
            assert_preserved(value, new[key], f"{where}.{key}")
    elif isinstance(old, list):
        check(isinstance(new, list) and len(new) == len(old), f"{where}: list changed length or type")
        for index, (old_item, new_item) in enumerate(zip(old, new)):
            assert_preserved(old_item, new_item, f"{where}[{index}]")
    else:
        check(old == new, f"{where}: {old!r} became {new!r}")


# --- HTTP session ----------------------------------------------------------------------------------


class Session:
    def __init__(self, client: TestClient, tokens: dict[str, str]) -> None:
        self.client = client
        self.tokens = tokens

    def auth(self, scope: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.tokens[scope]}"}

    def get(self, path: str, scope: str = "read", **params: Any) -> Any:
        response = self.client.get(path, headers=self.auth(scope), params=params)
        check(response.status_code == 200, f"GET {path}: HTTP {response.status_code}")
        return response.json()

    def upload(self, label: str) -> dict[str, Any]:
        recorded_at = RECORDINGS[label][0]
        form = {"model": "whisper-1", "response_format": "verbose_json", "source": "auday"}
        if recorded_at is not None:
            form["recorded_at"] = recorded_at.isoformat()
        response = self.client.post(
            INTAKE, headers={**self.auth("ingest"), "X-Auday-Async": "1"}, data=form,
            files={"file": (f"auday-{label}.wav", wav_for(label), "audio/wav")},
        )
        check(response.status_code == 202, f"upload {label}: HTTP {response.status_code} {response.text[:200]}")
        return response.json()

    def status(self, receipt: dict[str, Any]) -> dict[str, Any]:
        response = self.client.post(f"{JOBS}/{receipt['task_id']}/status")  # no wait: answers at once
        check(response.status_code == 200, f"status: HTTP {response.status_code}")
        return response.json()

    def result(self, receipt: dict[str, Any]) -> dict[str, Any]:
        headers = {**self.auth("ingest"), "X-Auday-Result-Token": receipt["result_token"]}
        response = self.client.get(f"{JOBS}/{receipt['task_id']}/result", headers=headers)
        check(response.status_code == 200, f"result: HTTP {response.status_code}")
        return response.json()

    def jobs(self) -> list[dict[str, Any]]:
        return sorted(self.get("/v1/admin/jobs", scope="admin", limit=200)["jobs"], key=lambda j: j["job_id"])

    def search(self, dated: bool) -> list[dict[str, Any]]:
        window = {"from_date": RECORDING_DATE, "to_date": RECORDING_DATE} if dated else {}
        body = self.get("/v1/search", q=SEARCH_TERM, limit=100, **window)
        check(body["next_offset"] is None, "search unexpectedly paginated")
        return body["results"]

    def observe(self, receipts: dict[str, dict[str, Any]], recording_ids: dict[str, str]) -> dict[str, Any]:
        """Everything a client can read about the seeded recordings (no result for a non-terminal task)."""
        statuses = {label: self.status(receipt) for label, receipt in receipts.items()}
        completed = [label for label, status in statuses.items() if status["state"] == "completed"]
        return {
            "statuses": statuses,
            "results": {label: self.result(receipts[label]) for label in completed},
            "recordings": {label: self.get(f"/v1/recordings/{rid}") for label, rid in recording_ids.items()},
            "segments": {label: self.get(f"/v1/recordings/{rid}/segments") for label, rid in recording_ids.items()},
            "jobs": self.jobs(),
            "search_dated": self.search(dated=True),
            "search_all": self.search(dated=False),
        }


@contextmanager
def open_session(settings: Settings, key_file: Path, now: datetime, tokens: dict[str, str]) -> Iterator[Session]:
    app = create_app(settings, clock=lambda: now, env={KEY_FILE_ENV: str(key_file)})
    with TestClient(app) as client:
        yield Session(client, tokens)


def find_recording_ids(session: Session, expected_labels: list[str]) -> dict[str, str]:
    """Async receipts carry no recording id; match by trusted source start (B is the one without)."""
    listed = session.get("/v1/recordings", limit=100)["recordings"]
    check(len(listed) == len(expected_labels), f"expected {len(expected_labels)} recordings, found {len(listed)}")
    by_start = {r["recording_time"]["source_start"]: r["recording_id"] for r in listed}
    ids = {}
    for label in expected_labels:
        recorded_at = RECORDINGS[label][0]
        key = None if recorded_at is None else f"{recorded_at.astimezone(timezone.utc):%Y-%m-%dT%H:%M:%S}.000Z"
        check(key in by_start, f"recording {label} not found by its source start")
        ids[label] = by_start[key]
    return ids


# --- phases ----------------------------------------------------------------------------------------


def seed(archive: Path, state_file: Path, key_file: Path, expect_schema: int) -> dict[str, Any]:
    check(SCHEMA_VERSION == expect_schema, f"installed build has schema {SCHEMA_VERSION}, expected {expect_schema}")
    check(not archive.exists() or not any(archive.iterdir()), "seed needs an empty archive directory")
    settings = settings_for(archive)
    init_db(settings.db_path)
    conn = connect(settings.db_path)
    try:  # issued like `agentch token create`; plaintexts exist only in the state file of this run
        tokens = {scope: create_token(conn, name=f"upgrade-smoke-{scope}", scope=scope, now_ms=to_ms(SEED_NOW))[1]
                  for scope in SCOPES_USED}
    finally:
        conn.close()

    with open_session(settings, key_file, SEED_NOW, tokens) as session:
        transcribed = [label for label, (_, _, old_build_transcribes) in RECORDINGS.items() if old_build_transcribes]
        receipts = {label: session.upload(label) for label in transcribed}
        recording_ids = find_recording_ids(session, transcribed)
        labels = {rid: label for label, rid in recording_ids.items()}
        provider = FakeTranscriptionProvider(script=ScriptedText(labels))
        worker = production_worker(settings, provider, SEED_NOW)
        try:
            check(drain(worker) == len(transcribed), "old worker did not process each transcribed upload once")
        finally:
            worker.close()
        check(calls_by_chunk(provider, labels) == Counter({"A:0": 1, "A:1": 1, "B:0": 1, "B:1": 1}),
              f"old worker provider calls: {sorted(calls_by_chunk(provider, labels).items())}")
        # C arrives after the worker went away, so the archive is handed over with a queued job.
        receipts["C"] = session.upload("C")
        recording_ids = find_recording_ids(session, list(RECORDINGS))

        observed = session.observe(receipts, recording_ids)
        states = {label: s["state"] for label, s in observed["statuses"].items()}
        check(states == {"A": "completed", "B": "completed", "C": "queued"}, f"seed states {states}")
        dated_recordings = {r["citation"]["recording_id"] for r in observed["search_dated"]}
        check(dated_recordings == {recording_ids["A"]}, "dated search must hold only A before the upgrade")
        undated = [r for r in observed["search_all"] if r["citation"]["recording_id"] == recording_ids["B"]]
        check(len(undated) == 2 and all(r["spoken_at"] is None and r["time_basis"] == "unknown" for r in undated),
              "B must be searchable without a date and without spoken_at")
        for label in RECORDINGS:
            check(session.upload(label) == receipts[label], f"old build: resend of {label} changed the receipt")
        check(session.jobs() == observed["jobs"], "old build: a resend created or touched a job")

    checkpoint_wal(settings.db_path)
    state = {
        "old_schema": SCHEMA_VERSION, "tokens": tokens, "receipts": receipts, "recording_ids": recording_ids,
        "observed": observed, "manifest": archive_manifest(archive),
    }
    state_file.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
    return {"phase": "seed", "schema": SCHEMA_VERSION, "states": states, "archive_files": len(state["manifest"])}


def upgrade(old_archive: Path, state_file: Path, key_file: Path, work: Path,
            expect_old_schema: int, expect_new_schema: int) -> dict[str, Any]:
    check(SCHEMA_VERSION == expect_new_schema,
          f"installed build has schema {SCHEMA_VERSION}, expected {expect_new_schema}")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    check(state["old_schema"] == expect_old_schema, f"state was seeded by schema {state['old_schema']}")
    check(archive_manifest(old_archive) == state["manifest"], "old archive differs from the seed manifest")
    check(frozen_schema_version(old_archive) == expect_old_schema, "old archive does not report the old schema")
    tokens, receipts, ids = state["tokens"], state["receipts"], state["recording_ids"]
    labels = {rid: label for label, rid in ids.items()}
    before = state["observed"]

    archive = work / "upgraded"
    check(not archive.exists(), "upgrade work directory already holds an archive")
    shutil.copytree(old_archive, archive)
    settings = settings_for(archive)

    with open_session(settings, key_file, UPGRADE_NOW, tokens) as session:
        check(live_schema_version(archive) == expect_new_schema, "copy was not migrated to the new schema")
        assert_preserved(before, session.observe(receipts, ids), "after upgrade")
        for label in RECORDINGS:
            check(session.upload(label) == receipts[label], f"resend of {label} after upgrade changed the receipt")
        assert_preserved(before["jobs"], session.jobs(), "jobs after resends")

        provider = FakeTranscriptionProvider(script=ScriptedText(labels))
        worker = production_worker(settings, provider, UPGRADE_NOW)
        try:
            processed = drain(worker)  # stops at the first run_once() that finds no job: the worker is idle
        finally:
            worker.close()
        calls = calls_by_chunk(provider, labels)
        check(processed == 1, f"new worker processed {processed} jobs, expected only C")
        check(calls == Counter({"C:0": 1, "C:1": 1}), f"new worker provider calls: {sorted(calls.items())}")

        after = session.observe(receipts, ids)
        check(after["statuses"]["C"]["state"] == "completed", f"C after processing: {after['statuses']['C']}")
        check(sorted(j["recording_id"] for j in after["jobs"]) == sorted(ids.values()), "not one job per recording")
        check({(j["status"], j["attempts"]) for j in after["jobs"]} == {("succeeded", 1)},
              "a job was retried or failed")
        check([s["text"] for s in after["results"]["C"]["segments"]] == [planted_text("C", 0), planted_text("C", 1)],
              "C result does not hold one segment per chunk")
        for key in ("results", "recordings", "segments", "statuses"):
            for label in ("A", "B"):
                assert_preserved(before[key][label], after[key][label], f"{key}.{label} after processing C")
        check_dated_search(before, after, ids)
        processed_view = after

    # Restart: fresh app, client, connections and worker on the same upgraded copy.
    with open_session(settings, key_file, UPGRADE_NOW + timedelta(minutes=5), tokens) as session:
        provider = FakeTranscriptionProvider(script=ScriptedText(labels))
        worker = production_worker(settings, provider, UPGRADE_NOW + timedelta(minutes=5))
        try:
            check(not worker.run_once(), "restarted worker found work")
        finally:
            worker.close()
        check(not provider.calls, "restart called the provider")
        for label in RECORDINGS:
            check(session.upload(label) == receipts[label], f"resend of {label} after restart changed the receipt")
        assert_preserved(processed_view, session.observe(receipts, ids), "after restart")

    check(live_schema_version(archive) == expect_new_schema, "upgraded copy changed schema after restart")
    check(archive_manifest(old_archive) == state["manifest"], "old archive changed during the upgrade")
    check(frozen_schema_version(old_archive) == expect_old_schema, "old archive no longer reports the old schema")
    return {"phase": "upgrade", "old_schema": expect_old_schema, "new_schema": SCHEMA_VERSION,
            "provider_calls": dict(sorted(calls.items())), "old_archive_unchanged": True}


def check_dated_search(before: dict[str, Any], after: dict[str, Any], ids: dict[str, str]) -> None:
    """C joins the dated search once per chunk, dated and cited; old hits are unchanged; B stays undated."""
    old_dated = before["search_dated"]
    c_hits = [r for r in after["search_dated"] if r["citation"]["recording_id"] == ids["C"]]
    assert_preserved(old_dated, [r for r in after["search_dated"] if r["citation"]["recording_id"] != ids["C"]],
                     "dated search (old hits)")
    check(sorted(r["snippet"] for r in c_hits) == [planted_text("C", 0), planted_text("C", 1)],
          "C is not in the dated search exactly once per chunk")
    recorded_at = RECORDINGS["C"][0]
    check(recorded_at is not None, "C must have a trusted recording time")
    for hit in c_hits:
        citation = hit["citation"]
        check(citation["ref"] == (f"agentch:{ids['C']}/segments/{citation['segment_id']}"
                                  f"@{citation['start_ms']}-{citation['end_ms']}ms"), f"C citation {citation}")
        check(hit["time_basis"] == "device_recorded_at", f"C time basis {hit['time_basis']}")
        spoken_at = datetime.fromisoformat(hit["spoken_at"].replace("Z", "+00:00"))
        check(recorded_at <= spoken_at < recorded_at + timedelta(seconds=9), f"C spoken_at {spoken_at}")
        check(spoken_at.astimezone(JST).date().isoformat() == RECORDING_DATE, f"C date {spoken_at}")
    undated = [r for r in after["search_all"] if r["citation"]["recording_id"] == ids["B"]]
    old_undated = [r for r in before["search_all"] if r["citation"]["recording_id"] == ids["B"]]
    assert_preserved(old_undated, undated, "undated search (B)")
    check(not any(r["citation"]["recording_id"] == ids["B"] for r in after["search_dated"]), "B leaked into a date")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="phase", required=True)
    seed_cmd = sub.add_parser("seed", help="write the archive with the installed (old) build")
    seed_cmd.add_argument("--archive", type=Path, required=True)
    seed_cmd.add_argument("--expect-schema", type=int, required=True)
    upgrade_cmd = sub.add_parser("upgrade", help="upgrade a copy with the installed (new) build")
    upgrade_cmd.add_argument("--old-archive", type=Path, required=True)
    upgrade_cmd.add_argument("--work", type=Path, required=True)
    upgrade_cmd.add_argument("--expect-old-schema", type=int, required=True)
    upgrade_cmd.add_argument("--expect-new-schema", type=int, required=True)
    for cmd in (seed_cmd, upgrade_cmd):
        cmd.add_argument("--state", type=Path, required=True, help="state file outside the archive")
        cmd.add_argument("--key-file", type=Path, required=True, help="throwaway Auday result-token key file")
    args = parser.parse_args(argv)
    if args.phase == "seed":
        summary = seed(args.archive, args.state, args.key_file, args.expect_schema)
    else:
        summary = upgrade(args.old_archive, args.state, args.key_file, args.work,
                          args.expect_old_schema, args.expect_new_schema)
    print(json.dumps({"result": "pass", **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
