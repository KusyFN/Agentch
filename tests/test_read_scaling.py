"""Bound the work of point reads as unrelated archive history grows.

Run with AGENTCH_READ_SCALE=1 and pytest -s for local TestClient timings.
"""

import os
import statistics
import time
from contextlib import closing

import pytest
from conftest import Harness
from test_daily_recall import recall
from test_personal_tasks import accept, mark, mine, record

from agentch import queries
from agentch.db import connect

BENCHMARK = os.environ.get("AGENTCH_READ_SCALE") == "1"


def _history(conn, count, rid, task_id):
    # The unrelated rows are old, completed recordings and previously dismissed tasks.
    with conn:
        conn.execute("BEGIN")
        conn.executemany(
            """INSERT INTO recordings (id, source, ingest_token_id, content_sha256, byte_size,
                       recorded_at_trusted, recorded_at_basis, occurred_at_ms, received_at_ms,
                       audio_expires_at_ms, duration_ms, status)
               SELECT ?, source, ingest_token_id, ?, byte_size, 1, recorded_at_basis, 0, 0,
                      audio_expires_at_ms, duration_ms, 'transcribed' FROM recordings WHERE id = ?""",
            ((f"other-{i}", f"{i:064x}", rid) for i in range(count)),
        )
        conn.executemany(
            """INSERT INTO task_candidates (recording_id, segment_id, text, kind, commitment,
                       owner_label, review_state, created_at_ms)
               SELECT recording_id, segment_id, text, kind, commitment, owner_label, 'dismissed',
                      created_at_ms FROM task_candidates WHERE id = ?""",
            ((task_id,) for _ in range(count)),
        )


def _work(conn, read):
    ticks = 0

    def tick():
        nonlocal ticks
        ticks += 1
        return 0

    conn.set_progress_handler(tick, 100)
    try:
        assert len(list(read())) == 1
    finally:
        conn.set_progress_handler(None, 0)
    return ticks


def _time_read(kind, read, count):
    read()
    times = []
    for _ in range(30):
        start = time.perf_counter()
        read()
        times.append((time.perf_counter() - start) * 1000)
    print(f"{kind}: history={count} median_ms={statistics.median(times):.2f} p95_ms={sorted(times)[28]:.2f}")


@pytest.mark.parametrize("kind", ["task", "recording"])
def test_point_reads_do_not_scan_unrelated_history(harness: Harness, kind: str) -> None:
    rid = record(harness, "私が明日までに送ります。")
    mark(harness, rid)
    task_id = mine(harness)["needs_review"][0]["task_id"]
    accept(harness, task_id)

    with closing(connect(harness.settings.db_path)) as conn:
        start = conn.execute("SELECT occurred_at_ms FROM recordings WHERE id = ?", (rid,)).fetchone()[0]

        def query():
            if kind == "task":
                return queries.personal_tasks(conn, after_id=0, task_id=task_id, limit=2)
            return queries.day_sources(conn, start, start + 86_400_000, rid)

        def check_endpoint():
            if kind == "task":
                task, = mine(harness, task_id=task_id)["confirmed"]
                assert task["task_id"] == task_id
            else:
                results = recall(harness, day="今日", recording_id=rid)["results"]
                assert results and all(row["citation"]["recording_id"] == rid for row in results)

        baseline = _work(conn, query)
        count = 20_000 if BENCHMARK else 5000
        _history(conn, count, rid, task_id)
        grown = _work(conn, query)
        if BENCHMARK:
            print(f"{kind}: progress_callbacks={baseline}->{grown}")
            _time_read(kind, check_endpoint, count)
        else:
            check_endpoint()
        # Allow differences between SQLite planners without relying on runner speed.
        assert grown <= baseline + 50
