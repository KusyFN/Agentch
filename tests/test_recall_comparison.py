"""A reproducible, synthetic request comparison. Timing has no pass/fail threshold."""

import os
from statistics import median, quantiles
from time import perf_counter

from conftest import Harness, standard_wav, texts_script

from agentch.providers import FakeTranscriptionProvider

DAY = "2026-12-01"
RECORDINGS = [
    ["ソラマートに牛乳を買いに行く。", "駅は北口。"],
    ["牛乳を買ったよ。", "領収書は机に置いた。"],
    ["予算を相談した。", "次の会議は金曜日。"],
    ["公園で散歩した。", "夕飯はカレー。"],
]
# Required source texts per question. Additional context is allowed, never a different day.
REQUIRED = {
    "今日何をした？": {text for pair in RECORDINGS for text in pair},
    "買いに行く": {RECORDINGS[0][0], RECORDINGS[1][0]},
    "ソラマード": {RECORDINGS[0][0]},
}


class Calls:
    def __init__(self, harness: Harness) -> None:
        self.harness = harness
        self._get = harness.client.get
        self.reset()

    def reset(self) -> None:
        self.reads = 0
        self.searches = 0

    def tracked_get(self, path: str, **kwargs):
        params = kwargs.get("params", {})
        self.reads += 1
        if path == "/v1/search" or (path == "/v1/recall" and "known_version" not in params):
            self.searches += 1
        return self._get(path, **kwargs)

    def read(self, path: str, **params) -> dict:
        response = self.harness.get(path, **params)
        assert response.status_code == 200
        return response.json()

    def old_plan(self, question: str) -> list[str]:
        bounds = {"from_date": DAY, "to_date": DAY}
        if question == "今日何をした？":
            recordings = self.read("/v1/recordings", **bounds)["recordings"]
            return [s["text"] for r in recordings
                    for s in self.read(f"/v1/recordings/{r['recording_id']}/segments")["segments"]]
        hits = self.read("/v1/search", q=question, **bounds)["results"]
        quotes = [hit["snippet"] for hit in hits]
        for hit in hits:
            c = hit["citation"]
            context = self.read(f"/v1/recordings/{c['recording_id']}/segments/{c['segment_id']}")["context"]
            quotes.extend(s["text"] for s in context["before"] + context["after"])
        return quotes

    def new_plan(self, question: str, saved: dict | None) -> list[str]:
        if question == "今日何をした？":
            if saved is not None:
                check = self.read("/v1/recall", day="今日", known_version=saved["version"])
                assert check["unchanged"] and check["version"] == saved["version"]
                response = saved
            else:
                response = self.read("/v1/recall", day="今日")
        else:
            response = self.read("/v1/recall", day="今日", q=question)
        assert not response["next_offset"]
        return [s["snippet"] for s in response["results"]]


def test_synthetic_request_comparison(harness: Harness, monkeypatch) -> None:
    texts = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    for hour, pair in enumerate(RECORDINGS, start=7):
        rid = harness.upload_ok(standard_wav(730 + hour), recorded_at=f"{DAY}T{hour:02}:00:00+09:00")
        texts[rid] = pair
    for seed, clock in [(750, None), (751, "2026-11-30T07:00:00+09:00")]:
        rid = harness.upload_ok(standard_wav(seed), recorded_at=clock)
        texts[rid] = ["対象外の買いに行く発言", "対象外のソラマード"]
    harness.drain(worker)

    mode = os.environ.get("AGENTCH_RECALL_BENCHMARK")
    plans = ["legacy"] if mode == "legacy" else ["legacy", "daily", "validated", "memory", "answer"]
    calls = Calls(harness)
    monkeypatch.setattr(harness.client, "get", calls.tracked_get)
    for plan in plans:
        saved = calls.read("/v1/recall") if plan == "validated" else None
        if plan == "memory":
            # Keep the legacy-only comparison runnable on an unmodified pre-recall checkout.
            from agentch.daily_memory import DailyMemory

            reader = DailyMemory()
            reader.recall(lambda p: calls.read("/v1/recall", **p), {})
        if plan == "answer":
            from agentch.mcp_server import McpServer

            server = McpServer(harness.client, harness.tokens["read"])
            server.ask({"question": "今日何をした？"})
        durations = []
        for _ in range(31 if mode else 1):
            calls.reset()
            misses = 0
            start = perf_counter()
            for question, required in REQUIRED.items():
                if plan == "answer":
                    params = ({"question": question} if question == "今日何をした？" else
                              {"question": "あの会話で誰が何を言った？", "topic": question, "day": DAY})
                    answer = server.ask(params)
                    assert answer["retrieval"] == "saved" and "対象外" not in answer["answer"]
                    assert all(s["recorded_at"] and s["ref"] and s["spoken_within"] for s in answer["sources"])
                    quotes = [text for text in required if text in answer["answer"]]
                elif plan == "memory":
                    params = {} if question == "今日何をした？" else {"q": question}
                    response = reader.recall(lambda p: calls.read("/v1/recall", **p), params)
                    assert response["retrieval"] == "saved"
                    quotes = [s["snippet"] for s in response["results"]]
                elif plan == "legacy":
                    quotes = calls.old_plan(question)
                else:
                    quotes = calls.new_plan(question, saved)
                assert all("対象外" not in q for q in quotes)
                misses += len(required.difference(quotes))
            durations.append((perf_counter() - start) * 1000)
            assert misses == (2 if plan == "legacy" else 0)
            assert calls.reads == (8 if plan == "legacy" else 3)
            assert calls.searches == {"legacy": 2, "daily": 3, "validated": 2, "memory": 0, "answer": 0}[plan]
        if mode:
            samples = durations[1:]  # discard one warm-up round
            print(f"{plan}: reads={calls.reads} searches={calls.searches} misses={misses}/11 "
                  f"median_ms={median(samples):.2f} p95_ms={quantiles(samples, n=20, method='inclusive')[18]:.2f}")
