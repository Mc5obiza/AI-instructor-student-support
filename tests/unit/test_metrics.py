from __future__ import annotations

from types import SimpleNamespace
from typing import AsyncIterator

import pytest

from backend.observability import metrics

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("endpoint", "generation_type"),
    [
        ("/quizz/", "quiz"),
        ("/flashcard/", "flashcard"),
        ("/health", None),
    ],
)
@pytest.mark.asyncio
async def test_middleware_records_generation_request_count_and_duration(
    endpoint: str,
    generation_type: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingMetric:
        def __init__(self) -> None:
            self.label_values: list[dict[str, str]] = []
            self.increments = 0
            self.durations: list[float] = []

        def labels(self, *args: str, **labels: str) -> "RecordingMetric":
            self.label_values.append(labels)
            return self

        def inc(self) -> None:
            self.increments += 1

        def dec(self) -> None:
            self.increments -= 1

        def observe(self, duration: float) -> None:
            self.durations.append(duration)

    requests = RecordingMetric()
    duration = RecordingMetric()
    monkeypatch.setattr(metrics, "STUDY_MATERIAL_GENERATION_REQUESTS", requests)
    monkeypatch.setattr(metrics, "STUDY_MATERIAL_GENERATION_DURATION", duration)
    monkeypatch.setattr(metrics, "HTTP_Requests", RecordingMetric())
    monkeypatch.setattr(metrics, "HTTP_REQUEST_DURATION", RecordingMetric())
    monkeypatch.setattr(metrics, "ACTIVE_REQUESTS", RecordingMetric())
    clock_values = iter([10.0, 10.5])
    monkeypatch.setattr(metrics.time, "perf_counter", lambda: next(clock_values))

    async def app(scope, receive, send) -> None:
        scope["route"] = SimpleNamespace(path=endpoint)
        await send({"type": "http.response.start", "status": 200})

    async def send(message) -> None:
        pass

    middleware = metrics.MetricsMiddleware(app)
    await middleware(
        {"type": "http", "method": "POST", "path": endpoint},
        None,
        send,
    )

    if generation_type is None:
        assert requests.label_values == []
        assert duration.label_values == []
        return

    assert requests.label_values == [
        {"generation_type": generation_type, "status": "200"}
    ]
    assert requests.increments == 1
    assert duration.label_values == [{"generation_type": generation_type}]
    assert duration.durations == [0.5]


@pytest.mark.asyncio
async def test_llm_stream_records_time_to_first_non_empty_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingHistogram:
        def __init__(self) -> None:
            self.model = ""
            self.durations: list[float] = []

        def labels(self, *, model: str) -> "RecordingHistogram":
            self.model = model
            return self

        def observe(self, duration: float) -> None:
            self.durations.append(duration)

    histogram = RecordingHistogram()
    monkeypatch.setattr(metrics, "LLM_REQUEST_DURATION", histogram)
    clock_values = iter([10.0, 10.5])
    monkeypatch.setattr(metrics.time, "perf_counter", lambda: next(clock_values))

    class Response:
        def __init__(self, model: str) -> None:
            self.model = model

    class MessageChunk:
        def __init__(self, content: str, response: Response | None = None) -> None:
            self.content = content
            self.response = response

    chunks_to_stream = [
        MessageChunk(""),
        MessageChunk("First", Response("provider/actual-model")),
        MessageChunk(" token", Response("provider/actual-model")),
    ]

    async def chunks() -> AsyncIterator[MessageChunk]:
        for chunk in chunks_to_stream:
            yield chunk

    collected = [
        chunk
        async for chunk in metrics.observe_llm_time_to_first_token(
            chunks(),
        )
    ]

    assert collected == chunks_to_stream
    assert histogram.model == "provider/actual-model"
    assert histogram.durations == [0.5]


@pytest.mark.asyncio
async def test_llm_stream_records_reported_token_usage_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingCounter:
        def __init__(self) -> None:
            self.model = ""
            self.increments: list[int] = []

        def labels(self, *, model: str) -> "RecordingCounter":
            self.model = model
            return self

        def inc(self, amount: int) -> None:
            self.increments.append(amount)

    class MessageChunk:
        def __init__(self, content: str, usage_metadata: dict[str, int]) -> None:
            self.content = content
            self.usage_metadata = usage_metadata
            self.response_metadata = {"model_name": "provider/actual-model"}

    counter = RecordingCounter()
    monkeypatch.setattr(metrics, "TOKENS_PROCESSED", counter)
    usage = {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7}
    chunks = [
        MessageChunk("Answer", usage),
        MessageChunk("", usage),
    ]

    async def stream() -> AsyncIterator[MessageChunk]:
        for chunk in chunks:
            yield chunk

    collected = [
        chunk
        async for chunk in metrics.observe_llm_time_to_first_token(
            stream(),
        )
    ]

    assert collected == chunks
    assert counter.model == "provider/actual-model"
    assert counter.increments == [7]
    assert metrics.llm_chunk_text(chunks[0]) == "Answer"
