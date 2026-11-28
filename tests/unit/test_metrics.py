from __future__ import annotations

from typing import AsyncIterator

import pytest

from backend.observability import metrics

pytestmark = pytest.mark.unit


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
