from __future__ import annotations

import asyncio
from typing import AsyncIterator

import pytest

from backend.observability import metrics

pytestmark = pytest.mark.unit


def test_llm_stream_records_time_to_first_non_empty_chunk(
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

    async def chunks() -> AsyncIterator[str]:
        yield ""
        yield "First"
        yield " token"

    async def collect() -> list[str]:
        return [
            chunk
            async for chunk in metrics.observe_llm_time_to_first_token(
                chunks(),
                model="test-model",
            )
        ]

    assert asyncio.run(collect()) == ["", "First", " token"]
    assert histogram.model == "test-model"
    assert histogram.durations == [0.5]
