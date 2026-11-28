import time
from collections.abc import Mapping
from typing import Any, AsyncIterator

from prometheus_client import Counter, Gauge, Histogram

HTTP_Requests = Counter(
    "http_requests_total",
    "Total Number of HTTP requests",
    ["method","endpoint","status"]
)

ACTIVE_REQUESTS = Gauge(
    "http_active_requests",
    "Number of currently active requests"
)

HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method","endpoint"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10]
)

STUDY_MATERIAL_GENERATION_REQUESTS = Counter(
    "study_material_generation_requests_total",
    "Total number of quiz and flashcard generation requests",
    ["generation_type", "status"],
)
STUDY_MATERIAL_GENERATION_DURATION = Histogram(
    "study_material_generation_duration_seconds",
    "Quiz and flashcard generation request duration in seconds",
    ["generation_type"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10],
)

LLM_REQUEST_DURATION = Histogram(
    "llm_request_duration_seconds",
    "Time to first generated LLM token in seconds",
    ["model"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10]
)
CHROMA_REQUEST_DURATION = Histogram(
    "chroma_request_duration_seconds",
    "Chroma request duration in seconds",
    ["operation"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10]
)
TOKENS_PROCESSED = Counter(
    "tokens_processed_total",
    "Total number of tokens processed by the LLM",
    ["model"]
)


def llm_chunk_text(chunk: Any) -> str:
    """Extract streamed text from a LangChain message chunk or plain string."""
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return str(content)


def _chunk_total_tokens(chunk: Any) -> int | None:
    usage = getattr(chunk, "usage_metadata", None)
    if not isinstance(usage, Mapping):
        return None

    total_tokens = usage.get("total_tokens")
    if isinstance(total_tokens, int) and not isinstance(total_tokens, bool):
        return total_tokens if total_tokens >= 0 else None

    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if (
        isinstance(input_tokens, int)
        and not isinstance(input_tokens, bool)
        and input_tokens >= 0
        and isinstance(output_tokens, int)
        and not isinstance(output_tokens, bool)
        and output_tokens >= 0
    ):
        return input_tokens + output_tokens
    return None


def _chunk_model(chunk: Any) -> str | None:
    response = getattr(chunk, "response", None)
    model = getattr(response, "model", None)
    if not isinstance(model, str) or not model.strip():
        response_metadata = getattr(chunk, "response_metadata", None)
        if isinstance(response_metadata, Mapping):
            model = response_metadata.get("model_name", response_metadata.get("model"))
    if isinstance(model, str) and model.strip():
        return model
    return None


async def observe_llm_time_to_first_token(
    chunks: AsyncIterator[Any],
) -> AsyncIterator[Any]:
    """Observe first-token latency and reported token usage for an LLM stream."""
    start_time = time.perf_counter()
    first_token_latency: float | None = None
    reported_model: str | None = None
    total_tokens = 0
    try:
        async for chunk in chunks:
            if reported_model is None:
                reported_model = _chunk_model(chunk)
            chunk_tokens = _chunk_total_tokens(chunk)
            if chunk_tokens is not None:
                total_tokens = max(total_tokens, chunk_tokens)
            if first_token_latency is None and llm_chunk_text(chunk):
                first_token_latency = time.perf_counter() - start_time
            yield chunk
    finally:
        if reported_model is not None:
            if first_token_latency is not None:
                LLM_REQUEST_DURATION.labels(model=reported_model).observe(first_token_latency)
            if total_tokens:
                TOKENS_PROCESSED.labels(model=reported_model).inc(total_tokens)


class MetricsMiddleware:
    def __init__(self,app):
        self.app = app
    async def __call__(self,scope,receive,send):
        if scope["type"]!="http":
            await self.app(scope,receive,send)
            return
        if scope["path"]=="/metrics":
            await self.app(scope,receive,send)
            return
        start_time = time.perf_counter()
        method = scope["method"]
        status = 500

        ACTIVE_REQUESTS.inc()

        async def send_wrapper(message):
            nonlocal status

            if message["type"]=="http.response.start":
                status = str(message["status"])
            await send(message)
        try:
            await self.app(scope,receive,send_wrapper)
        finally:
            duration = time.perf_counter()-start_time
            route = scope.get("route")
            endpoint = getattr(route,"path","unmatched")

            HTTP_Requests.labels(
                method,endpoint,status
            ).inc()
            HTTP_REQUEST_DURATION.labels(
                method,endpoint
            ).observe(duration)
            generation_type = {
                "/quizz/": "quiz",
                "/flashcard/": "flashcard",
            }.get(endpoint)
            if generation_type is not None:
                STUDY_MATERIAL_GENERATION_REQUESTS.labels(
                    generation_type=generation_type,
                    status=status,
                ).inc()
                STUDY_MATERIAL_GENERATION_DURATION.labels(
                    generation_type=generation_type,
                ).observe(duration)
            ACTIVE_REQUESTS.dec()