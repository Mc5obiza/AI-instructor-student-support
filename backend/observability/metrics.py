import time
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


async def observe_llm_time_to_first_token(
    chunks: AsyncIterator[Any],
    model: str,
) -> AsyncIterator[Any]:
    """Observe elapsed time until the first non-empty streamed LLM chunk."""
    start_time = time.perf_counter()
    observed = False
    async for chunk in chunks:
        if not observed and str(chunk):
            LLM_REQUEST_DURATION.labels(model=model).observe(time.perf_counter() - start_time)
            observed = True
        yield chunk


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
            ACTIVE_REQUESTS.dec()