from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app

load_dotenv()

try:
	from backend.helper import FRONTEND_ORIGINS
	from backend.observability.metrics import MetricsMiddleware
	from backend.rag.orchestrator import initialize_retrieval_runtime
	from backend.routers import auth, chat, documents, study_materials
except ImportError:
	from helper import FRONTEND_ORIGINS
	from observability.metrics import MetricsMiddleware
	from rag.orchestrator import initialize_retrieval_runtime
	from routers import auth, chat, documents, study_materials


@asynccontextmanager
async def app_lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
	"""Initialize the registered retrieval model before accepting requests."""
	initialize_retrieval_runtime()
	yield


app = FastAPI(
	title="AI Learning Assistant API",
	version="1.1.0",
	lifespan=app_lifespan,
)
app.add_middleware(MetricsMiddleware)
app.add_middleware(
	CORSMiddleware,
	allow_origins=FRONTEND_ORIGINS,
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)
app.mount("/metrics", make_asgi_app())

app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(documents.router)
app.include_router(study_materials.router)


@app.get("/health")
async def health() -> dict[str, str]:
	return {"status": "ok"}


def main() -> None:
	"""Run the backend with Uvicorn when executed directly."""
	import uvicorn

	uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
	main()
