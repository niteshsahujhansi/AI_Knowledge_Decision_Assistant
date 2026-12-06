"""FastAPI application entrypoint with lifecycle management and request timing."""

from __future__ import annotations

import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

# Allow running `python app/main.py` or `python backend/app/main.py` directly
_BACKEND_DIR = str(Path(__file__).resolve().parents[1])
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from app.api.routes import ask, assistant, auth, documents, health, usage
from app.core.config import settings
from app.core.logging_config import request_id_var, setup_logging
from app.db.qdrant_store import close_qdrant, get_qdrant_client
from app.db.session import init_db
from app.services.seed import seed_demo_data


setup_logging(level=settings.log_level, fmt=settings.log_format)
logger = logging.getLogger("akda.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info(
        "Starting AI Knowledge & Decision Assistant (llm=%s, system1=%s, allow_local_fallback=%s, qdrant=%s)",
        settings.resolved_llm_provider(),
        settings.resolved_system1_provider(),
        settings.allow_local_fallback,
        "remote" if settings.qdrant_url.strip() else "embedded",
    )
    init_db()
    get_qdrant_client()
    if settings.auto_seed_demo:
        seed_demo_data()
    yield
    close_qdrant()
    logger.info("Shutdown complete.")


app = FastAPI(
    title="AI Knowledge & Decision Assistant API",
    description=(
        "Multi-tenant SaaS backend built with FastAPI, SQLAlchemy ORM, Qdrant Hybrid Vector DB "
        "(Dense + Sparse RRF), LLMs (System 2), and Parallel System 1 Decision Models."
    ),
    version="2.1.0",
    lifespan=lifespan,
)

allowed_origins = list(
    dict.fromkeys(
        [
            settings.app_base_url.rstrip("/"),
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    req_id = (request.headers.get("X-Request-ID") or "").strip() or uuid.uuid4().hex[:12]
    token = request_id_var.set(req_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.exception("Unhandled error %s %s duration_ms=%s", request.method, request.url.path, elapsed_ms)
        request_id_var.reset(token)
        raise

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    response.headers["X-Request-ID"] = req_id

    if request.url.path != "/api/health":
        if response.status_code >= 500:
            logger.error("%s %s -> %s (%.2f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
        elif response.status_code >= 400:
            logger.warning("%s %s -> %s (%.2f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
        else:
            logger.info("%s %s -> %s (%.2f ms)", request.method, request.url.path, response.status_code, elapsed_ms)

    request_id_var.reset(token)
    return response


app.include_router(health.router)
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(assistant.router)
app.include_router(usage.router)
app.include_router(ask.router)


if __name__ == "__main__":
    import uvicorn

    parsed = urlparse(settings.backend_base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000
    uvicorn.run(app, host=host, port=port)
