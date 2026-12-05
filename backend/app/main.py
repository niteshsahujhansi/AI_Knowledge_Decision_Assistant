"""FastAPI application entrypoint with lifecycle management and request timing."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import ask, assistant, auth, documents, health, usage
from app.core.config import settings
from app.db.qdrant_store import close_qdrant, get_qdrant_client
from app.db.session import init_db
from app.services.seed import seed_demo_data


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("akda.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    get_qdrant_client()
    if settings.auto_seed_demo:
        seed_demo_data()
    yield
    close_qdrant()


app = FastAPI(
    title="AI Knowledge & Decision Assistant API",
    description=(
        "Multi-tenant SaaS backend built with FastAPI, SQLAlchemy ORM, Qdrant Hybrid Vector DB "
        "(Dense + Sparse RRF), LLMs (System 2), and Parallel System 1 Decision Models."
    ),
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


app.include_router(health.router)
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(assistant.router)
app.include_router(usage.router)
app.include_router(ask.router)
