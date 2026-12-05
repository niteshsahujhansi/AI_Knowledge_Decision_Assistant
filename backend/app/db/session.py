"""SQLAlchemy Engine, SessionLocal, and schema initialization."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.db.models import Base


_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def _build_engine(db_url: str) -> Engine:
    connect_args = {}
    if db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        # Ensure parent directory exists for file-backed SQLite
        if ":///" in db_url and not db_url.endswith(":memory:"):
            db_path = db_url.split("///", 1)[1]
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    eng = create_engine(db_url, connect_args=connect_args, future=True)
    if db_url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_connection, _):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()
    return eng


def configure_database(db_url: str | None = None) -> Engine:
    global _engine, _SessionLocal
    url = db_url or settings.database_url
    if _engine is not None:
        _engine.dispose()
    _engine = _build_engine(url)
    _SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False, expire_on_commit=False)
    return _engine


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        configure_database(settings.database_url)
    assert _engine is not None
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _SessionLocal
    if _SessionLocal is None:
        configure_database(settings.database_url)
    assert _SessionLocal is not None
    return _SessionLocal


def init_db(db_url: str | None = None) -> None:
    eng = configure_database(db_url) if db_url else get_engine()
    Base.metadata.create_all(bind=eng)


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a SQLAlchemy Session."""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def db_session() -> Iterator[Session]:
    """Context manager for services/seeding outside FastAPI request injection."""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
