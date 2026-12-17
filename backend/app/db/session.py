"""Lazy engine/session management keyed by database URL (test friendly)."""
from __future__ import annotations

from contextlib import contextmanager
from threading import RLock
from typing import Iterator

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.db.models import Base

_lock = RLock()
_engines: dict[str, Engine] = {}
_factories: dict[str, sessionmaker] = {}


def _make_engine(db_url: str) -> Engine:
    connect_args = {"check_same_thread": False, "timeout": 30} if db_url.startswith("sqlite") else {}
    engine = create_engine(db_url, connect_args=connect_args, future=True)

    if db_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _record):  # pragma: no cover - trivial
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    Base.metadata.create_all(engine)
    return engine


def get_engine(db_url: str | None = None) -> Engine:
    url = db_url or get_settings().db_url
    with _lock:
        if url not in _engines:
            _engines[url] = _make_engine(url)
            _factories[url] = sessionmaker(bind=_engines[url], autoflush=False, expire_on_commit=False, future=True)
        return _engines[url]


def get_sessionmaker(db_url: str | None = None) -> sessionmaker:
    url = db_url or get_settings().db_url
    get_engine(url)
    return _factories[url]


@contextmanager
def session_scope(db_url: str | None = None) -> Iterator[Session]:
    factory = get_sessionmaker(db_url)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_engines() -> None:
    """Dispose all engines (used when TASTETRIP_DATA_DIR changes in tests)."""
    with _lock:
        for engine in _engines.values():
            engine.dispose()
        _engines.clear()
        _factories.clear()
