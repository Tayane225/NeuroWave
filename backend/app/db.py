"""SQLAlchemy session/engine setup (SQLite, single-file local lab database)."""
from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .config import DB_PATH, PLATFORM_DATA


class Base(DeclarativeBase):
    """Declarative base class for all laboratory tables."""
    pass


def _engine():
    """Create the SQLite engine for the local laboratory database."""
    PLATFORM_DATA.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})


engine = _engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    """Create all tables if they do not exist yet."""
    from . import models_db  # noqa: F401  (register tables)

    Base.metadata.create_all(bind=engine)


def get_db():
    """FastAPI dependency yielding a session that is always closed."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
