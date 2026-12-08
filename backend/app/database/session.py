"""Database session and engine configuration."""

from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings

_BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent


def _resolve_database_url(url: str) -> str:
    """Anchor relative SQLite paths to the backend directory (like the storage paths),
    so the same database is used no matter which directory the server is started from."""
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        return url
    db_path = url[len(prefix):]
    if not db_path or db_path.startswith(":"):  # in-memory database
        return url
    path = Path(db_path)
    if not path.is_absolute():
        path = (_BACKEND_ROOT / path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return prefix + path.as_posix()


DATABASE_URL = _resolve_database_url(settings.database_url)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    """FastAPI dependency that yields a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
