from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

settings = get_settings()

engine = create_engine(settings.database_url, pool_pre_ping=True)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
)


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency that yields a database session and guarantees
    it's closed afterward, even if the request raises.

    Route handlers never construct a Session directly — they declare
    `db: Session = Depends(get_db)` and FastAPI + this generator handle
    the lifecycle. This is the standard SQLAlchemy + FastAPI pattern:
    one session per request.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()