import logging

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.database import get_db

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    summary="Health check",
    description="Confirms the API is running and can reach the database.",
)
def health_check(db: Session = Depends(get_db)) -> dict:
    db.execute(text("SELECT 1"))
    logger.info("Health check OK")
    return {"status": "ok", "database": "connected"}