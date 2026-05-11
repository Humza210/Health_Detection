from fastapi import APIRouter, HTTPException, status

from ..database import get_db
from ..services.inference import cache_stats

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@router.get("/health/cache")
async def cache_status() -> dict:
    return cache_stats()


@router.get("/health/db")
async def db_status() -> dict:
    """Ping MongoDB. Returns {db: ok} on success, 503 with the error otherwise."""
    try:
        db = get_db()
        await db.command("ping")
        return {"db": "ok"}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"db unreachable: {exc.__class__.__name__}: {exc}",
        ) from exc
