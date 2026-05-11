from fastapi import APIRouter

from ..services.inference import cache_stats

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@router.get("/health/cache")
async def cache_status() -> dict:
    return cache_stats()
