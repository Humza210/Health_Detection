import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from ..config import get_settings
from ..database import get_db
from ..services.inference import cache_stats

log = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


def _safe_host() -> str:
    """Cluster host without credentials, for surfacing in responses/logs."""
    uri = get_settings().mongodb_uri
    return uri.split("@")[-1].split("?")[0]


@router.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@router.get("/health/cache")
async def cache_status() -> dict:
    return cache_stats()


@router.get("/health/db")
async def db_status():
    """Ping MongoDB. Returns {db: ok, host} on success; on failure returns a
    structured 503 JSON (no raise) so the gateway can't intercept the body."""
    settings = get_settings()
    host = _safe_host()
    try:
        db = get_db()
        await db.command("ping")
        return {"db": "ok", "host": host, "database": settings.mongodb_db_name}
    except Exception as exc:  # noqa: BLE001
        log.error("/health/db ping failed against %s: %s: %s", host, exc.__class__.__name__, exc)
        return JSONResponse(
            status_code=503,
            content={
                "db": "unreachable",
                "host": host,
                "database": settings.mongodb_db_name,
                "type": exc.__class__.__name__,
                "detail": str(exc),
                "hint": (
                    "Atlas IP allowlist may not include DO egress IPs, the DB user "
                    "may lack readWrite, or the password isn't URL-encoded."
                ),
            },
        )
