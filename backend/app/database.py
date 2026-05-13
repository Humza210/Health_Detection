"""Async MongoDB client. Uses Motor in prod, mongomock-motor in tests."""
from __future__ import annotations

import logging
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from .config import get_settings

log = logging.getLogger(__name__)


class Database:
    client: Optional[AsyncIOMotorClient] = None
    db: Optional[AsyncIOMotorDatabase] = None


_state = Database()


async def connect_to_mongo() -> None:
    """Open the client lazily — don't crash the app if Mongo is unreachable.

    We deliberately swallow connection / index errors here so the API still
    boots (and /health stays green) when, for example, the Atlas IP allowlist
    hasn't been updated yet. /health/db will surface the real error.

    Timeouts are tight on purpose: 3s for server selection / connect, 5s for
    socket reads. Without these, motor will wait up to 30s on a silently
    dropped packet (e.g. Atlas IP allowlist blocking), which makes the
    front-end see an opaque gateway 503 instead of a clean app-level 503.
    """
    settings = get_settings()
    safe_host = settings.mongodb_uri.split("@")[-1].split("?")[0]
    log.info("Connecting to MongoDB at %s", safe_host)
    _state.client = AsyncIOMotorClient(
        settings.mongodb_uri,
        serverSelectionTimeoutMS=3000,
        connectTimeoutMS=3000,
        socketTimeoutMS=5000,
        appname="agileworld-api",
    )
    _state.db = _state.client[settings.mongodb_db_name]
    try:
        await _ensure_indexes()
        log.info("MongoDB connection OK (db=%s)", settings.mongodb_db_name)
    except Exception as exc:  # noqa: BLE001
        log.warning("MongoDB not reachable at startup: %s: %s", exc.__class__.__name__, exc)


async def close_mongo_connection() -> None:
    if _state.client is not None:
        _state.client.close()
        _state.client = None
        _state.db = None


def get_db() -> AsyncIOMotorDatabase:
    if _state.db is None:
        raise RuntimeError("Database not initialised; call connect_to_mongo() first.")
    return _state.db


def set_db(db: AsyncIOMotorDatabase) -> None:
    """Inject a database (used by tests)."""
    _state.db = db


async def _ensure_indexes() -> None:
    db = get_db()
    await db.users.create_index("email", unique=True)
    await db.predictions.create_index([("user_id", 1), ("created_at", -1)])
    await db.sessions.create_index([("user_id", 1), ("created_at", -1)])
    await db.sessions.create_index([("user_id", 1), ("client_id", 1), ("started_at", 1)])
    await db.clients.create_index([("user_id", 1), ("created_at", -1)])
    await db.assessments.create_index([("user_id", 1), ("client_id", 1), ("administered_at", 1)])
