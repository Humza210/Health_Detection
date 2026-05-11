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
    settings = get_settings()
    log.info("Connecting to MongoDB at %s", settings.mongodb_uri.split("@")[-1])
    _state.client = AsyncIOMotorClient(settings.mongodb_uri, serverSelectionTimeoutMS=5000)
    _state.db = _state.client[settings.mongodb_db_name]
    await _ensure_indexes()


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
