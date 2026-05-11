"""MongoDB user repository."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from bson import ObjectId

from ..database import get_db


class UserRepository:
    COLLECTION = "users"

    def __init__(self, db=None):
        self._db = db

    @property
    def col(self):
        return (self._db or get_db())[self.COLLECTION]

    async def get_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        return await self.col.find_one({"email": email.lower()})

    async def get_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(user_id)
        except Exception:  # noqa: BLE001
            return None
        return await self.col.find_one({"_id": oid})

    async def create(self, email: str, hashed_password: str, full_name: Optional[str]) -> Dict[str, Any]:
        doc = {
            "email": email.lower(),
            "hashed_password": hashed_password,
            "full_name": full_name,
            "created_at": datetime.now(timezone.utc),
        }
        result = await self.col.insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc
