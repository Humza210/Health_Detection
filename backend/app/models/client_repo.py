"""MongoDB client (patient pseudonym) repository."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from bson import ObjectId

from ..database import get_db


class ClientRepository:
    COLLECTION = "clients"

    def __init__(self, db=None):
        self._db = db

    @property
    def col(self):
        return (self._db or get_db())[self.COLLECTION]

    async def create(
        self,
        user_id: str,
        pseudonym: str,
        notes: Optional[str],
        tags: List[str],
    ) -> Dict[str, Any]:
        doc = {
            "user_id": user_id,
            "pseudonym": pseudonym,
            "notes": notes,
            "tags": tags,
            "created_at": datetime.now(timezone.utc),
        }
        result = await self.col.insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc

    async def get(self, client_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(client_id)
        except Exception:  # noqa: BLE001
            return None
        return await self.col.find_one({"_id": oid, "user_id": user_id})

    async def list_for_user(self, user_id: str, limit: int = 200, skip: int = 0) -> List[Dict[str, Any]]:
        cursor = self.col.find({"user_id": user_id}).sort("created_at", -1).skip(skip).limit(limit)
        return [doc async for doc in cursor]

    async def count_for_user(self, user_id: str) -> int:
        return await self.col.count_documents({"user_id": user_id})

    async def update(self, client_id: str, user_id: str, fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(client_id)
        except Exception:  # noqa: BLE001
            return None
        await self.col.update_one(
            {"_id": oid, "user_id": user_id},
            {"$set": fields},
        )
        return await self.col.find_one({"_id": oid, "user_id": user_id})

    async def delete(self, client_id: str, user_id: str) -> bool:
        try:
            oid = ObjectId(client_id)
        except Exception:  # noqa: BLE001
            return False
        result = await self.col.delete_one({"_id": oid, "user_id": user_id})
        return result.deleted_count == 1
