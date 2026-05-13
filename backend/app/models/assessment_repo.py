"""MongoDB assessment (PHQ-9 / GAD-7) repository."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from bson import ObjectId

from ..database import get_db


class AssessmentRepository:
    COLLECTION = "assessments"

    def __init__(self, db=None):
        self._db = db

    @property
    def col(self):
        return (self._db or get_db())[self.COLLECTION]

    async def create(
        self,
        user_id: str,
        client_id: str,
        measure: str,
        score: int,
        administered_at: datetime,
        notes: Optional[str],
    ) -> Dict[str, Any]:
        doc = {
            "user_id": user_id,
            "client_id": client_id,
            "measure": measure,
            "score": score,
            "administered_at": administered_at,
            "notes": notes,
            "created_at": datetime.now(timezone.utc),
        }
        result = await self.col.insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc

    async def list_for_client(
        self, user_id: str, client_id: str, limit: int = 500,
    ) -> List[Dict[str, Any]]:
        cursor = self.col.find(
            {"user_id": user_id, "client_id": client_id},
        ).sort("administered_at", 1).limit(limit)
        return [doc async for doc in cursor]

    async def delete(self, assessment_id: str, user_id: str) -> bool:
        try:
            oid = ObjectId(assessment_id)
        except Exception:  # noqa: BLE001
            return False
        result = await self.col.delete_one({"_id": oid, "user_id": user_id})
        return result.deleted_count == 1
