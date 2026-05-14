"""MongoDB repository for adolescent screenings — separate collection
so the data is isolated from Telehealth's session collection."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from bson import ObjectId

from ....database import get_db


class ScreeningRepository:
    COLLECTION = "adolescent_screenings"

    def __init__(self, db=None):
        self._db = db

    @property
    def col(self):
        return (self._db or get_db())[self.COLLECTION]

    async def ensure_indexes(self) -> None:
        await self.col.create_index([("user_id", 1), ("created_at", -1)])

    async def create(
        self,
        *,
        user_id: str,
        student_pseudonym: str,
        grade_level: Optional[int],
        consent: Dict[str, Any],
        notes: Optional[str],
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        doc = {
            "user_id": user_id,
            "student_pseudonym": student_pseudonym,
            "grade_level": grade_level,
            "consent": {**consent, "attested_at": now},
            "started_at": now,
            "ended_at": None,
            "frames": [],
            "voice_clips": [],
            "notes": notes,
            "result": None,
            "created_at": now,
        }
        r = await self.col.insert_one(doc)
        doc["_id"] = r.inserted_id
        return doc

    async def get(self, screening_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(screening_id)
        except Exception:  # noqa: BLE001
            return None
        return await self.col.find_one({"_id": oid, "user_id": user_id})

    async def append_frame(
        self, screening_id: str, user_id: str, frame: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(screening_id)
        except Exception:  # noqa: BLE001
            return None
        await self.col.update_one(
            {"_id": oid, "user_id": user_id},
            {"$push": {"frames": frame}},
        )
        return await self.col.find_one({"_id": oid, "user_id": user_id})

    async def append_voice_clip(
        self, screening_id: str, user_id: str, clip: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(screening_id)
        except Exception:  # noqa: BLE001
            return None
        await self.col.update_one(
            {"_id": oid, "user_id": user_id},
            {"$push": {"voice_clips": clip}},
        )
        return await self.col.find_one({"_id": oid, "user_id": user_id})

    async def finalise(
        self,
        screening_id: str,
        user_id: str,
        *,
        result: Dict[str, Any],
        notes: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(screening_id)
        except Exception:  # noqa: BLE001
            return None
        update: Dict[str, Any] = {
            "result": result,
            "ended_at": datetime.now(timezone.utc),
        }
        if notes is not None:
            update["notes"] = notes
        await self.col.update_one({"_id": oid, "user_id": user_id}, {"$set": update})
        return await self.col.find_one({"_id": oid, "user_id": user_id})

    async def list_for_user(
        self, user_id: str, limit: int = 50, skip: int = 0,
    ) -> List[Dict[str, Any]]:
        cursor = self.col.find(
            {"user_id": user_id},
            projection={"frames": 0, "voice_clips": 0},
        ).sort("created_at", -1).skip(skip).limit(limit)
        return [doc async for doc in cursor]

    async def count_for_user(self, user_id: str) -> int:
        return await self.col.count_documents({"user_id": user_id})

    async def delete(self, screening_id: str, user_id: str) -> bool:
        try:
            oid = ObjectId(screening_id)
        except Exception:  # noqa: BLE001
            return False
        r = await self.col.delete_one({"_id": oid, "user_id": user_id})
        return r.deleted_count == 1
