"""MongoDB session repository."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from bson import ObjectId

from ..database import get_db


class SessionRepository:
    COLLECTION = "sessions"

    def __init__(self, db=None):
        self._db = db

    @property
    def col(self):
        return (self._db or get_db())[self.COLLECTION]

    async def ensure_indexes(self) -> None:
        await self.col.create_index([("user_id", 1), ("created_at", -1)])

    async def create(
        self,
        user_id: str,
        label: str,
        notes: Optional[str],
        client_id: Optional[str],
        started_at: datetime,
        ended_at: datetime,
        frames: List[Dict[str, Any]],
        summary: Dict[str, Any],
        consent: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        doc = {
            "user_id": user_id,
            "label": label,
            "notes": notes,
            "client_id": client_id,
            "started_at": started_at,
            "ended_at": ended_at,
            "frames": frames,
            "summary": summary,
            "consent": consent,
            "created_at": datetime.now(timezone.utc),
        }
        result = await self.col.insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc

    async def finalize(
        self,
        session_id: str,
        user_id: str,
        *,
        label: Optional[str] = None,
        notes: Optional[str] = None,
        frames: Optional[List[Dict[str, Any]]] = None,
        summary: Optional[Dict[str, Any]] = None,
        ended_at: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """Update fields on an existing (typically draft) session record.

        Used by the pre-create-then-finalize flow: SessionRecord pre-creates
        a session at recording start (so the streaming risk WebSocket has a
        target session-id), then PATCHes the final label / notes / frames /
        ended_at / summary in via this method when the clinician hits Save.
        """
        try:
            oid = ObjectId(session_id)
        except Exception:  # noqa: BLE001
            return None
        update: Dict[str, Any] = {"is_draft": False}
        if label is not None:
            update["label"] = label
        if notes is not None:
            update["notes"] = notes
        if frames is not None:
            update["frames"] = frames
        if summary is not None:
            update["summary"] = summary
        if ended_at is not None:
            update["ended_at"] = ended_at
        await self.col.update_one(
            {"_id": oid, "user_id": user_id},
            {"$set": update},
        )
        return await self.col.find_one({"_id": oid, "user_id": user_id})

    async def set_transcript(
        self,
        session_id: str,
        user_id: str,
        transcript: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(session_id)
        except Exception:  # noqa: BLE001
            return None
        await self.col.update_one(
            {"_id": oid, "user_id": user_id},
            {"$set": {"transcript": transcript}},
        )
        return await self.col.find_one({"_id": oid, "user_id": user_id})

    async def delete_transcript(
        self,
        session_id: str,
        user_id: str,
    ) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(session_id)
        except Exception:  # noqa: BLE001
            return None
        await self.col.update_one(
            {"_id": oid, "user_id": user_id},
            {"$unset": {"transcript": ""}},
        )
        return await self.col.find_one({"_id": oid, "user_id": user_id})

    async def list_for_client(
        self, user_id: str, client_id: str, limit: int = 200, skip: int = 0,
    ) -> List[Dict[str, Any]]:
        cursor = self.col.find(
            {"user_id": user_id, "client_id": client_id},
            projection={"frames": 0},
        ).sort("started_at", 1).skip(skip).limit(limit)
        return [doc async for doc in cursor]

    async def count_for_client(self, user_id: str, client_id: str) -> int:
        return await self.col.count_documents({"user_id": user_id, "client_id": client_id})

    async def last_session_at(self, user_id: str, client_id: str):
        doc = await self.col.find_one(
            {"user_id": user_id, "client_id": client_id},
            projection={"started_at": 1},
            sort=[("started_at", -1)],
        )
        return doc.get("started_at") if doc else None

    async def get(self, session_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(session_id)
        except Exception:  # noqa: BLE001
            return None
        return await self.col.find_one({"_id": oid, "user_id": user_id})

    async def list_for_user(
        self, user_id: str, limit: int = 50, skip: int = 0,
    ) -> List[Dict[str, Any]]:
        # exclude the (potentially large) frames array from the list view
        cursor = self.col.find(
            {"user_id": user_id},
            projection={"frames": 0},
        ).sort("created_at", -1).skip(skip).limit(limit)
        return [doc async for doc in cursor]

    async def count_for_user(self, user_id: str) -> int:
        return await self.col.count_documents({"user_id": user_id})

    async def delete(self, session_id: str, user_id: str) -> bool:
        try:
            oid = ObjectId(session_id)
        except Exception:  # noqa: BLE001
            return False
        result = await self.col.delete_one({"_id": oid, "user_id": user_id})
        return result.deleted_count == 1

    async def set_note(
        self,
        session_id: str,
        user_id: str,
        *,
        note_draft: Optional[str] = None,
        note_final: Optional[str] = None,
        note_draft_at: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """Persist a clinical note (draft and/or final) on a session."""
        try:
            oid = ObjectId(session_id)
        except Exception:  # noqa: BLE001
            return None
        update: Dict[str, Any] = {}
        if note_draft is not None:
            update["note_draft"] = note_draft
            update["note_draft_at"] = note_draft_at or datetime.now(timezone.utc)
        if note_final is not None:
            update["note_final"] = note_final
            update["note_final_at"] = datetime.now(timezone.utc)
        if not update:
            return await self.col.find_one({"_id": oid, "user_id": user_id})
        await self.col.update_one({"_id": oid, "user_id": user_id}, {"$set": update})
        return await self.col.find_one({"_id": oid, "user_id": user_id})
