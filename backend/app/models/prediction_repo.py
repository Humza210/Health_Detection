"""MongoDB prediction repository."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from bson import ObjectId

from ..database import get_db


class PredictionRepository:
    COLLECTION = "predictions"

    def __init__(self, db=None):
        self._db = db

    @property
    def col(self):
        return (self._db or get_db())[self.COLLECTION]

    async def insert(
        self,
        user_id: str,
        emotion: Optional[Dict[str, float]],
        indicators: Dict[str, float],
        top_emotion: Optional[str],
        emotion_confidence: Optional[float],
        top_indicator: str,
        indicator_confidence: float,
        description: Optional[str],
        face_detected: bool,
    ) -> Dict[str, Any]:
        doc = {
            "user_id": user_id,
            "emotion": emotion,
            "indicators": indicators,
            "top_emotion": top_emotion,
            "emotion_confidence": emotion_confidence,
            "top_indicator": top_indicator,
            "indicator_confidence": indicator_confidence,
            "description": description,
            "face_detected": face_detected,
            "created_at": datetime.now(timezone.utc),
        }
        result = await self.col.insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc

    async def list_for_user(self, user_id: str, limit: int = 50, skip: int = 0) -> List[Dict[str, Any]]:
        cursor = self.col.find({"user_id": user_id}).sort("created_at", -1).skip(skip).limit(limit)
        return [doc async for doc in cursor]

    async def count_for_user(self, user_id: str) -> int:
        return await self.col.count_documents({"user_id": user_id})

    async def get(self, prediction_id: str) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(prediction_id)
        except Exception:  # noqa: BLE001
            return None
        return await self.col.find_one({"_id": oid})
