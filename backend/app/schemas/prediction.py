from datetime import datetime
from typing import Dict, List

from pydantic import BaseModel, Field


class PredictionScores(BaseModel):
    depression: float = Field(ge=0.0, le=1.0)
    anxiety: float = Field(ge=0.0, le=1.0)
    neutral: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    id: str
    scores: PredictionScores
    top_label: str
    confidence: float
    face_detected: bool
    disclaimer: str = (
        "This result is from an experimental model and is NOT a medical "
        "diagnosis. Please consult a licensed professional for any concerns."
    )
    created_at: datetime


class PredictionRecord(BaseModel):
    id: str
    user_id: str
    scores: Dict[str, float]
    top_label: str
    confidence: float
    created_at: datetime


class HistoryResponse(BaseModel):
    items: List[PredictionRecord]
    total: int
