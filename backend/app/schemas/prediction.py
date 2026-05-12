from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class EmotionScores(BaseModel):
    """7-class FER-2013 facial-expression probabilities (sum to 1.0)."""
    angry:    float = Field(ge=0.0, le=1.0)
    disgust:  float = Field(ge=0.0, le=1.0)
    fear:     float = Field(ge=0.0, le=1.0)
    happy:    float = Field(ge=0.0, le=1.0)
    neutral:  float = Field(ge=0.0, le=1.0)
    sad:      float = Field(ge=0.0, le=1.0)
    surprise: float = Field(ge=0.0, le=1.0)


class IndicatorScores(BaseModel):
    """Derived 3-class wellbeing indicators (depression/anxiety/neutral)."""
    depression: float = Field(ge=0.0, le=1.0)
    anxiety:    float = Field(ge=0.0, le=1.0)
    neutral:    float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    id: str
    # 7-class emotion view — null only for legacy 3-class checkpoints
    emotion: Optional[EmotionScores] = None
    top_emotion: Optional[str] = None
    emotion_confidence: Optional[float] = None
    # Always present: 3-class wellbeing proxy (derived from emotion when available)
    indicators: IndicatorScores
    top_indicator: str
    indicator_confidence: float
    # Friendly 2–3 sentence natural-language summary of the result
    description: str
    face_detected: bool
    disclaimer: str = (
        "Emotion analysis is experimental and the wellbeing indicators are "
        "derived from facial cues only — this is NOT a medical diagnosis. "
        "Please consult a licensed professional for any concerns."
    )
    created_at: datetime


class PredictionRecord(BaseModel):
    id: str
    user_id: str
    emotion: Optional[Dict[str, float]] = None
    indicators: Dict[str, float]
    top_emotion: Optional[str] = None
    top_indicator: str
    indicator_confidence: float
    description: Optional[str] = None
    created_at: datetime


class HistoryResponse(BaseModel):
    items: List[PredictionRecord]
    total: int
