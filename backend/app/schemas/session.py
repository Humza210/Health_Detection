from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class SessionFrame(BaseModel):
    """One captured prediction at a point in time during a session."""
    timestamp_ms: int = Field(ge=0, description="ms since session start")
    emotion: Optional[Dict[str, float]] = None
    indicators: Dict[str, float]
    top_emotion: Optional[str] = None
    top_indicator: str
    indicator_confidence: float = Field(ge=0.0, le=1.0)
    face_detected: bool


class SessionSummary(BaseModel):
    """Aggregate stats — computed server-side at session end."""
    duration_ms: int
    frame_count: int
    face_detected_pct: float = Field(ge=0.0, le=1.0)
    dominant_emotion: Optional[str] = None
    emotion_means: Dict[str, float] = Field(default_factory=dict)
    emotion_transitions: int = Field(ge=0, description="how many times the top emotion changed")
    distress_pct: float = Field(
        ge=0.0, le=1.0,
        description="fraction of face-detected frames where sad/fear/angry dominated",
    )


class SessionCreate(BaseModel):
    """Payload the frontend POSTs at session end."""
    label: str = Field(min_length=1, max_length=120,
                       description="e.g. 'Patient A — 2026-05-12'")
    notes: Optional[str] = Field(default=None, max_length=2000)
    client_id: Optional[str] = Field(default=None, description="optional Client (patient) reference")
    started_at: datetime
    ended_at: datetime
    frames: List[SessionFrame]


class SessionResponse(BaseModel):
    id: str
    user_id: str
    label: str
    notes: Optional[str] = None
    client_id: Optional[str] = None
    started_at: datetime
    ended_at: datetime
    frames: List[SessionFrame]
    summary: SessionSummary
    created_at: datetime


class SessionListItem(BaseModel):
    """Lightweight record for the sessions index page (no frame array)."""
    id: str
    label: str
    client_id: Optional[str] = None
    started_at: datetime
    ended_at: datetime
    summary: SessionSummary
    created_at: datetime


class SessionListResponse(BaseModel):
    items: List[SessionListItem]
    total: int
