from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class ClientCreate(BaseModel):
    pseudonym: str = Field(
        min_length=1, max_length=80,
        description="non-identifying handle, e.g. 'Patient A' — never store real names",
    )
    notes: Optional[str] = Field(default=None, max_length=2000)
    tags: List[str] = Field(default_factory=list, max_length=20)


class ClientUpdate(BaseModel):
    pseudonym: Optional[str] = Field(default=None, min_length=1, max_length=80)
    notes: Optional[str] = Field(default=None, max_length=2000)
    tags: Optional[List[str]] = Field(default=None, max_length=20)


class ClientResponse(BaseModel):
    id: str
    pseudonym: str
    notes: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    session_count: int = 0
    last_session_at: Optional[datetime] = None
    created_at: datetime


class ClientListResponse(BaseModel):
    items: List[ClientResponse]
    total: int


class ClientTrendPoint(BaseModel):
    session_id: str
    session_label: str
    started_at: datetime
    duration_ms: int
    dominant_emotion: Optional[str] = None
    distress_pct: float
    emotion_means: dict


class AssessmentSeriesPoint(BaseModel):
    measure: str
    score: int
    severity: str
    administered_at: datetime


class ClientTrendResponse(BaseModel):
    client_id: str
    points: List[ClientTrendPoint]
    assessments: List[AssessmentSeriesPoint] = Field(default_factory=list)
    overall: dict = Field(
        default_factory=dict,
        description="emotion_means averaged across all sessions, plus session_count",
    )
