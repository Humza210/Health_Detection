"""
Self-report outcome measures (PHQ-9, GAD-7) recorded per client over
time. AgileWorld stores the *total scores* — clinicians administer the
questionnaire in their own practice and enter the result here. This is
deliberate: we don't want to be a survey tool, we want to be the place
where the score lives so it can be correlated with the facial-emotion
trend.

Scoring conventions:
  PHQ-9: 0-27 total. 0-4 minimal, 5-9 mild, 10-14 moderate,
         15-19 moderately severe, 20-27 severe.
  GAD-7: 0-21 total. 0-4 minimal, 5-9 mild, 10-14 moderate, 15-21 severe.
"""
from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


MEASURE_LITERAL = Literal["phq9", "gad7"]
MAX_SCORES = {"phq9": 27, "gad7": 21}


class AssessmentCreate(BaseModel):
    client_id: str
    measure: MEASURE_LITERAL
    score: int = Field(ge=0)
    administered_at: datetime
    notes: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("score")
    @classmethod
    def _score_within_range(cls, v: int, info) -> int:
        measure = info.data.get("measure")
        ceiling = MAX_SCORES.get(measure, 99)
        if v < 0 or v > ceiling:
            raise ValueError(f"{measure} score must be 0–{ceiling}")
        return v


class AssessmentResponse(BaseModel):
    id: str
    client_id: str
    measure: MEASURE_LITERAL
    score: int
    severity: str
    administered_at: datetime
    notes: Optional[str] = None
    created_at: datetime


class AssessmentListResponse(BaseModel):
    items: List[AssessmentResponse]
    total: int


def severity_band(measure: str, score: int) -> str:
    if measure == "phq9":
        if score <= 4: return "minimal"
        if score <= 9: return "mild"
        if score <= 14: return "moderate"
        if score <= 19: return "moderately severe"
        return "severe"
    if measure == "gad7":
        if score <= 4: return "minimal"
        if score <= 9: return "mild"
        if score <= 14: return "moderate"
        return "severe"
    return "unknown"
