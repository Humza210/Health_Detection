"""
Pydantic schemas for the Adolescent module.

The screening produces a structured `AdolescentResult` block: per-construct
scores (social_anxiety, school_stress, low_mood, withdrawal, irritability,
sleep_distress, peer_conflict, somatic), a crisis flag, recommended
follow-up scales, and a counselor-facing summary string.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

CONSTRUCT_KEYS = (
    "social_anxiety",
    "school_stress",
    "low_mood",
    "withdrawal",
    "irritability",
    "sleep_distress",
    "peer_conflict",
    "somatic",
)


class AdolescentConsent(BaseModel):
    """Consent attestation for an adolescent screening.

    Adolescents are minors — consent is dual-track:
      - `guardian_consent`: a parent/guardian has consented (or the school's
        standing consent applies). Required.
      - `student_assent`: the student has been informed and assented.
        Required.
      - `counselor_attestation`: counselor attests they verified the above
        and that the screening environment is appropriate.
      - `jurisdiction`: e.g. "US-CA" for state-specific student-privacy laws.
    """
    guardian_consent: bool = False
    student_assent: bool = False
    counselor_attestation: bool = False
    jurisdiction: Optional[str] = Field(default=None, max_length=80)


class AdolescentScreeningCreate(BaseModel):
    """Counselor starts a new screening for a pseudonymous student."""
    student_pseudonym: str = Field(min_length=1, max_length=80)
    grade_level: Optional[int] = Field(default=None, ge=6, le=12)
    consent: AdolescentConsent
    notes: Optional[str] = Field(default=None, max_length=2000)
    age_gate_token: str = Field(
        min_length=1,
        description="Single-use token from POST /screenings/age-gate. "
                    "Required because the Adolescent module is calibrated for "
                    "students 13-18 only; sessions can't be opened without "
                    "passing the age check.",
    )


class AgeGateRequest(BaseModel):
    """Pre-flight age check. The frontend captures 6-8 webcam frames as
    `data:image/jpeg;base64,...` URLs and posts them here. The server
    runs the from-scratch face-age estimator (UTKFace-trained) and
    either issues a short-lived gate-pass token or returns 422 with a
    refusal reason."""
    frames: List[str] = Field(min_length=1, max_length=16,
                              description="data:image/...;base64 frame URLs")


class AgeGateResponse(BaseModel):
    pass_: bool = Field(alias="pass")
    estimated_age: float
    confidence: float
    reason: str
    token: Optional[str] = None

    class Config:
        populate_by_name = True



class FramePrediction(BaseModel):
    """Per-frame face-emotion output passed back to the backend on /frame."""
    timestamp_ms: int = Field(ge=0)
    emotion: Optional[Dict[str, float]] = None
    top_emotion: Optional[str] = None
    face_detected: bool = True


class VoiceClipResult(BaseModel):
    """Backend voice-clip analysis output."""
    duration_sec: float
    paralinguistic: Dict[str, float] = Field(default_factory=dict)
    transcript: str = ""


class ConstructScore(BaseModel):
    """One construct (e.g. social_anxiety) with a 0..1 magnitude + label."""
    key: str
    label: str
    score: float = Field(ge=0.0, le=1.0)
    severity: str  # "minimal" | "mild" | "moderate" | "elevated" | "severe"
    contributing: List[str] = Field(default_factory=list)


class CounselorRecommendation(BaseModel):
    title: str
    body: str
    urgency: str  # "monitor" | "follow_up" | "refer" | "urgent"


class StudentCopingExercise(BaseModel):
    """A self-guided exercise surfaced to the student post-screening when
    the surface is opted-in. Lightweight, evidence-based prompts (paced
    breathing, cognitive reframe, gratitude). Not therapy."""
    title: str
    kind: str  # "breathing" | "reframe" | "journaling" | "psychoed"
    body: str
    target_construct: Optional[str] = None
    duration_min: int = Field(ge=1, le=60)


class CrisisFlag(BaseModel):
    triggered: bool = False
    severity: str = "none"  # "none" | "risk" | "active" | "imminent"
    reasons: List[str] = Field(default_factory=list)
    next_steps: List[str] = Field(default_factory=list)


class AdolescentResult(BaseModel):
    """Aggregate screening result.

    Decision support, not diagnosis. The system surfaces construct scores;
    the counselor decides what to do.
    """
    constructs: List[ConstructScore]
    crisis: CrisisFlag
    recommendations: List[CounselorRecommendation] = Field(default_factory=list)
    coping_exercises: List[StudentCopingExercise] = Field(default_factory=list)
    suggested_scales: List[str] = Field(default_factory=list)
    summary: str = ""


class AdolescentScreening(BaseModel):
    """Stored screening document."""
    id: str
    user_id: str
    student_pseudonym: str
    grade_level: Optional[int] = None
    consent: AdolescentConsent
    started_at: datetime
    ended_at: Optional[datetime] = None
    frames: List[FramePrediction] = Field(default_factory=list)
    voice_clips: List[VoiceClipResult] = Field(default_factory=list)
    notes: Optional[str] = None
    result: Optional[AdolescentResult] = None
    created_at: datetime


class AdolescentScreeningListItem(BaseModel):
    id: str
    student_pseudonym: str
    grade_level: Optional[int] = None
    started_at: datetime
    ended_at: Optional[datetime] = None
    overall_severity: str = "none"
    created_at: datetime


class AdolescentScreeningList(BaseModel):
    items: List[AdolescentScreeningListItem]
    total: int


class AdolescentScreeningFinalise(BaseModel):
    """Body for POST /screenings/{id}/finalise — counselor explicitly
    closes the screening, locks the result, and chooses whether to expose
    student-facing exercises."""
    notes: Optional[str] = Field(default=None, max_length=2000)
    enable_student_exercises: bool = False
