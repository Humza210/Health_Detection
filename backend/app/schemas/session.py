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


class SessionConsent(BaseModel):
    """Per-session recording-consent attestation.

    Compliance:
    * `recording_consent` — patient agreed to webcam capture (BIPA, HIPAA-aligned)
    * `audio_consent` — patient agreed to audio recording (state two-party laws
      including IL 720 ILCS 5/14-2, CA Penal Code §632, MA, PA, MD, etc.)
    * `clinician_attestation` — clinician attests responsibility for obtaining
      informed consent under HIPAA + state law in the patient's jurisdiction

    The clinician records this once per session; the system refuses to start
    audio capture without at least the recording + audio consent flags.
    """
    recording_consent: bool = False
    audio_consent: bool = False
    clinician_attestation: bool = False
    jurisdiction: Optional[str] = Field(
        default=None, max_length=80,
        description="e.g. 'US-IL', 'US-CA' — recorded for audit",
    )


class TranscriptSegmentOut(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str


class RiskHitOut(BaseModel):
    phrase: str
    category: str
    severity: int = Field(ge=0, le=4)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    context: str


class RiskScanOut(BaseModel):
    """C-SSRS-aligned risk-language scan over the transcript. Populated
    automatically when a transcript is created/updated."""
    hits: List[RiskHitOut] = Field(default_factory=list)
    by_category: Dict[str, int] = Field(default_factory=dict)
    overall_severity: int = Field(ge=0, le=4, default=0)
    overall_label: str = "none"


class SessionTranscript(BaseModel):
    """Time-aligned STT output for a session — server-stored, PHI."""
    language: str
    duration_sec: float
    model: str
    segments: List[TranscriptSegmentOut]
    transcribed_at: datetime
    risk: Optional[RiskScanOut] = None


class SessionSummary(BaseModel):
    """Aggregate stats — computed server-side at session end."""
    duration_ms: int
    frame_count: int
    face_detected_pct: float = Field(ge=0.0, le=1.0)
    dominant_emotion: Optional[str] = None
    emotion_means: Dict[str, float] = Field(default_factory=dict)
    emotion_transitions: int = Field(
        ge=0,
        description="HMM/Viterbi-smoothed transition count — noisy single-frame "
        "flickers are absorbed, so this reflects clinically-meaningful affect "
        "shifts rather than classifier jitter.",
    )
    emotion_transitions_raw: int = Field(
        default=0, ge=0,
        description="Unsmoothed per-frame transition count (legacy / debug).",
    )
    dominant_emotion_smoothed: Optional[str] = Field(
        default=None,
        description="Most common state in the Viterbi-smoothed sequence. May "
        "differ from `dominant_emotion` (which is the highest mean score) when "
        "one emotion sustains long runs but never reaches the highest peak.",
    )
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
    consent: Optional[SessionConsent] = None
    started_at: datetime
    ended_at: datetime
    frames: List[SessionFrame]


class SessionPatch(BaseModel):
    """Fields a pre-created draft session can have updated on finalize.

    Used by the pre-create-then-finalize flow that backs live risk
    surveillance: the session is created at recording start (so the
    WebSocket has a target session_id) and finalized when the clinician
    clicks Save in the review phase.
    """
    label: Optional[str] = Field(default=None, min_length=1, max_length=120)
    notes: Optional[str] = Field(default=None, max_length=2000)
    ended_at: Optional[datetime] = None
    frames: Optional[List[SessionFrame]] = None


class SessionResponse(BaseModel):
    id: str
    user_id: str
    label: str
    notes: Optional[str] = None
    client_id: Optional[str] = None
    consent: Optional[SessionConsent] = None
    started_at: datetime
    ended_at: datetime
    frames: List[SessionFrame]
    summary: SessionSummary
    note_draft: Optional[str] = None
    note_final: Optional[str] = None
    note_draft_at: Optional[datetime] = None
    note_final_at: Optional[datetime] = None
    transcript: Optional[SessionTranscript] = None
    created_at: datetime
    is_draft: Optional[bool] = None


class NoteUpdate(BaseModel):
    """Body for PATCH /sessions/{id}/note — therapist saves their edits."""
    note_final: str = Field(min_length=1, max_length=20_000)


class SessionListItem(BaseModel):
    """Lightweight record for the sessions index page (no frame array)."""
    id: str
    label: str
    client_id: Optional[str] = None
    started_at: datetime
    ended_at: datetime
    summary: SessionSummary
    has_transcript: bool = False
    created_at: datetime


class SessionListResponse(BaseModel):
    items: List[SessionListItem]
    total: int
