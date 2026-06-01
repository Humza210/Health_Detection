from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response

from ..models.client_repo import ClientRepository
from ..models.session_repo import SessionRepository
from ..services.pdf_report import render_session_pdf
from datetime import datetime, timezone

from fastapi import UploadFile, File

from ..config import get_settings
from ..schemas.session import (
    NoteUpdate,
    SessionConsent,
    SessionCreate,
    SessionListItem,
    SessionListResponse,
    SessionResponse,
    SessionSummary,
    SessionTranscript,
    TranscriptSegmentOut,
)
from ..services.note_drafter import NoteDrafterError, generate_note_draft
from ..services.risk_scanner import scan as scan_risk
from ..services.session_aggregator import summarise
from ..services.transcriber import TranscriberError, transcribe_audio
from ..utils.security import get_current_user_id

router = APIRouter(prefix="/sessions", tags=["sessions"])

MAX_FRAMES_PER_SESSION = 1800   # 1 hr at 0.5 Hz — generous upper bound


@router.get("/config")
async def sessions_config() -> dict:
    """Lightweight feature flags the frontend reads at page load.

    Lets the SessionRecord page hide the audio toggle when transcription
    is disabled at deploy-time (e.g. for memory-constrained instances).
    """
    settings = get_settings()
    return {
        "transcription_enabled": bool(settings.enable_transcription),
        "whisper_model": settings.whisper_model,
        "max_audio_seconds": settings.max_audio_seconds,
    }


@router.post("", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
async def create_session(
    payload: SessionCreate,
    user_id: str = Depends(get_current_user_id),
) -> SessionResponse:
    """Persist a completed session. Frames are computed client-side by
    calling /predict for each captured webcam image, then batched here."""
    if not payload.frames:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "session has no frames")
    if len(payload.frames) > MAX_FRAMES_PER_SESSION:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"too many frames (max {MAX_FRAMES_PER_SESSION})",
        )

    duration_ms = int((payload.ended_at - payload.started_at).total_seconds() * 1000)
    if duration_ms < 0:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "ended_at is before started_at")

    # Verify the client (if any) belongs to this clinician — prevents cross-user references.
    if payload.client_id:
        existing = await ClientRepository().get(payload.client_id, user_id)
        if not existing:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "client_id not found for this user")

    frames_as_dicts = [f.model_dump() for f in payload.frames]
    summary = summarise(frames_as_dicts, duration_ms=duration_ms)

    consent_dict = payload.consent.model_dump() if payload.consent else None
    if consent_dict:
        consent_dict["attested_at"] = datetime.now(timezone.utc)

    repo = SessionRepository()
    saved = await repo.create(
        user_id=user_id,
        label=payload.label,
        notes=payload.notes,
        client_id=payload.client_id,
        started_at=payload.started_at,
        ended_at=payload.ended_at,
        frames=frames_as_dicts,
        summary=summary,
        consent=consent_dict,
    )

    return _to_response(saved)


@router.get("", response_model=SessionListResponse)
async def list_sessions(
    user_id: str = Depends(get_current_user_id),
    limit: int = Query(50, ge=1, le=200),
    skip: int = Query(0, ge=0),
    client_id: Optional[str] = Query(default=None, description="filter by client"),
) -> SessionListResponse:
    repo = SessionRepository()
    if client_id:
        docs = await repo.list_for_client(user_id, client_id, limit=limit, skip=skip)
        total = await repo.count_for_client(user_id, client_id)
    else:
        docs = await repo.list_for_user(user_id, limit=limit, skip=skip)
        total = await repo.count_for_user(user_id)
    items = [
        SessionListItem(
            id=str(d["_id"]),
            label=d["label"],
            client_id=d.get("client_id"),
            started_at=d["started_at"],
            ended_at=d["ended_at"],
            summary=SessionSummary(**d["summary"]),
            has_transcript=bool(d.get("transcript")),
            created_at=d["created_at"],
        )
        for d in docs
    ]
    return SessionListResponse(items=items, total=total)


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: str,
    user_id: str = Depends(get_current_user_id),
) -> SessionResponse:
    repo = SessionRepository()
    d = await repo.get(session_id, user_id)
    if not d:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")
    return _to_response(d)


def _to_response(d: dict) -> SessionResponse:
    consent_raw = d.get("consent")
    consent = None
    if consent_raw:
        # strip the audit-only `attested_at` field — Pydantic SessionConsent
        # doesn't know about it
        consent = SessionConsent(**{
            k: v for k, v in consent_raw.items()
            if k in {"recording_consent", "audio_consent",
                     "clinician_attestation", "jurisdiction"}
        })
    transcript_raw = d.get("transcript")
    transcript = SessionTranscript(**transcript_raw) if transcript_raw else None
    return SessionResponse(
        id=str(d["_id"]),
        user_id=d["user_id"],
        label=d["label"],
        notes=d.get("notes"),
        client_id=d.get("client_id"),
        consent=consent,
        started_at=d["started_at"],
        ended_at=d["ended_at"],
        frames=d.get("frames", []),
        summary=SessionSummary(**d["summary"]),
        note_draft=d.get("note_draft"),
        note_final=d.get("note_final"),
        note_draft_at=d.get("note_draft_at"),
        note_final_at=d.get("note_final_at"),
        transcript=transcript,
        created_at=d["created_at"],
    )


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    user_id: str = Depends(get_current_user_id),
) -> None:
    repo = SessionRepository()
    ok = await repo.delete(session_id, user_id)
    if not ok:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")


@router.post("/{session_id}/note-draft", response_model=SessionResponse)
async def create_note_draft(
    session_id: str,
    user_id: str = Depends(get_current_user_id),
) -> SessionResponse:
    """Generate a SOAP-format clinical note draft via Claude.

    Replaces any previous draft. The therapist's edits (saved via
    PATCH /sessions/{id}/note) are not overwritten — they live in
    note_final.
    """
    repo = SessionRepository()
    d = await repo.get(session_id, user_id)
    if not d:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")
    try:
        draft = generate_note_draft(d)
    except NoteDrafterError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    updated = await repo.set_note(session_id, user_id, note_draft=draft)
    return _to_response(updated)


@router.patch("/{session_id}/note", response_model=SessionResponse)
async def update_note_final(
    session_id: str,
    payload: NoteUpdate,
    user_id: str = Depends(get_current_user_id),
) -> SessionResponse:
    """Save the therapist's edited / final version of the note."""
    repo = SessionRepository()
    d = await repo.get(session_id, user_id)
    if not d:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")
    updated = await repo.set_note(session_id, user_id, note_final=payload.note_final)
    return _to_response(updated)


@router.post("/{session_id}/transcribe", response_model=SessionResponse)
async def transcribe_session(
    session_id: str,
    audio: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
) -> SessionResponse:
    """Upload session audio, run local Whisper STT, store the transcript.

    Compliance-gated:
    * The session must have audio_consent + recording_consent attested at
      session creation. Without those, we refuse to transcribe — audio
      capture in two-party-consent jurisdictions (IL, CA, MA, MD, etc.)
      without explicit patient consent is a criminal offence in IL
      (720 ILCS 5/14-2). We do not relax this server-side.
    * Raw audio bytes are read once, passed to the transcriber, and never
      written to long-term storage. Only the transcript (text + segment
      timings) is persisted to MongoDB.
    """
    settings = get_settings()
    if not settings.enable_transcription:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "transcription is disabled on this deployment. "
            "Set ENABLE_TRANSCRIPTION=true and bump the backend instance "
            "to basic-s (2 GB RAM) or larger to enable it.",
        )

    repo = SessionRepository()
    doc = await repo.get(session_id, user_id)
    if not doc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")

    consent = doc.get("consent") or {}
    if not consent.get("audio_consent") or not consent.get("recording_consent"):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "audio transcription requires patient consent for both recording "
            "and audio capture (see SessionConsent) — refuse to transcribe.",
        )

    if audio.content_type not in {
        "audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg",
        "audio/wav", "audio/x-wav", "audio/flac",
    }:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "unsupported audio type")

    raw = await audio.read()
    if not raw:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "empty audio upload")
    if len(raw) > settings.max_audio_bytes:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"audio too large (max {settings.max_audio_bytes // (1024 * 1024)} MB)",
        )

    try:
        result = transcribe_audio(raw)
    except TranscriberError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    if result.duration_sec > settings.max_audio_seconds:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"audio longer than {settings.max_audio_seconds // 60} min — refused",
        )

    full_text = " ".join(s.text for s in result.segments).strip()
    risk = scan_risk(full_text)

    transcript_dict = {
        "language": result.language,
        "duration_sec": result.duration_sec,
        "model": result.model,
        "segments": [
            {"start": s.start, "end": s.end, "text": s.text}
            for s in result.segments
        ],
        "transcribed_at": datetime.now(timezone.utc),
        "risk": risk.to_dict(),
    }
    saved = await repo.set_transcript(session_id, user_id, transcript_dict)
    return _to_response(saved)


@router.post("/{session_id}/transcribe-chunk")
async def transcribe_chunk(
    session_id: str,
    audio: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
) -> dict:
    """Lightweight per-chunk transcription for live risk surveillance.

    Differs from POST /transcribe in three ways:
      * Returns transcript segments directly to the caller as JSON
        (no persistence to the session record).
      * Caps each chunk to a small max byte budget — designed for
        ~5 s windows from the streaming-risk frontend, not whole
        sessions.
      * Same consent gate as /transcribe (audio + recording).

    The streaming-risk WebSocket consumes the returned segments and
    runs them through StreamingRiskScan. The full-session blob from
    the existing MediaRecorder still goes to /transcribe at session
    end for the canonical post-session transcript.
    """
    settings = get_settings()
    if not settings.enable_transcription:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "transcription is disabled on this deployment.",
        )

    repo = SessionRepository()
    doc = await repo.get(session_id, user_id)
    if not doc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")

    consent = doc.get("consent") or {}
    if not consent.get("audio_consent") or not consent.get("recording_consent"):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "audio transcription requires audio_consent + recording_consent.",
        )

    if audio.content_type not in {
        "audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg",
        "audio/wav", "audio/x-wav", "audio/flac",
    }:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "unsupported audio type")

    raw = await audio.read()
    if not raw:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "empty audio chunk")

    # Cap a single chunk at 4 MB — ~30 s of 16 kHz opus at 96 kbps. The
    # frontend chunker uses 5 s windows, so this gives 6x headroom.
    _MAX_CHUNK_BYTES = 4 * 1024 * 1024
    if len(raw) > _MAX_CHUNK_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"chunk too large (max {_MAX_CHUNK_BYTES // 1024} KB)",
        )

    try:
        result = transcribe_audio(raw)
    except TranscriberError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    return {
        "language": result.language,
        "duration_sec": result.duration_sec,
        "segments": [
            {"start": s.start, "end": s.end, "text": s.text}
            for s in result.segments
        ],
    }


@router.delete("/{session_id}/transcript", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session_transcript(
    session_id: str,
    user_id: str = Depends(get_current_user_id),
) -> None:
    """Right-to-erasure: remove the stored transcript from the session.

    The clinician (or, by clinician's action on behalf of the patient)
    can purge a transcript without deleting the rest of the session
    record (frames, summary, notes remain).
    """
    repo = SessionRepository()
    doc = await repo.get(session_id, user_id)
    if not doc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")
    await repo.delete_transcript(session_id, user_id)


@router.get("/{session_id}/pdf")
async def session_pdf(
    session_id: str,
    user_id: str = Depends(get_current_user_id),
) -> Response:
    """Render the session report as a PDF download."""
    repo = SessionRepository()
    d = await repo.get(session_id, user_id)
    if not d:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")
    pdf_bytes = render_session_pdf(d)
    safe_label = "".join(c for c in d.get("label", "session") if c.isalnum() or c in "._- ")
    filename = f"agileworld-{safe_label or 'session'}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
