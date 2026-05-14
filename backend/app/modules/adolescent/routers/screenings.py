"""
HTTP surface for adolescent screenings.

Counselor flow:
  POST   /screenings            create + open screening
  GET    /screenings            list past screenings
  GET    /screenings/{id}       fetch one screening
  POST   /screenings/{id}/frame add a per-frame face prediction (idem
                                /predict on Telehealth — same blob in,
                                appended to the screening)
  POST   /screenings/{id}/voice upload a voice clip; runs Whisper + the
                                paralinguistic stub, appends to screening
  POST   /screenings/{id}/finalise compute the result and lock
  DELETE /screenings/{id}       erase the screening
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from ....config import get_settings
from ....utils.security import get_current_user_id
from ...telehealth import NAME as _TELEHEALTH_NAME  # noqa: F401  (proves module independence)
from ..schemas.screening import (
    AdolescentResult,
    AdolescentScreening,
    AdolescentScreeningCreate,
    AdolescentScreeningFinalise,
    AdolescentScreeningList,
    AdolescentScreeningListItem,
    AgeGateRequest,
    AgeGateResponse,
    FramePrediction,
    VoiceClipResult,
)
from ..services import age_gate
from ..services.face_temporal import analyse_face_sequence
from ..services.result_composer import compose
from ..services.screening_repo import ScreeningRepository
from ..services.voice_paralinguistic import analyse_voice_clip

router = APIRouter(prefix="/screenings", tags=["adolescent"])

_MAX_FRAMES = 1200  # 10 min @ 0.5 Hz with margin


@router.post("/age-gate", response_model=AgeGateResponse)
async def run_age_gate(
    payload: AgeGateRequest,
    user_id: str = Depends(get_current_user_id),
) -> AgeGateResponse:
    """Pre-flight age check. The Adolescent module is calibrated for
    13-18; sessions for users outside that band are refused at the
    door rather than scored against an out-of-distribution profile.

    Returns 200 with `pass=true` + a token on success, or 200 with
    `pass=false` + a refusal `reason` on failure. The frontend uses
    the reason to render an age-appropriate refusal message. The
    token must be included in the body of POST /screenings."""
    decision = age_gate.evaluate(payload.frames)
    return AgeGateResponse(
        **{
            "pass": decision.pass_,
            "estimated_age": round(decision.estimated_age, 1),
            "confidence": round(decision.confidence, 3),
            "reason": decision.reason,
            "token": decision.token,
        }
    )


def _to_response(d: dict) -> AdolescentScreening:
    return AdolescentScreening(
        id=str(d["_id"]),
        user_id=d["user_id"],
        student_pseudonym=d["student_pseudonym"],
        grade_level=d.get("grade_level"),
        consent={
            k: v for k, v in (d.get("consent") or {}).items()
            if k in {"guardian_consent", "student_assent",
                     "counselor_attestation", "jurisdiction"}
        },
        started_at=d["started_at"],
        ended_at=d.get("ended_at"),
        frames=d.get("frames", []),
        voice_clips=d.get("voice_clips", []),
        notes=d.get("notes"),
        result=AdolescentResult(**d["result"]) if d.get("result") else None,
        created_at=d["created_at"],
    )


@router.post("", response_model=AdolescentScreening, status_code=status.HTTP_201_CREATED)
async def create_screening(
    payload: AdolescentScreeningCreate,
    user_id: str = Depends(get_current_user_id),
) -> AdolescentScreening:
    c = payload.consent
    if not (c.guardian_consent and c.student_assent and c.counselor_attestation):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "All three consents (guardian, student, counselor) are required "
            "before an adolescent screening can begin.",
        )
    if not age_gate.consume_token(payload.age_gate_token):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Age gate not passed. Run POST /screenings/age-gate first and "
            "include the returned token in the create-screening payload.",
        )
    repo = ScreeningRepository()
    doc = await repo.create(
        user_id=user_id,
        student_pseudonym=payload.student_pseudonym.strip(),
        grade_level=payload.grade_level,
        consent=payload.consent.model_dump(),
        notes=payload.notes,
    )
    return _to_response(doc)


@router.get("", response_model=AdolescentScreeningList)
async def list_screenings(
    user_id: str = Depends(get_current_user_id),
    limit: int = Query(50, ge=1, le=200),
    skip: int = Query(0, ge=0),
) -> AdolescentScreeningList:
    repo = ScreeningRepository()
    docs = await repo.list_for_user(user_id, limit=limit, skip=skip)
    total = await repo.count_for_user(user_id)
    items = [
        AdolescentScreeningListItem(
            id=str(d["_id"]),
            student_pseudonym=d["student_pseudonym"],
            grade_level=d.get("grade_level"),
            started_at=d["started_at"],
            ended_at=d.get("ended_at"),
            overall_severity=(d.get("result") or {}).get("crisis", {}).get("severity")
                              or _max_severity(d.get("result") or {}),
            created_at=d["created_at"],
        )
        for d in docs
    ]
    return AdolescentScreeningList(items=items, total=total)


def _max_severity(result: dict) -> str:
    if not result:
        return "none"
    constructs = result.get("constructs") or []
    order = ("severe", "elevated", "moderate", "mild", "minimal", "none")
    for sev in order:
        if any(c.get("severity") == sev for c in constructs):
            return sev
    return "none"


@router.get("/{screening_id}", response_model=AdolescentScreening)
async def get_screening(
    screening_id: str,
    user_id: str = Depends(get_current_user_id),
) -> AdolescentScreening:
    repo = ScreeningRepository()
    d = await repo.get(screening_id, user_id)
    if not d:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "screening not found")
    return _to_response(d)


@router.post("/{screening_id}/frame", response_model=AdolescentScreening)
async def append_frame(
    screening_id: str,
    frame: FramePrediction,
    user_id: str = Depends(get_current_user_id),
) -> AdolescentScreening:
    repo = ScreeningRepository()
    d = await repo.get(screening_id, user_id)
    if not d:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "screening not found")
    if d.get("ended_at"):
        raise HTTPException(status.HTTP_409_CONFLICT, "screening already finalised")
    if len(d.get("frames", [])) >= _MAX_FRAMES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"too many frames (max {_MAX_FRAMES})")
    updated = await repo.append_frame(screening_id, user_id, frame.model_dump())
    return _to_response(updated)


@router.post("/{screening_id}/voice", response_model=AdolescentScreening)
async def append_voice(
    screening_id: str,
    audio: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
) -> AdolescentScreening:
    """Upload a short voice prompt response. Audio bytes are read, run
    through Whisper + the paralinguistic stub, and discarded — only the
    transcript and feature vector are persisted on the screening."""
    settings = get_settings()
    if not settings.enable_transcription:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Voice analysis requires server-side transcription. Set "
            "ENABLE_TRANSCRIPTION=true or use a larger instance.",
        )
    repo = ScreeningRepository()
    d = await repo.get(screening_id, user_id)
    if not d:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "screening not found")
    if d.get("ended_at"):
        raise HTTPException(status.HTTP_409_CONFLICT, "screening already finalised")

    if audio.content_type not in {
        "audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg",
        "audio/wav", "audio/x-wav", "audio/flac",
    }:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "unsupported audio type")

    raw = await audio.read()
    if not raw:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "empty audio upload")
    if len(raw) > settings.max_audio_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"audio too large (max {settings.max_audio_bytes // (1024 * 1024)} MB)")

    out = analyse_voice_clip(raw)
    if out is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            "voice analysis service is currently unavailable")
    clip = VoiceClipResult(
        duration_sec=out.duration_sec,
        paralinguistic=out.features,
        transcript=out.transcript,
    ).model_dump()
    # Stash the raw construct projection alongside the public schema so the
    # finalise step can fuse without re-running the stub.
    clip["_construct_scores"] = out.construct_scores
    clip["_captured_at"] = datetime.now(timezone.utc)
    # Phase B-1: persist the spectrogram provenance so the future
    # CNN-LSTM head (B-3) can be A/B'd against the stub without
    # re-uploading audio.
    clip["_feature_backend"] = out.feature_backend
    clip["_log_mel_shape"] = list(out.log_mel_shape) if out.log_mel_shape else []
    clip["_log_mel_summary"] = out.log_mel_summary
    updated = await repo.append_voice_clip(screening_id, user_id, clip)
    return _to_response(updated)


@router.post("/{screening_id}/finalise", response_model=AdolescentScreening)
async def finalise(
    screening_id: str,
    payload: AdolescentScreeningFinalise,
    user_id: str = Depends(get_current_user_id),
) -> AdolescentScreening:
    repo = ScreeningRepository()
    d = await repo.get(screening_id, user_id)
    if not d:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "screening not found")

    face = analyse_face_sequence(d.get("frames", []))
    # Re-hydrate voice outputs from stored construct scores rather than
    # re-running Whisper.
    from ..services.voice_paralinguistic import VoiceParalinguisticOutput
    voices = []
    for v in d.get("voice_clips", []):
        voices.append(VoiceParalinguisticOutput(
            duration_sec=v.get("duration_sec", 0.0),
            transcript=v.get("transcript", ""),
            features=v.get("paralinguistic", {}),
            construct_scores=v.get("_construct_scores", {}),
        ))

    result = compose(
        face=face,
        voices=voices,
        enable_student_exercises=payload.enable_student_exercises,
    )
    updated = await repo.finalise(
        screening_id, user_id, result=result, notes=payload.notes,
    )
    return _to_response(updated)


@router.delete("/{screening_id}", status_code=status.HTTP_204_NO_CONTENT,
                response_model=None)
async def delete_screening(
    screening_id: str,
    user_id: str = Depends(get_current_user_id),
) -> None:
    repo = ScreeningRepository()
    ok = await repo.delete(screening_id, user_id)
    if not ok:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "screening not found")
