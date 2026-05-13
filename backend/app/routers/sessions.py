from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response

from ..models.client_repo import ClientRepository
from ..models.session_repo import SessionRepository
from ..services.pdf_report import render_session_pdf
from ..schemas.session import (
    NoteUpdate,
    SessionCreate,
    SessionListItem,
    SessionListResponse,
    SessionResponse,
    SessionSummary,
)
from ..services.note_drafter import NoteDrafterError, generate_note_draft
from ..services.session_aggregator import summarise
from ..utils.security import get_current_user_id

router = APIRouter(prefix="/sessions", tags=["sessions"])

MAX_FRAMES_PER_SESSION = 1800   # 1 hr at 0.5 Hz — generous upper bound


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
    )

    return SessionResponse(
        id=str(saved["_id"]),
        user_id=saved["user_id"],
        label=saved["label"],
        notes=saved.get("notes"),
        client_id=saved.get("client_id"),
        started_at=saved["started_at"],
        ended_at=saved["ended_at"],
        frames=payload.frames,
        summary=SessionSummary(**saved["summary"]),
        note_draft=saved.get("note_draft"),
        note_final=saved.get("note_final"),
        note_draft_at=saved.get("note_draft_at"),
        note_final_at=saved.get("note_final_at"),
        created_at=saved["created_at"],
    )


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
    return SessionResponse(
        id=str(d["_id"]),
        user_id=d["user_id"],
        label=d["label"],
        notes=d.get("notes"),
        client_id=d.get("client_id"),
        started_at=d["started_at"],
        ended_at=d["ended_at"],
        frames=d.get("frames", []),
        summary=SessionSummary(**d["summary"]),
        note_draft=d.get("note_draft"),
        note_final=d.get("note_final"),
        note_draft_at=d.get("note_draft_at"),
        note_final_at=d.get("note_final_at"),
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
