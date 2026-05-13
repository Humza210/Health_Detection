from fastapi import APIRouter, Depends, HTTPException, Query, status

from ..models.assessment_repo import AssessmentRepository
from ..models.client_repo import ClientRepository
from ..models.session_repo import SessionRepository
from ..schemas.assessment import severity_band
from ..schemas.client import (
    AssessmentSeriesPoint,
    ClientCreate,
    ClientListResponse,
    ClientResponse,
    ClientTrendPoint,
    ClientTrendResponse,
    ClientUpdate,
)
from ..services.session_aggregator import EMOTION_LABELS
from ..utils.security import get_current_user_id

router = APIRouter(prefix="/clients", tags=["clients"])


async def _to_response(doc: dict, sessions_repo: SessionRepository, user_id: str) -> ClientResponse:
    cid = str(doc["_id"])
    return ClientResponse(
        id=cid,
        pseudonym=doc["pseudonym"],
        notes=doc.get("notes"),
        tags=doc.get("tags", []),
        session_count=await sessions_repo.count_for_client(user_id, cid),
        last_session_at=await sessions_repo.last_session_at(user_id, cid),
        created_at=doc["created_at"],
    )


@router.post("", response_model=ClientResponse, status_code=status.HTTP_201_CREATED)
async def create_client(
    payload: ClientCreate,
    user_id: str = Depends(get_current_user_id),
) -> ClientResponse:
    repo = ClientRepository()
    doc = await repo.create(
        user_id=user_id,
        pseudonym=payload.pseudonym.strip(),
        notes=payload.notes,
        tags=payload.tags,
    )
    return await _to_response(doc, SessionRepository(), user_id)


@router.get("", response_model=ClientListResponse)
async def list_clients(
    user_id: str = Depends(get_current_user_id),
    limit: int = Query(200, ge=1, le=500),
    skip: int = Query(0, ge=0),
) -> ClientListResponse:
    repo = ClientRepository()
    sessions = SessionRepository()
    docs = await repo.list_for_user(user_id, limit=limit, skip=skip)
    total = await repo.count_for_user(user_id)
    items = [await _to_response(d, sessions, user_id) for d in docs]
    return ClientListResponse(items=items, total=total)


@router.get("/{client_id}", response_model=ClientResponse)
async def get_client(
    client_id: str,
    user_id: str = Depends(get_current_user_id),
) -> ClientResponse:
    doc = await ClientRepository().get(client_id, user_id)
    if not doc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "client not found")
    return await _to_response(doc, SessionRepository(), user_id)


@router.patch("/{client_id}", response_model=ClientResponse)
async def update_client(
    client_id: str,
    payload: ClientUpdate,
    user_id: str = Depends(get_current_user_id),
) -> ClientResponse:
    fields = {k: v for k, v in payload.model_dump(exclude_none=True).items()}
    if not fields:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "no fields to update")
    repo = ClientRepository()
    doc = await repo.update(client_id, user_id, fields)
    if not doc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "client not found")
    return await _to_response(doc, SessionRepository(), user_id)


@router.delete("/{client_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_client(
    client_id: str,
    user_id: str = Depends(get_current_user_id),
) -> None:
    ok = await ClientRepository().delete(client_id, user_id)
    if not ok:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "client not found")


@router.get("/{client_id}/trend", response_model=ClientTrendResponse)
async def client_trend(
    client_id: str,
    user_id: str = Depends(get_current_user_id),
) -> ClientTrendResponse:
    """Longitudinal view: one point per past session, plus an aggregate."""
    client = await ClientRepository().get(client_id, user_id)
    if not client:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "client not found")

    sessions = await SessionRepository().list_for_client(user_id, client_id, limit=500)
    points = []
    sum_means = {lbl: 0.0 for lbl in EMOTION_LABELS}
    n_with_means = 0
    for s in sessions:
        summary = s.get("summary", {})
        means = summary.get("emotion_means") or {}
        points.append(
            ClientTrendPoint(
                session_id=str(s["_id"]),
                session_label=s["label"],
                started_at=s["started_at"],
                duration_ms=summary.get("duration_ms", 0),
                dominant_emotion=summary.get("dominant_emotion"),
                distress_pct=summary.get("distress_pct", 0.0),
                emotion_means=means,
            )
        )
        if means:
            n_with_means += 1
            for lbl in EMOTION_LABELS:
                sum_means[lbl] += float(means.get(lbl, 0.0))

    overall_means = (
        {lbl: sum_means[lbl] / n_with_means for lbl in EMOTION_LABELS}
        if n_with_means
        else {lbl: 0.0 for lbl in EMOTION_LABELS}
    )

    # assessment series for the trend overlay
    assessment_docs = await AssessmentRepository().list_for_client(user_id, client_id)
    assessment_series = [
        AssessmentSeriesPoint(
            measure=d["measure"],
            score=int(d["score"]),
            severity=severity_band(d["measure"], int(d["score"])),
            administered_at=d["administered_at"],
        )
        for d in assessment_docs
    ]

    return ClientTrendResponse(
        client_id=client_id,
        points=points,
        assessments=assessment_series,
        overall={"emotion_means": overall_means, "session_count": len(points)},
    )
