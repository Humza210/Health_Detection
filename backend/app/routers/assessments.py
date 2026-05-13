from fastapi import APIRouter, Depends, HTTPException, status

from ..models.assessment_repo import AssessmentRepository
from ..models.client_repo import ClientRepository
from ..schemas.assessment import (
    AssessmentCreate,
    AssessmentListResponse,
    AssessmentResponse,
    severity_band,
)
from ..utils.security import get_current_user_id

router = APIRouter(prefix="/assessments", tags=["assessments"])


def _to_response(doc: dict) -> AssessmentResponse:
    return AssessmentResponse(
        id=str(doc["_id"]),
        client_id=doc["client_id"],
        measure=doc["measure"],
        score=int(doc["score"]),
        severity=severity_band(doc["measure"], int(doc["score"])),
        administered_at=doc["administered_at"],
        notes=doc.get("notes"),
        created_at=doc["created_at"],
    )


@router.post("", response_model=AssessmentResponse, status_code=status.HTTP_201_CREATED)
async def create_assessment(
    payload: AssessmentCreate,
    user_id: str = Depends(get_current_user_id),
) -> AssessmentResponse:
    # verify the client belongs to this clinician
    existing = await ClientRepository().get(payload.client_id, user_id)
    if not existing:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "client_id not found for this user")

    doc = await AssessmentRepository().create(
        user_id=user_id,
        client_id=payload.client_id,
        measure=payload.measure,
        score=int(payload.score),
        administered_at=payload.administered_at,
        notes=payload.notes,
    )
    return _to_response(doc)


@router.get("", response_model=AssessmentListResponse)
async def list_assessments(
    client_id: str,
    user_id: str = Depends(get_current_user_id),
) -> AssessmentListResponse:
    # confirm the client belongs to the requester before listing
    existing = await ClientRepository().get(client_id, user_id)
    if not existing:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "client not found")

    docs = await AssessmentRepository().list_for_client(user_id, client_id)
    items = [_to_response(d) for d in docs]
    return AssessmentListResponse(items=items, total=len(items))


@router.delete("/{assessment_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_assessment(
    assessment_id: str,
    user_id: str = Depends(get_current_user_id),
) -> None:
    ok = await AssessmentRepository().delete(assessment_id, user_id)
    if not ok:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "assessment not found")
