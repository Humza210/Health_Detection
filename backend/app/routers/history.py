from fastapi import APIRouter, Depends, Query

from ..models.prediction_repo import PredictionRepository
from ..schemas.prediction import HistoryResponse, PredictionRecord
from ..utils.security import get_current_user_id

router = APIRouter(prefix="/history", tags=["history"])


@router.get("", response_model=HistoryResponse)
async def list_history(
    user_id: str = Depends(get_current_user_id),
    limit: int = Query(50, ge=1, le=200),
    skip: int = Query(0, ge=0),
) -> HistoryResponse:
    repo = PredictionRepository()
    docs = await repo.list_for_user(user_id, limit=limit, skip=skip)
    total = await repo.count_for_user(user_id)
    items = [
        PredictionRecord(
            id=str(d["_id"]),
            user_id=d["user_id"],
            scores=d["scores"],
            top_label=d["top_label"],
            confidence=d["confidence"],
            created_at=d["created_at"],
        )
        for d in docs
    ]
    return HistoryResponse(items=items, total=total)
