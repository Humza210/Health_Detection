from fastapi import APIRouter, Depends, Query  # noqa: F401

from ..models.prediction_repo import PredictionRepository
from ..schemas.prediction import HistoryResponse, PredictionRecord
from ..utils.security import get_current_user_id

router = APIRouter(prefix="/history", tags=["history"])


def _coerce_legacy(d: dict) -> dict:
    """Old records (pre 7-class refactor) used `scores`/`top_label`/`confidence`.
    Surface them under the new field names so the frontend can render uniformly."""
    if "indicators" not in d and "scores" in d:
        d["indicators"] = d["scores"]
    if "top_indicator" not in d and "top_label" in d:
        d["top_indicator"] = d["top_label"]
    if "indicator_confidence" not in d and "confidence" in d:
        d["indicator_confidence"] = d["confidence"]
    return d


@router.get("", response_model=HistoryResponse)
async def list_history(
    user_id: str = Depends(get_current_user_id),
    limit: int = Query(50, ge=1, le=200),
    skip: int = Query(0, ge=0),
) -> HistoryResponse:
    repo = PredictionRepository()
    docs = await repo.list_for_user(user_id, limit=limit, skip=skip)
    total = await repo.count_for_user(user_id)
    items = []
    for d in docs:
        d = _coerce_legacy(d)
        items.append(
            PredictionRecord(
                id=str(d["_id"]),
                user_id=d["user_id"],
                emotion=d.get("emotion"),
                indicators=d["indicators"],
                top_emotion=d.get("top_emotion"),
                top_indicator=d["top_indicator"],
                indicator_confidence=d["indicator_confidence"],
                description=d.get("description"),
                created_at=d["created_at"],
            )
        )
    return HistoryResponse(items=items, total=total)
