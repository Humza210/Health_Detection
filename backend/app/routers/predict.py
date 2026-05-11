from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from ..config import get_settings
from ..models.prediction_repo import PredictionRepository
from ..schemas.prediction import PredictionResponse, PredictionScores
from ..services.inference import predict_from_bytes
from ..utils.algorithms import SlidingWindowRateLimiter
from ..utils.security import get_current_user_id

router = APIRouter(prefix="/predict", tags=["predict"])

# 20 predictions per minute per user — enough for live webcam, prevents abuse.
_limiter = SlidingWindowRateLimiter(limit=20, window_sec=60.0)


@router.post("", response_model=PredictionResponse, status_code=status.HTTP_201_CREATED)
async def predict(
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
) -> PredictionResponse:
    if not _limiter.allow(user_id):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Rate limit exceeded")

    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Unsupported image type")

    raw = await file.read()
    if not raw:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty upload")
    if len(raw) > get_settings().max_upload_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Image too large")

    try:
        scores, face_detected = predict_from_bytes(raw)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    top_label = max(scores, key=scores.get)
    confidence = float(scores[top_label])

    repo = PredictionRepository()
    saved = await repo.insert(
        user_id=user_id,
        scores=scores,
        top_label=top_label,
        confidence=confidence,
        face_detected=face_detected,
    )

    return PredictionResponse(
        id=str(saved["_id"]),
        scores=PredictionScores(**scores),
        top_label=top_label,
        confidence=confidence,
        face_detected=face_detected,
        created_at=saved.get("created_at", datetime.now(timezone.utc)),
    )
