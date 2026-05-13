from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from ..config import get_settings
from ..models.prediction_repo import PredictionRepository
from ..schemas.prediction import (
    EmotionScores,
    IndicatorScores,
    PredictionResponse,
)
from ..services.descriptions import describe
from ..services.inference import predict_from_bytes
from ..utils.algorithms import SlidingWindowRateLimiter
from ..utils.security import get_current_user_id

router = APIRouter(prefix="/predict", tags=["predict"])

# 60 predictions per minute per user — enough headroom for a 2-second
# webcam sample rate (= 30 req/min) plus the user's own manual prompts.
_limiter = SlidingWindowRateLimiter(limit=60, window_sec=60.0)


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
        result = predict_from_bytes(raw)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    emotion = result.emotion
    indicators = result.indicators

    top_emotion = max(emotion, key=emotion.get) if emotion else None
    emotion_confidence = float(emotion[top_emotion]) if (emotion and top_emotion) else None
    top_indicator = max(indicators, key=indicators.get)
    indicator_confidence = float(indicators[top_indicator])
    description = describe(emotion, indicators, result.face_detected)

    repo = PredictionRepository()
    saved = await repo.insert(
        user_id=user_id,
        emotion=emotion,
        indicators=indicators,
        top_emotion=top_emotion,
        emotion_confidence=emotion_confidence,
        top_indicator=top_indicator,
        indicator_confidence=indicator_confidence,
        description=description,
        face_detected=result.face_detected,
    )

    return PredictionResponse(
        id=str(saved["_id"]),
        emotion=EmotionScores(**emotion) if emotion else None,
        top_emotion=top_emotion,
        emotion_confidence=emotion_confidence,
        indicators=IndicatorScores(**indicators),
        top_indicator=top_indicator,
        indicator_confidence=indicator_confidence,
        description=description,
        face_detected=result.face_detected,
        created_at=saved.get("created_at", datetime.now(timezone.utc)),
    )
