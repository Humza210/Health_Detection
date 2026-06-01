"""
Neuro screens router — Phase A.3.

Phase A.1 shipped the scaffold + training notebook.
Phase A.3 (this revision) lights up POST /screens/voice — loads the
trained PD voice ensemble (MLP + XGBoost classifier + XGBoost
regressor) and serves predictions on uploaded audio.

The endpoint is **decision support, not a diagnosis** — every
response carries a disclaimer routing the patient to a licensed
neurologist for confirmation.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from ....utils.security import get_current_user_id
from ..services.pd_voice import analyse_voice_clip

log = logging.getLogger(__name__)

router = APIRouter(prefix="/screens", tags=["neuro"])


_ACCEPTED_AUDIO_TYPES = {
    "audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg",
    "audio/wav", "audio/x-wav", "audio/flac",
}
_MAX_CLIP_BYTES = 8 * 1024 * 1024   # 8 MB — ~60 s at 96 kbps opus


@router.get("", summary="Planned API for neuro screens")
async def list_endpoints() -> dict:
    """Module surface — Phase A.3 lights up /voice; /face and /fuse follow."""
    return {
        "phase": "A.3",
        "status": "voice head live",
        "endpoints": [
            {
                "method": "POST",
                "path":   "/api/v1/neuro/screens/voice",
                "status": "live",
                "description": (
                    "Single audio clip -> PD-probability + UPDRS-III "
                    "item-18 severity + clinical band. Ensemble of "
                    "MLP + XGBoost trained on UCI Little + UCI "
                    "Telemonitoring + Kaggle Sakar 2018 (~325 unique "
                    "subjects). 5-fold subject-disjoint CV AUC "
                    "0.978 +/- 0.009."
                ),
            },
            {"method": "POST", "path": "/api/v1/neuro/screens/face",
             "status": "planned", "description": "Phase A.4 — facial-expressivity (hypomimia) head."},
            {"method": "POST", "path": "/api/v1/neuro/screens/fuse",
             "status": "planned", "description": "Phase A.5 — multimodal late fusion."},
        ],
    }


@router.post("/voice", summary="PD voice screen (adjunctive)")
async def screen_voice(
    audio: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
) -> dict:
    """Run the PD voice ensemble on an uploaded audio clip.

    Adjunctive screening only — every response carries an explicit
    disclaimer. The clinician must confirm with a licensed
    neurologist. Audio is processed in-memory and never persisted.
    """
    if audio.content_type not in _ACCEPTED_AUDIO_TYPES:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"unsupported audio type: {audio.content_type!r}",
        )

    raw = await audio.read()
    if not raw:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "empty audio upload")
    if len(raw) > _MAX_CLIP_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"clip too large (max {_MAX_CLIP_BYTES // (1024 * 1024)} MB)",
        )

    result = analyse_voice_clip(raw)
    if result is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "PD voice model unavailable — checkpoints missing or "
            "audio decoder failed. See server logs.",
        )
    return result.to_dict()
