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

from typing import Optional

from ....utils.security import get_current_user_id
from ..services.pd_face import analyse_face_clip
from ..services.pd_fusion import analyse_multimodal
from ..services.pd_voice import analyse_voice_clip

log = logging.getLogger(__name__)

router = APIRouter(prefix="/screens", tags=["neuro"])


_ACCEPTED_AUDIO_TYPES = {
    "audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg",
    "audio/wav", "audio/x-wav", "audio/flac",
}
_ACCEPTED_VIDEO_TYPES = {
    "video/webm", "video/mp4", "video/quicktime", "video/x-matroska",
}
_MAX_CLIP_BYTES = 8 * 1024 * 1024     # 8 MB — ~60 s of audio at 96 kbps opus
_MAX_VIDEO_BYTES = 32 * 1024 * 1024   # 32 MB — ~30 s of 720p webcam at sane bitrate


@router.get("", summary="Planned API for neuro screens")
async def list_endpoints() -> dict:
    """Module surface — voice, face, and multimodal fusion all live."""
    return {
        "phase": "A.5",
        "status": "voice + face + fusion live",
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
            {
                "method": "POST",
                "path":   "/api/v1/neuro/screens/face",
                "status": "live",
                "description": (
                    "Short webcam video -> facial-expressivity "
                    "(hypomimia) score via dense optical flow over the "
                    "face crop. Bandini et al. (Cortex 2017) is the "
                    "methodological anchor. Hand-calibrated by default; "
                    "optionally uses a learnable head if a Phase A.4.2 "
                    "checkpoint is on disk."
                ),
            },
            {
                "method": "POST",
                "path":   "/api/v1/neuro/screens/fuse",
                "status": "live",
                "description": (
                    "Multimodal late fusion — accepts a voice clip "
                    "and/or a face video, runs both heads, and returns "
                    "a unified PD-risk band (minimal | watch | refer | "
                    "urgent-refer) plus a concordance flag. Voice "
                    "weighted 0.65 (validated head), face 0.35; weights "
                    "renormalize when one modality is absent."
                ),
            },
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


@router.post("/face", summary="PD facial-hypomimia screen (adjunctive)")
async def screen_face(
    video: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
) -> dict:
    """Estimate facial-expressivity / hypomimia from a short webcam clip.

    Pipeline: YuNet face localization -> per-pair dense Farneback
    optical flow on the face crop -> aggregate to mean / std / max /
    near-zero-fraction / upper-vs-lower / asymmetry features ->
    hand-calibrated score in [0,1] (or a learnable head if a Phase
    A.4.2 checkpoint is on disk).

    Adjunctive only. Video bytes processed in-memory and discarded.
    """
    if video.content_type not in _ACCEPTED_VIDEO_TYPES:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"unsupported video type: {video.content_type!r}",
        )

    raw = await video.read()
    if not raw:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "empty video upload")
    if len(raw) > _MAX_VIDEO_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"clip too large (max {_MAX_VIDEO_BYTES // (1024 * 1024)} MB)",
        )

    result = analyse_face_clip(raw)
    if result is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Face hypomimia analysis failed — could not decode video, "
            "detect a face, or compute optical flow. See server logs.",
        )
    return result.to_dict()


@router.post("/fuse", summary="Multimodal PD screen (voice + face)")
async def screen_fuse(
    audio: Optional[UploadFile] = File(default=None),
    video: Optional[UploadFile] = File(default=None),
    user_id: str = Depends(get_current_user_id),
) -> dict:
    """Late-fuse the voice and face heads into a unified PD-risk band.

    At least one of `audio` / `video` must be supplied. The fusion
    weights voice 0.65 (the validated AUC-0.978 head) and face 0.35,
    renormalizing when a modality is absent, and reports whether the
    two channels agree on the binary call.

    Adjunctive only. Both inputs processed in-memory and discarded.
    """
    if audio is None and video is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "supply at least one of: audio (voice clip), video (face clip)",
        )

    audio_bytes: Optional[bytes] = None
    video_bytes: Optional[bytes] = None

    if audio is not None:
        if audio.content_type not in _ACCEPTED_AUDIO_TYPES:
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                f"unsupported audio type: {audio.content_type!r}",
            )
        audio_bytes = await audio.read()
        if not audio_bytes:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "empty audio upload")
        if len(audio_bytes) > _MAX_CLIP_BYTES:
            raise HTTPException(
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                f"audio too large (max {_MAX_CLIP_BYTES // (1024 * 1024)} MB)",
            )

    if video is not None:
        if video.content_type not in _ACCEPTED_VIDEO_TYPES:
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                f"unsupported video type: {video.content_type!r}",
            )
        video_bytes = await video.read()
        if not video_bytes:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "empty video upload")
        if len(video_bytes) > _MAX_VIDEO_BYTES:
            raise HTTPException(
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                f"video too large (max {_MAX_VIDEO_BYTES // (1024 * 1024)} MB)",
            )

    result = analyse_multimodal(audio_bytes, video_bytes)
    if result is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Multimodal analysis produced no usable result — both heads "
            "failed (checkpoints missing, decode error, or no face "
            "detected). See server logs.",
        )
    return result.to_dict()
