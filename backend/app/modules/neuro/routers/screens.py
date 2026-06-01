"""
Neuro screens router — Phase A.1 placeholder.

Phase A.1 ships the module scaffold + the voice acoustic head's
keras architecture + a training notebook. The actual inference
endpoint (POST /neuro/screens/voice) lands in Phase A.3 once a
trained checkpoint is available. This stub keeps the module
mountable, advertises the planned surface in /_meta, and gives
the frontend a target to register against.

Until Phase A.3, GET /neuro/screens returns the planned API.
"""
from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(prefix="/screens", tags=["neuro"])


@router.get("", summary="Planned API for neuro screens (Phase A.1 stub)")
async def list_planned_endpoints() -> dict:
    """Return the planned endpoint surface so the frontend / docs can
    render it before Phase A.3 lands the actual inference path."""
    return {
        "phase": "A.1",
        "status": "scaffold",
        "planned_endpoints": [
            {
                "method": "POST",
                "path": "/api/v1/neuro/screens/voice",
                "description": (
                    "Single short utterance → UPDRS-III speech "
                    "item-18 severity estimate (0..4 regression) + "
                    "PD-probability score. Lands in Phase A.3 after "
                    "voice head training (colab_train_pd_voice.ipynb) "
                    "completes."
                ),
            },
            {
                "method": "POST",
                "path": "/api/v1/neuro/screens/face",
                "description": (
                    "Short webcam clip → facial-expressivity "
                    "(hypomimia) score (0..1). Lands in Phase A.4."
                ),
            },
            {
                "method": "POST",
                "path": "/api/v1/neuro/screens/fuse",
                "description": (
                    "Multimodal late-fusion of voice + face heads → "
                    "adjunctive PD-risk band {minimal, watch, refer}. "
                    "Lands in Phase A.5."
                ),
            },
        ],
    }
