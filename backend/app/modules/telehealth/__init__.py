"""
Telehealth — the first module of the Tessera platform.

Tessera ("a tile in a mosaic") is a multi-module platform; each module
is one tile. Telehealth is the clinician-facing decision-support module
for therapy sessions: facial-emotion CNN, local Whisper STT, C-SSRS
risk-language scanner, HMM/Viterbi smoothing, longitudinal client
tracking, PHQ-9 / GAD-7 outcomes, and Claude-drafted SOAP notes.

This package is the public surface of the module. To mount it onto a
FastAPI app:

    from app.modules.telehealth import TelehealthModule

    telehealth = TelehealthModule()
    telehealth.mount(app, api_prefix="/api/v1")

All telehealth endpoints land under `<api_prefix>/telehealth/...`.
Auth, health, and other cross-cutting concerns remain at the platform
shell level (outside this module) so a future EEG-ADHD or Adolescent
module can share the same identity and infrastructure.

Adding a new module follows the same pattern: create
`app.modules.<name>` with a class that exposes a `mount(app, api_prefix)`
method, and add a single line to `app.main.create_app()`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from fastapi import APIRouter, FastAPI

from ...routers import assessments, clients, history, predict, sessions, streaming_risk

NAME = "telehealth"
VERSION = "0.1.0"
DESCRIPTION = (
    "Clinician-facing decision support for telehealth therapy sessions — "
    "affect timeline, transcription, C-SSRS risk-language scan, longitudinal "
    "client tracking, AI-drafted SOAP notes."
)


@dataclass
class ModuleInfo:
    """Static metadata about the Telehealth module. Surfaced at
    GET /api/v1/telehealth/_meta so the platform shell can render a
    module directory dynamically."""
    id: str = NAME
    name: str = "Telehealth"
    tagline: str = "Multimodal decision support for therapy sessions."
    version: str = VERSION
    description: str = DESCRIPTION
    audience: str = "Licensed mental-health clinicians."


class TelehealthModule:
    """Mountable wrapper around the telehealth routers.

    Aggregates the four telehealth sub-routers (predict, sessions,
    clients, assessments) under a single `/telehealth` prefix and
    exposes a `_meta` route describing the module. `history` is
    included for backward compatibility (single-frame predictions
    list) until a follow-up release migrates it into `sessions`.
    """

    def __init__(self, *, info: Optional[ModuleInfo] = None) -> None:
        self.info = info or ModuleInfo()
        self._router = self._build_router()

    def _build_router(self) -> APIRouter:
        router = APIRouter(prefix=f"/{self.info.id}", tags=[self.info.id])

        @router.get("/_meta", summary="Module metadata", tags=[self.info.id])
        async def _meta() -> dict:
            return {
                "id": self.info.id,
                "name": self.info.name,
                "tagline": self.info.tagline,
                "version": self.info.version,
                "description": self.info.description,
                "audience": self.info.audience,
            }

        router.include_router(predict.router)
        router.include_router(history.router)
        router.include_router(sessions.router)
        router.include_router(clients.router)
        router.include_router(assessments.router)
        # WebSocket — live mid-session risk surveillance.
        router.include_router(streaming_risk.router)
        return router

    @property
    def router(self) -> APIRouter:
        """The aggregated APIRouter — useful if you want to mount the
        module under a non-standard prefix."""
        return self._router

    def mount(self, app: FastAPI, *, api_prefix: str = "/api/v1") -> None:
        """Mount the module onto a FastAPI app under `<api_prefix>/<id>/`."""
        app.include_router(self._router, prefix=api_prefix)


__all__ = ["TelehealthModule", "ModuleInfo", "NAME", "VERSION", "DESCRIPTION"]
