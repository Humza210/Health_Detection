"""
Adolescent — module 3 of the Tessera platform.

Decision-support for school counselors screening high-school students
for affective state: social anxiety, school stress, low mood,
withdrawal, irritability, sleep distress, peer conflict, somatic.

Inputs:
  * facial expression (webcam, ~5-10 min counselor-facilitated session)
  * voice paralinguistic features (a few prompted voice responses,
    30-60 s each)

Outputs (per screening):
  * per-construct 0..1 magnitude with a severity bucket
  * crisis flag if the C-SSRS scanner trips on the voice transcripts
  * counselor-facing recommendations + suggested validated follow-up
    scales (SCARED, PHQ-A, PSS-10, RCADS, ARI-S, ASWS, PRQ, CSI)
  * optional student-facing coping exercises (paced breathing, cognitive
    reframe, behavioural activation, sleep hygiene, I-statements)

Phase A (this release): scaffold + stub models that aggregate the
Telehealth FER pipeline outputs and cheap voice-text proxies. The
end-to-end screening flow is demonstrable but the constructs are
not yet trained.

Phase B (in progress): from-scratch CNN-LSTM face-temporal model
(C++ pybind11 ring-buffer for the embedding sequence) + CNN over
log-mel spectrograms feeding an LSTM voice-paralinguistic head.
"""
from __future__ import annotations

from dataclasses import dataclass

from fastapi import APIRouter, FastAPI

from .routers import screenings

NAME = "adolescent"
VERSION = "0.1.0"
DESCRIPTION = (
    "Multimodal facial + voice screening for high-school students. "
    "Detects social anxiety, school stress, low mood, withdrawal, "
    "irritability, sleep distress, peer conflict, and somatic signals; "
    "surfaces counselor recommendations and optional self-guided "
    "coping exercises. Phase A scaffold — Phase B replaces the stub "
    "models with from-scratch CNN-LSTM stacks."
)


@dataclass
class ModuleInfo:
    id: str = NAME
    name: str = "Adolescent"
    tagline: str = "Multimodal screening for high-school students."
    version: str = VERSION
    description: str = DESCRIPTION
    audience: str = "School counselors and adolescent mental-health providers"


class AdolescentModule:
    """Mountable wrapper around the adolescent screening routers.

    Same shape as `TelehealthModule` (see ../telehealth/__init__.py) —
    every Tessera module conforms to this interface so `app.main` can
    mount it generically.
    """

    def __init__(self, info: ModuleInfo | None = None) -> None:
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
                "phase": "A (scaffold; models stubbed pending Phase B)",
            }

        router.include_router(screenings.router)
        return router

    @property
    def router(self) -> APIRouter:
        return self._router

    def mount(self, app: FastAPI, *, api_prefix: str = "/api/v1") -> None:
        app.include_router(self._router, prefix=api_prefix)


__all__ = ["AdolescentModule", "ModuleInfo", "NAME", "VERSION", "DESCRIPTION"]
