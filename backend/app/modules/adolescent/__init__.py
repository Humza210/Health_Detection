"""
Adolescent — the second module registered in the Tessera platform shell.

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

Trained Keras checkpoints ship for all three heads and are loaded at
runtime from backend/ml/checkpoints/adolescent/:

  * age_estimator.keras  — services/age_gate.py (warmed in a background
    task ~10 s after boot by app.main._warm_adolescent_models)
  * face_construct.keras — services/face_construct_keras.py (lazy-loaded
    on first inference to stay inside the 512 MB instance)
  * voice_construct.keras — services/voice_construct_keras.py (same)

Each loader degrades to the earlier heuristic path if its checkpoint is
missing or fails to load, so the module still answers without weights on
disk.

Next: replace the face-temporal path with a CNN-LSTM over the embedding
sequence (C++ pybind11 ring-buffer, cpp_modules_audio) rather than
per-frame aggregation.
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
    "coping exercises. Trained age-gate, face-construct and "
    "voice-construct heads load from ml/checkpoints/adolescent/, each "
    "degrading to a heuristic path if its checkpoint is unavailable."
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
                "phase": "B (trained face / voice / age-gate heads loaded "
                         "from checkpoints, heuristic fallback per head)",
            }

        router.include_router(screenings.router)
        return router

    @property
    def router(self) -> APIRouter:
        return self._router

    def mount(self, app: FastAPI, *, api_prefix: str = "/api/v1") -> None:
        app.include_router(self._router, prefix=api_prefix)


__all__ = ["AdolescentModule", "ModuleInfo", "NAME", "VERSION", "DESCRIPTION"]
