"""
Neuro — the third module registered in the Tessera platform shell.

Multimodal early-detection screening for prodromal neurological
disease, starting with Parkinson's disease (PD). Designed to extend
the existing voice + face stack with PD-specific acoustic and
hypomimia heads so that a routine telehealth visit can opportunistically
flag prodromal motor signs years before clinical diagnosis.

Why this module exists (Dhanasar prong-1 framing):

The mean PD recall-to-diagnosis delay is ~10.2 years (Gaenslen 2011);
the full prodromal window stretches to 12-14 years (Schrag 2015,
DOI 10.1016/S1474-4422(14)70287-X). With ~90 000 new US diagnoses
per year (Willis 2022, DOI 10.1038/s41531-022-00410-y) and ~$82 B
annual economic burden (Parkinson's Foundation 2024 update), an
ambient screen that closes any fraction of that prodromal window
has population-scale public-health value. Voice-only PD screening
is a solved-and-shipped problem (Aural Analytics / Linus Health
holds the FDA Breakthrough predicate). Voice + facial-hypomimia
*fusion* is whitespace and is the defensible technical contribution.

Inputs:
  * Voice — short prompted utterance or ambient speech during a
    routine session. Acoustic features (jitter, shimmer, HNR,
    MFCCs, PPE) computed via librosa / Parselmouth.
  * Face — webcam video, 2 s sampling. Facial-expressivity score
    derived from optical-flow magnitude on lower-face landmarks,
    fed through a regression head fine-tuned from the Telehealth
    EfficientNetB0 emotion CNN.

Outputs (per screen):
  * Voice-side UPDRS-III item-18 (speech) severity estimate (0..4
    regression).
  * Face-side hypomimia score (0..1).
  * Multimodal late-fusion: PD-risk band {minimal, watch, refer,
    urgent-refer} — see services/pd_fusion.py::risk_to_band.

Phase A.5 (this release): all three screens are live —
POST /screens/voice (MLP + XGBoost acoustic ensemble),
POST /screens/face (optical-flow hypomimia), and POST /screens/fuse
(transparent late fusion, voice 0.65 / face 0.35). The voice head is
trained by backend/ml/neuro/colab_train_pd_voice_v2.ipynb on UCI 174
(Little) + UCI 189 (Telemonitoring) + the Sakar 2018 Kaggle mirror;
checkpoints live in backend/ml/checkpoints/neuro/. The reported
AUC 0.978 +/- 0.009 carries two documented caveats (partial
recording-level grouping in UCI 174, and a corpus/label confound) —
see the Research outputs section of the root README before citing it.

There is no frontend route for this module yet; it is API-only.

Phase A.5.2 onward: a learned late-fusion head once a cohort with both
modalities labeled per subject exists, opt-in WebSocket screen,
prospective academic-partner pilot, FDA Q-Submission.

This module is decision support, NOT a diagnosis. Every output is
labelled adjunctive and routed to a licensed neurologist for
confirmation.
"""
from __future__ import annotations

from dataclasses import dataclass

from fastapi import APIRouter, FastAPI

from .routers import screens

NAME = "neuro"
VERSION = "0.1.0"
DESCRIPTION = (
    "Multimodal prodromal-Parkinson's screening — voice acoustic head "
    "(jitter / shimmer / HNR / MFCC / PPE) plus facial-expressivity "
    "hypomimia head, fused into an adjunctive PD-risk band. Phase A.5 — "
    "voice, face and fusion screens are all live; API-only, no UI yet."
)


@dataclass
class ModuleInfo:
    id: str = NAME
    name: str = "Neuro"
    tagline: str = "Voice + facial-hypomimia screening for prodromal Parkinson's."
    version: str = VERSION
    description: str = DESCRIPTION
    audience: str = "Primary care + neurology, with neurologist confirmation required."


class NeuroModule:
    """Mountable wrapper around the neuro screening routers.

    Same shape as TelehealthModule and AdolescentModule — every
    Tessera module conforms so app.main can mount it generically.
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
                "phase": "A.5 (voice + face + multimodal fusion all live)",
            }

        router.include_router(screens.router)
        return router

    @property
    def router(self) -> APIRouter:
        return self._router

    def mount(self, app: FastAPI, *, api_prefix: str = "/api/v1") -> None:
        app.include_router(self._router, prefix=api_prefix)


__all__ = ["NeuroModule", "ModuleInfo", "NAME", "VERSION", "DESCRIPTION"]
