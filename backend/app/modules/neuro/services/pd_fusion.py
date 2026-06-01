"""
PD multimodal fusion — Phase A.5.

Composes the voice-acoustic head (pd_voice) and the facial-hypomimia
head (pd_face) into a single adjunctive PD-risk band. This is the
module's defensible contribution: voice-only PD screening is already
FDA-cleared elsewhere (Aural Analytics / Linus Health); fusing voice
with facial hypomimia is open whitespace.

Fusion is deliberately a transparent late-fusion weighted average, not
a learned joint model:

  * The voice head is the stronger, validated signal — AUC 0.978 on
    subject-disjoint CV. It gets the heavier weight (0.65).
  * The face head is a hand-calibrated optical-flow proxy (or an
    optional learnable head); it gets 0.35.
  * Either modality alone is accepted — if only voice OR only face is
    supplied, that modality carries full weight and the response says
    so. This matches clinical reality: a telehealth call may have
    audio but a frozen video, or vice versa.

The unified risk score combines:
  * the voice PD probability (0..1), and
  * the face hypomimia score (0..1, higher = more hypomimic = more
    PD-suggestive),
into a single 0..1 PD-risk score, then collapses to a referral band.

A learned late-fusion head is the natural Phase A.5.2 upgrade once a
cohort with BOTH modalities labeled per subject exists; until then the
transparent weighting is auditable and defensible.

Adjunctive only — neurologist confirmation required.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .pd_face import PdFaceResult, analyse_face_clip
from .pd_voice import PdVoiceResult, analyse_voice_clip

log = logging.getLogger(__name__)

# Late-fusion weights. Voice is the validated head (AUC 0.978); the
# face head is a calibrated proxy. Weights renormalize when a modality
# is absent.
_W_VOICE = 0.65
_W_FACE = 0.35


def risk_to_band(score: float) -> str:
    """Map a unified PD-risk score (0..1) to a referral band.

    Mirrors the per-head band collapses so the three endpoints speak a
    consistent vocabulary:
      0.00-0.25  minimal   (no action)
      0.25-0.50  watch      (note in chart; rescreen if symptoms emerge)
      0.50-0.75  refer       (recommend neurology evaluation)
      >= 0.75    urgent-refer (strong multimodal signal; prioritize referral)
    """
    if score < 0.25:
        return "minimal"
    if score < 0.50:
        return "watch"
    if score < 0.75:
        return "refer"
    return "urgent-refer"


@dataclass
class PdFusionResult:
    pd_risk_score: float            # 0..1 unified, the headline number
    pd_risk_band: str               # minimal | watch | refer | urgent-refer
    modalities_used: list           # e.g. ["voice", "face"] or ["voice"]
    voice: Optional[dict]           # voice head sub-result (or None)
    face: Optional[dict]            # face head sub-result (or None)
    agreement: Optional[str]        # "concordant" | "discordant" | None

    def to_dict(self) -> dict:
        return {
            "pd_risk_score":   round(self.pd_risk_score, 4),
            "pd_risk_band":    self.pd_risk_band,
            "modalities_used": self.modalities_used,
            "agreement":       self.agreement,
            "voice":           self.voice,
            "face":            self.face,
            "disclaimer": (
                "Adjunctive multimodal screening only — not a diagnosis. "
                "A positive screen must be confirmed by a licensed "
                "neurologist."
            ),
        }


def _modality_signal(voice: Optional[PdVoiceResult],
                     face: Optional[PdFaceResult]) -> tuple:
    """Return (voice_signal, face_signal) each in 0..1 or None.

    Voice signal = pd_probability directly.
    Face signal = hypomimia_score (higher = more PD-suggestive), already
    oriented the same direction as voice probability.
    """
    v = voice.pd_probability if voice is not None else None
    f = face.hypomimia_score if face is not None else None
    return v, f


def _assess_agreement(v: Optional[float], f: Optional[float]) -> Optional[str]:
    """When both modalities are present, flag whether they agree on the
    binary call at the 0.5 threshold. Discordance is clinically useful —
    it tells the clinician the two channels disagree and to weigh
    context."""
    if v is None or f is None:
        return None
    v_pos = v >= 0.5
    f_pos = f >= 0.5
    return "concordant" if v_pos == f_pos else "discordant"


def fuse(voice: Optional[PdVoiceResult],
         face: Optional[PdFaceResult]) -> Optional[PdFusionResult]:
    """Late-fuse the two head results into a unified risk band.

    Returns None only if BOTH modalities are absent (nothing to fuse).
    """
    v_sig, f_sig = _modality_signal(voice, face)
    if v_sig is None and f_sig is None:
        return None

    modalities = []
    if v_sig is not None:
        modalities.append("voice")
    if f_sig is not None:
        modalities.append("face")

    # Renormalize weights over the present modalities.
    if v_sig is not None and f_sig is not None:
        score = _W_VOICE * v_sig + _W_FACE * f_sig
    elif v_sig is not None:
        score = v_sig
    else:
        score = f_sig

    return PdFusionResult(
        pd_risk_score=max(0.0, min(1.0, score)),
        pd_risk_band=risk_to_band(score),
        modalities_used=modalities,
        voice=voice.to_dict() if voice is not None else None,
        face=face.to_dict() if face is not None else None,
        agreement=_assess_agreement(v_sig, f_sig),
    )


def analyse_multimodal(
    audio_bytes: Optional[bytes],
    video_bytes: Optional[bytes],
) -> Optional[PdFusionResult]:
    """Run whichever heads have input and fuse them.

    At least one of audio_bytes / video_bytes must be non-empty. Returns
    None if no modality produced a usable result (the router maps that
    to a 4xx/503 as appropriate).
    """
    voice = analyse_voice_clip(audio_bytes) if audio_bytes else None
    face = analyse_face_clip(video_bytes) if video_bytes else None
    return fuse(voice, face)


__all__ = [
    "PdFusionResult", "fuse", "analyse_multimodal", "risk_to_band",
]
