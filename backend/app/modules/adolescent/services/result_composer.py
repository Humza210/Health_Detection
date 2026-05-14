"""
Compose the final AdolescentResult from face + voice signals.

Fuses the two modality outputs by weighted average per construct, applies
a severity threshold, runs the Telehealth Aho-Corasick risk scanner over
the concatenated transcripts for crisis detection, and emits a counselor-
facing summary + suggested next-step scales + (optional) student-facing
coping exercises.

Phase B will replace `_fuse_construct_scores` with a learned late-fusion
head. Everything else is the recommendation surface and stays largely
the same.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional

from ....services.risk_scanner import scan as scan_risk
from .face_temporal import FaceTemporalOutput
from .voice_paralinguistic import VoiceParalinguisticOutput

_CONSTRUCT_LABELS = {
    "social_anxiety":  "Social anxiety",
    "school_stress":   "School-related stress",
    "low_mood":        "Low mood",
    "withdrawal":      "Withdrawal / isolation",
    "irritability":    "Irritability",
    "sleep_distress":  "Sleep distress",
    "peer_conflict":   "Peer conflict",
    "somatic":         "Somatic complaints",
}

# Severity buckets for the per-construct 0..1 score. Hand-set thresholds
# that map intuitively to "what should the counselor do about this".
def _severity(score: float) -> str:
    if score < 0.15: return "minimal"
    if score < 0.30: return "mild"
    if score < 0.50: return "moderate"
    if score < 0.70: return "elevated"
    return "severe"


def _fuse_construct_scores(
    face: Optional[FaceTemporalOutput],
    voices: List[VoiceParalinguisticOutput],
) -> Dict[str, float]:
    """Late-fuse face + voice construct scores by simple weighted average.
    Voice usually carries the stronger signal for affective state, so it
    gets weight 0.6 vs 0.4 for face. When one modality is missing the
    other gets full weight."""
    face_scores = face.construct_scores if face else {}
    if voices:
        voice_means: Dict[str, float] = {}
        for v in voices:
            for k, s in v.construct_scores.items():
                voice_means[k] = voice_means.get(k, 0.0) + s
        for k in voice_means:
            voice_means[k] /= len(voices)
    else:
        voice_means = {}

    keys = set(face_scores) | set(voice_means)
    out: Dict[str, float] = {}
    for k in keys:
        f = face_scores.get(k)
        v = voice_means.get(k)
        if f is not None and v is not None:
            out[k] = 0.4 * f + 0.6 * v
        elif f is not None:
            out[k] = f
        elif v is not None:
            out[k] = v
    return out


# Suggested validated follow-up scales — counselor-administered after the
# screening, on the constructs that came up elevated. These are real,
# widely-used adolescent instruments.
_SUGGESTED_SCALES = {
    "social_anxiety":  "SCARED — Social Anxiety subscale (5 items)",
    "school_stress":   "PSS-10 — Perceived Stress Scale",
    "low_mood":        "PHQ-A — adolescent PHQ-9 (9 items)",
    "withdrawal":      "RCADS — Social Phobia subscale",
    "irritability":    "ARI-S — Affective Reactivity Index",
    "sleep_distress":  "ASWS — Adolescent Sleep-Wake Scale",
    "peer_conflict":   "PRQ — Peer Relations Questionnaire",
    "somatic":         "CSI — Children's Somatization Inventory",
}

# Counselor-facing recommendation copy keyed by construct + severity.
def _recommendation(construct: str, severity: str) -> Optional[dict]:
    if severity in ("minimal", "mild"):
        return None
    label = _CONSTRUCT_LABELS[construct]
    if severity in ("elevated", "severe"):
        return {
            "title": f"{label} — elevated",
            "body": (
                f"The screening shows {severity} signs of {label.lower()}. "
                f"Administer {_SUGGESTED_SCALES.get(construct, 'an appropriate scale')} "
                "in the next session and consider referral to the school psychologist "
                "for a structured assessment."
            ),
            "urgency": "refer" if severity == "severe" else "follow_up",
        }
    return {
        "title": f"{label} — monitor",
        "body": (
            f"Moderate signal for {label.lower()}. Re-screen in 2–4 weeks; "
            f"a quick check-in via {_SUGGESTED_SCALES.get(construct, 'a brief scale')} "
            "would help characterise the trend."
        ),
        "urgency": "follow_up",
    }


# Student-facing coping exercises. Real exercises would come from a CBT
# content library reviewed by clinicians — these are placeholders that
# represent the SHAPE of what gets surfaced. Each tied to a construct so
# the right exercise lights up for the right state.
_COPING_LIBRARY = {
    "social_anxiety": {
        "title": "Box breathing — 4×4",
        "kind": "breathing",
        "body": (
            "When you notice nerves before a social moment, breathe in for "
            "4 seconds, hold for 4, exhale for 4, hold for 4. Repeat for "
            "two minutes. Slow, even breaths quiet the alarm system."
        ),
        "duration_min": 2,
    },
    "school_stress": {
        "title": "Pomodoro micro-blocks",
        "kind": "psychoed",
        "body": (
            "Break your homework into 20-minute blocks with 5-minute rest "
            "between. Big tasks shrink when you only have to look at the "
            "next 20 minutes."
        ),
        "duration_min": 25,
    },
    "low_mood": {
        "title": "Three good things",
        "kind": "journaling",
        "body": (
            "Before bed, write three small things that went okay today. "
            "Not grand things — just real ones. Doing this for two weeks "
            "moves mood for most students."
        ),
        "duration_min": 5,
    },
    "withdrawal": {
        "title": "Behavioural activation — one tiny thing",
        "kind": "reframe",
        "body": (
            "Pick ONE small activity tomorrow that you used to enjoy and do "
            "it for 10 minutes — even if it doesn't feel like much. Action "
            "comes before motivation, not the other way around."
        ),
        "duration_min": 10,
    },
    "irritability": {
        "title": "Name it to tame it",
        "kind": "reframe",
        "body": (
            "Next time you feel snappy, pause and silently name the feeling "
            "in one word ('frustrated', 'overwhelmed', 'tired'). Naming the "
            "emotion takes the edge off it. Try it three times today."
        ),
        "duration_min": 1,
    },
    "sleep_distress": {
        "title": "Wind-down 30",
        "kind": "psychoed",
        "body": (
            "Pick a screens-off, low-light 30-minute window before bed. "
            "Same time every night. Even if you don't fall asleep faster "
            "at first, the routine itself is the medicine."
        ),
        "duration_min": 30,
    },
    "peer_conflict": {
        "title": "I-statements",
        "kind": "reframe",
        "body": (
            "When you have to address something with a friend, start with "
            "'I felt X when Y happened' instead of 'you did Z'. It usually "
            "stops the other person from going defensive."
        ),
        "duration_min": 5,
    },
    "somatic": {
        "title": "Body-scan check-in",
        "kind": "breathing",
        "body": (
            "Lie down. Slowly scan attention from feet to head, noticing "
            "tension. Don't try to change it — just notice. Tight stomach "
            "or chest? That's often anxiety talking through your body."
        ),
        "duration_min": 5,
    },
}


def compose(
    *,
    face: Optional[FaceTemporalOutput],
    voices: List[VoiceParalinguisticOutput],
    enable_student_exercises: bool = False,
) -> dict:
    """Build the full AdolescentResult dict (matches the Pydantic schema)."""
    fused = _fuse_construct_scores(face, voices)

    constructs = []
    for key in sorted(fused, key=lambda k: -fused[k]):
        score = fused[key]
        sev = _severity(score)
        contributing = []
        if face and (face.construct_scores.get(key) or 0) > 0.2:
            contributing.append("facial affect")
        if any((v.construct_scores.get(key) or 0) > 0.2 for v in voices):
            contributing.append("voice paralinguistics")
        constructs.append({
            "key": key,
            "label": _CONSTRUCT_LABELS.get(key, key),
            "score": round(score, 3),
            "severity": sev,
            "contributing": contributing,
        })

    # Crisis: scan all voice transcripts with the C-SSRS lexicon.
    full_text = " ".join(v.transcript for v in voices)
    risk = scan_risk(full_text) if full_text else None
    if risk and risk.overall_severity >= 3:
        crisis = {
            "triggered": True,
            "severity": risk.overall_label,
            "reasons": [h.phrase for h in risk.hits[:5]],
            "next_steps": [
                "Stay with the student. Do not leave them unattended right now.",
                "Page the school counselor / mental-health lead immediately.",
                "If imminent risk is suspected, follow your district's "
                "Crisis Response protocol; in the US, 988 (call or text) "
                "is the suicide & crisis lifeline.",
            ],
        }
    else:
        crisis = {"triggered": False, "severity": "none", "reasons": [], "next_steps": []}

    recs: List[dict] = []
    if crisis["triggered"]:
        recs.append({
            "title": "Crisis-level language detected",
            "body": (
                "Risk-language phrases were detected in the student's speech. "
                "Treat as imminent until you have spoken with them and confirmed."
            ),
            "urgency": "urgent",
        })
    for c in constructs:
        r = _recommendation(c["key"], c["severity"])
        if r:
            recs.append(r)

    exercises: List[dict] = []
    if enable_student_exercises:
        for c in constructs:
            if c["severity"] in ("moderate", "elevated"):
                ex = _COPING_LIBRARY.get(c["key"])
                if ex:
                    exercises.append({**ex, "target_construct": c["key"]})

    elevated_constructs = [c for c in constructs if c["severity"] in ("elevated", "severe")]
    moderate_constructs = [c for c in constructs if c["severity"] == "moderate"]
    if crisis["triggered"]:
        summary = "Crisis-language flagged — clinical attention indicated now."
    elif elevated_constructs:
        names = ", ".join(c["label"].lower() for c in elevated_constructs[:3])
        summary = f"Elevated signal across: {names}. Recommend follow-up scales."
    elif moderate_constructs:
        names = ", ".join(c["label"].lower() for c in moderate_constructs[:3])
        summary = f"Moderate signal across: {names}. Worth re-screening in 2–4 weeks."
    else:
        summary = "No elevated constructs surfaced. Routine check-in cadence is fine."

    suggested = []
    for c in constructs:
        if c["severity"] in ("moderate", "elevated", "severe"):
            scale = _SUGGESTED_SCALES.get(c["key"])
            if scale and scale not in suggested:
                suggested.append(scale)

    return {
        "constructs": constructs,
        "crisis": crisis,
        "recommendations": recs,
        "coping_exercises": exercises,
        "suggested_scales": suggested,
        "summary": summary,
    }
