"""
Turns the model's numeric output (emotion + indicator probabilities) into a
friendly 2–3 sentence description of what the face looks like.

Deliberately template-based, not LLM-based:
  * runs in microseconds, no external API, no per-call cost
  * output is deterministic and reviewable (we can tune copy without fear)
  * cannot hallucinate — every sentence is derived from a numeric threshold

The phrasing is intentionally cautious — no medical language, no
"diagnosis", "symptoms", "patient". Reads like a friendly observer.
"""
from __future__ import annotations

from typing import Dict, Optional


# Short descriptive phrases per emotion — used as building blocks.
EMOTION_PHRASE = {
    "happy":    "a bright, positive expression",
    "neutral":  "a calm, composed look",
    "surprise": "an alert, wide-eyed look",
    "sad":      "a downcast, low-energy expression",
    "fear":     "a tense, watchful expression",
    "angry":    "a tight, intense expression",
    "disgust":  "a slightly pinched, displeased expression",
}

EMOTION_SHORT = {
    "happy": "happy", "neutral": "calm", "surprise": "surprised",
    "sad": "sad", "fear": "tense", "angry": "intense", "disgust": "displeased",
}

# Indicator threshold — below this we treat as "no signal".
INDICATOR_FLOOR = 0.40


def _top(scores: Dict[str, float]) -> str:
    return max(scores, key=scores.get) if scores else ""


def _format_pct(p: float) -> str:
    return f"{int(round(p * 100))}%"


def describe(
    emotion: Optional[Dict[str, float]],
    indicators: Dict[str, float],
    face_detected: bool,
) -> str:
    """Compose a 2–3 sentence summary. Always returns at least one sentence."""
    if not face_detected:
        return (
            "We couldn't reliably detect a face in this image. Try a "
            "clearer, well-lit, front-facing photo for a more accurate read."
        )

    parts: list[str] = []

    # Sentence 1 — primary emotion
    if emotion:
        top = _top(emotion)
        top_pct = emotion.get(top, 0.0)
        phrase = EMOTION_PHRASE.get(top, "an unclear expression")
        if top_pct >= 0.65:
            parts.append(f"The face shows {phrase} ({_format_pct(top_pct)}).")
        elif top_pct >= 0.40:
            parts.append(f"The face leans toward {phrase} ({_format_pct(top_pct)}).")
        else:
            parts.append(
                f"The expression is mixed; the closest read is {phrase} "
                f"({_format_pct(top_pct)})."
            )

        # Sentence 2 — secondary emotion or single-emotion note
        ranked = sorted(emotion.items(), key=lambda kv: -kv[1])
        if len(ranked) > 1:
            second_label, second_score = ranked[1]
            if second_score >= 0.20 and second_label != top:
                short = EMOTION_SHORT.get(second_label, second_label)
                parts.append(
                    f"There's also a hint of {short} "
                    f"({_format_pct(second_score)}) underneath."
                )
            elif emotion.get(top, 0.0) >= 0.75:
                parts.append("The signal is clear and singular — no strong competing emotion.")
            else:
                parts.append("The other emotions register only faintly.")
    else:
        # legacy 3-class model — describe indicators directly
        ti = _top(indicators)
        parts.append(
            f"This image read most strongly as {ti} cues "
            f"({_format_pct(indicators.get(ti, 0.0))})."
        )

    # Sentence 3 — wellbeing indicator summary (always present)
    parts.append(_describe_indicators(indicators))

    return " ".join(parts)


def _describe_indicators(indicators: Dict[str, float]) -> str:
    ti = _top(indicators)
    score = indicators.get(ti, 0.0)

    # If neutral dominates clearly, say "all clear".
    neutral = indicators.get("neutral", 0.0)
    if neutral >= 0.65:
        return "No notable wellbeing cues detected — the baseline reads as calm."

    if score < INDICATOR_FLOOR:
        return (
            "Overall the wellbeing signal is inconclusive — the model "
            "isn't confident either way."
        )

    if ti == "depression":
        return (
            f"There are some low-mood cues in the picture "
            f"({_format_pct(score)}); not conclusive, just worth noting."
        )
    if ti == "anxiety":
        return (
            f"Some anxiety-like cues are visible "
            f"({_format_pct(score)}); not conclusive, just an observation."
        )
    # ti == "neutral" but below 0.65 → already handled by the floor
    return f"Wellbeing indicators look mostly calm ({_format_pct(neutral)})."
