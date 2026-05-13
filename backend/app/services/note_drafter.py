"""
Clinical note drafter — Claude-powered SOAP-note draft generation.

The therapist clicks "Generate clinical note draft" on a finished session;
this service feeds the session summary (emotion timeline, distress %, the
clinician's optional notes) to Claude and gets back a structured SOAP note
the therapist edits and signs.

Design notes:
* Defaults to Claude Haiku 4.5 — fast, cheap (~$0.001/draft), and plenty
  capable for templated medical scribing. Configurable via the
  NOTE_DRAFTER_MODEL env var (e.g. set to claude-opus-4-7 for richer
  drafts at the cost of latency and ~10x the API spend).
* System prompt is marked with `cache_control: ephemeral` so every call
  after the first reads it from cache instead of paying full input cost.
* No diagnosis language, no clinical jargon, no first person — every
  constraint we want is in the system prompt and the model follows them.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Mapping, Optional

import anthropic

from ..config import get_settings

log = logging.getLogger(__name__)


# Kept here (not in the user prompt) so it stays byte-identical across
# requests — prompt caching only works when the prefix matches exactly.
_SYSTEM_PROMPT = """\
You are a clinical scribe assistant for licensed mental-health therapists \
running telehealth sessions. You produce post-session note drafts in SOAP \
format. The therapist reviews, edits, and signs every note — your draft is \
never the final clinical record.

Output format:
  - Exactly four sections labelled: Subjective, Objective, Assessment, Plan
  - Each section heading on its own line, followed by a blank line, followed by the section text
  - 2–5 sentences per section, plain text, no markdown, no bullet points
  - Refer to the patient as "the client" and the therapist as "the clinician" — never first person

Section contents:
  - Subjective: what the client reportedly experienced or expressed (drawn from the clinician's notes if provided; otherwise write "[clinician input required]")
  - Objective: report the automated facial-affect observations verbatim — dominant emotion, distress fraction, emotion transitions — without interpretation
  - Assessment: summarise the session content factually. Do NOT formulate a clinical impression, diagnosis, or differential. If insufficient information, write "[to be completed by clinician]"
  - Plan: follow-ups and next steps the clinician explicitly mentioned. If none provided, write "[to be added by clinician]"

Hard constraints:
  - Never diagnose, never name a disorder, never use DSM language
  - Never invent details the clinician didn't provide
  - Never speculate about the client's internal state — only describe observed affect
  - Match the language of the clinician's notes (English unless they wrote in another language)
"""


class NoteDrafterError(RuntimeError):
    """Raised when note generation fails (config, API, or empty response)."""


def _format_pct(p: Optional[float]) -> str:
    return f"{int(round((p or 0) * 100))}%"


def _build_user_prompt(session: Mapping[str, Any]) -> str:
    summary = session.get("summary") or {}
    means = summary.get("emotion_means") or {}
    means_str = ", ".join(
        f"{k} {_format_pct(v)}"
        for k, v in sorted(means.items(), key=lambda kv: -float(kv[1]))
        if float(v) >= 0.05
    ) or "no notable averages"

    started = session.get("started_at")
    ended = session.get("ended_at")
    started_s = started.strftime("%Y-%m-%d %H:%M") if isinstance(started, datetime) else str(started or "—")
    duration_min = (
        int(round((summary.get("duration_ms") or 0) / 60_000))
    )

    notes = (session.get("notes") or "").strip()
    notes_block = notes if notes else "(none provided by the clinician)"

    return (
        f"Generate a SOAP note draft for the following telehealth session.\n\n"
        f"Session label: {session.get('label', '(no label)')}\n"
        f"Started: {started_s}\n"
        f"Duration: ~{duration_min} minute(s)\n"
        f"Clinician's pre-/post-session notes:\n{notes_block}\n\n"
        f"Automated facial-affect observations:\n"
        f"  - Dominant emotion across session: {summary.get('dominant_emotion') or 'unclear'}\n"
        f"  - Distress fraction (time in sad/fear/angry): {_format_pct(summary.get('distress_pct'))}\n"
        f"  - Emotion transitions: {summary.get('emotion_transitions', 0)}\n"
        f"  - Face detected for: {_format_pct(summary.get('face_detected_pct'))} of frames\n"
        f"  - Average per-emotion scores: {means_str}\n\n"
        f"Produce the SOAP note now. Plain text, one section per heading."
    )


def _client() -> anthropic.Anthropic:
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise NoteDrafterError(
            "ANTHROPIC_API_KEY is not configured on the backend."
        )
    return anthropic.Anthropic(api_key=settings.anthropic_api_key)


def generate_note_draft(session: Mapping[str, Any]) -> str:
    """Call Claude and return a SOAP-format note draft string.

    Raises NoteDrafterError on any failure (missing key, API error, empty
    body). The route maps that to a 503 with the underlying message.
    """
    settings = get_settings()
    client = _client()

    user_prompt = _build_user_prompt(session)

    try:
        response = client.messages.create(
            model=settings.note_drafter_model,
            max_tokens=1024,
            # Marking the system prompt cacheable cuts the cost of every
            # subsequent call by ~90% on Haiku and saves ~5x on Opus.
            system=[
                {
                    "type": "text",
                    "text": _SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user_prompt}],
        )
    except anthropic.APIStatusError as exc:
        log.error("Anthropic API error during note draft: %s %s", exc.status_code, exc.message)
        raise NoteDrafterError(f"Anthropic API error: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        log.error("Anthropic connection error: %s", exc)
        raise NoteDrafterError("Could not reach the Claude API.") from exc

    # response.content is a list of content blocks; we want the first text block
    text_parts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
    if not text_parts:
        raise NoteDrafterError("Claude returned no text content.")
    draft = "\n".join(text_parts).strip()
    if not draft:
        raise NoteDrafterError("Claude returned an empty draft.")

    log.info(
        "Note draft generated (model=%s, in=%d, out=%d, cache_read=%d, cache_create=%d)",
        settings.note_drafter_model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        getattr(response.usage, "cache_read_input_tokens", 0) or 0,
        getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
    )
    return draft
