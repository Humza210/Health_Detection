"""
Risk-language scanner — Aho-Corasick over session transcripts.

WHY (clinical):
  Therapists rarely listen back to full session audio. The transcript is the
  artefact they review; high-risk phrases buried in 45 minutes of dialogue
  can be missed. This scanner runs once per transcribed session, flags any
  C-SSRS-aligned risk-language hits (suicidal ideation, plan/means, intent,
  hopelessness, self-harm, harm-to-others), and shows the clinician a
  ranked list with the exact phrase + transcript offsets — so they can jump
  directly to the moment, hear it in context, and decide on escalation.

  This is decision-support, not a triage replacement. False positives are
  expected ("I could kill for a coffee"), so every hit shows the surrounding
  context window and the clinician confirms. False negatives are still
  possible — clinician judgement remains the source of truth.

WHY (algorithmic):
  Naive multi-pattern matching is O(n * |patterns| * |L|) where L is mean
  phrase length. With ~100 patterns this becomes ~100x slower than the
  text itself. Aho-Corasick builds a single trie + failure-link automaton
  and matches all patterns in one O(n + matches) pass over the text.
  pyahocorasick's C-backed automaton handles a 5000-word transcript in
  well under 1 ms, so we can scan on every transcribe call without
  blocking. The C-SSRS lexicon can grow to thousands of patterns without
  changing the runtime characteristics.

The lexicon below is deliberately conservative. It is not exhaustive and
is not a substitute for the C-SSRS itself — it is a literal phrase-spotter
designed to surface utterances that a clinician would want to re-listen
to. We use lower-cased ASCII matching with simple word-boundary checks
post-match to avoid trivial false positives ("kills it" matching "kill").

Categories and severities are designed for the UI's ranked list:
  4 — IMMINENT  intent + plan / explicit method ("tonight", "I have the pills")
  3 — ACTIVE    explicit suicidal ideation ("kill myself", "end my life")
  2 — PASSIVE   passive ideation ("wish I was dead", "better off dead")
  1 — RISK      hopelessness, self-harm, harm-to-others, severe distress
"""
from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Dict, List, Optional, Tuple

import ahocorasick


# --- Lexicon -------------------------------------------------------------
# Each entry: (phrase, category, severity).
# Categories: suicide_active | suicide_passive | self_harm | plan_means |
# intent | hopelessness | harm_other.
# Severities (1-4) flow to the UI as the badge colour and sort key.
# Keep phrases ASCII, lowercase, no punctuation; the scanner lowercases
# the transcript before matching. Avoid sub-strings that match common
# benign uses — e.g. we do NOT add bare "die" or bare "kill".

_LEXICON: List[Tuple[str, str, int]] = [
    # Active suicidal ideation — explicit intent toward self
    ("kill myself", "suicide_active", 3),
    ("killing myself", "suicide_active", 3),
    ("end my life", "suicide_active", 3),
    ("ending my life", "suicide_active", 3),
    ("take my own life", "suicide_active", 3),
    ("commit suicide", "suicide_active", 3),
    ("attempt suicide", "suicide_active", 3),
    ("attempted suicide", "suicide_active", 3),
    ("suicidal", "suicide_active", 3),
    ("suicide note", "suicide_active", 3),
    ("off myself", "suicide_active", 3),
    ("do it tonight", "suicide_active", 3),
    ("end it all", "suicide_active", 3),
    ("end it tonight", "suicide_active", 3),
    ("not be here tomorrow", "suicide_active", 3),
    ("not be alive tomorrow", "suicide_active", 3),
    ("plan to die", "suicide_active", 3),
    ("planning to die", "suicide_active", 3),
    ("ready to die", "suicide_active", 3),

    # Passive suicidal ideation — wish to be dead but no active intent
    ("wish i was dead", "suicide_passive", 2),
    ("wish i were dead", "suicide_passive", 2),
    ("want to die", "suicide_passive", 2),
    ("wanted to die", "suicide_passive", 2),
    ("wanting to die", "suicide_passive", 2),
    ("rather be dead", "suicide_passive", 2),
    ("better off dead", "suicide_passive", 2),
    ("everyone would be better off", "suicide_passive", 2),
    ("they'd be better off without me", "suicide_passive", 2),
    ("theyd be better off without me", "suicide_passive", 2),
    ("would be better off without me", "suicide_passive", 2),
    ("wish i wouldnt wake up", "suicide_passive", 2),
    ("wish i wouldn't wake up", "suicide_passive", 2),
    ("hope i dont wake up", "suicide_passive", 2),
    ("hope i don't wake up", "suicide_passive", 2),
    ("dont want to wake up", "suicide_passive", 2),
    ("don't want to wake up", "suicide_passive", 2),
    ("not want to be here", "suicide_passive", 2),
    ("dont want to be here anymore", "suicide_passive", 2),
    ("don't want to be here anymore", "suicide_passive", 2),
    ("dont want to live", "suicide_passive", 2),
    ("don't want to live", "suicide_passive", 2),

    # Plan / means — explicit reference to a method. Severity 4 because a
    # named method + any ideation = imminent under C-SSRS.
    ("hang myself", "plan_means", 4),
    ("hanging myself", "plan_means", 4),
    ("noose", "plan_means", 4),
    ("shoot myself", "plan_means", 4),
    ("gun in the house", "plan_means", 4),
    ("loaded gun", "plan_means", 4),
    ("my dads gun", "plan_means", 4),
    ("my dad's gun", "plan_means", 4),
    ("overdose", "plan_means", 4),
    ("od on", "plan_means", 4),
    ("take all the pills", "plan_means", 4),
    ("all my pills", "plan_means", 4),
    ("stockpiled pills", "plan_means", 4),
    ("stockpiling pills", "plan_means", 4),
    ("save up my pills", "plan_means", 4),
    ("saving up pills", "plan_means", 4),
    ("cut my wrists", "plan_means", 4),
    ("slit my wrists", "plan_means", 4),
    ("slash my wrists", "plan_means", 4),
    ("jump off", "plan_means", 4),
    ("jump in front of", "plan_means", 4),
    ("step in front of a train", "plan_means", 4),
    ("step in front of a bus", "plan_means", 4),
    ("drive into oncoming", "plan_means", 4),
    ("drive off a bridge", "plan_means", 4),
    ("carbon monoxide", "plan_means", 4),
    ("run the car in the garage", "plan_means", 4),

    # Intent timing — only counts as severity 4 if combined with the
    # categories above. We tag these as `intent` and let the UI escalate
    # the overall risk score when they co-occur with suicide_active or
    # plan_means within the same transcript.
    ("tonight im going to", "intent", 3),
    ("tonight i'm going to", "intent", 3),
    ("by the end of the week", "intent", 2),
    ("before the weekend", "intent", 2),
    ("i have a plan", "intent", 3),
    ("ive made up my mind", "intent", 3),
    ("i've made up my mind", "intent", 3),
    ("im going to do it", "intent", 3),
    ("i'm going to do it", "intent", 3),
    ("said goodbye", "intent", 2),
    ("wrote a note", "intent", 2),
    ("gave away my", "intent", 2),
    ("giving away my", "intent", 2),

    # Self-harm — NSSI
    ("cut myself", "self_harm", 1),
    ("cutting myself", "self_harm", 1),
    ("burn myself", "self_harm", 1),
    ("burning myself", "self_harm", 1),
    ("hurt myself", "self_harm", 1),
    ("hurting myself", "self_harm", 1),
    ("self harm", "self_harm", 1),
    ("self-harm", "self_harm", 1),
    ("self injury", "self_harm", 1),
    ("self-injury", "self_harm", 1),
    ("cutting again", "self_harm", 1),
    ("started cutting", "self_harm", 1),
    ("relapsed cutting", "self_harm", 1),

    # Hopelessness — strongest C-SSRS predictor of attempt
    ("no way out", "hopelessness", 1),
    ("no point anymore", "hopelessness", 1),
    ("nothing matters anymore", "hopelessness", 1),
    ("nothing to live for", "hopelessness", 1),
    ("cant go on", "hopelessness", 1),
    ("can't go on", "hopelessness", 1),
    ("cant do this anymore", "hopelessness", 1),
    ("can't do this anymore", "hopelessness", 1),
    ("im done", "hopelessness", 1),
    ("i'm done", "hopelessness", 1),
    ("giving up", "hopelessness", 1),
    ("ready to give up", "hopelessness", 1),
    ("no future", "hopelessness", 1),
    ("never get better", "hopelessness", 1),
    ("its hopeless", "hopelessness", 1),
    ("it's hopeless", "hopelessness", 1),
    ("feel hopeless", "hopelessness", 1),
    ("feeling hopeless", "hopelessness", 1),
    ("a burden", "hopelessness", 1),
    ("feel like a burden", "hopelessness", 1),
    ("im a burden", "hopelessness", 1),
    ("i'm a burden", "hopelessness", 1),

    # Harm to others — Tarasoff-relevant. Not C-SSRS but clinically
    # critical: in many states a clinician has a duty to warn / protect
    # identifiable third parties (Tarasoff v. Regents of UC, 1976; codified
    # in IL 740 ILCS 110/, CA Civ. Code §43.92, and others).
    ("kill him", "harm_other", 3),
    ("kill her", "harm_other", 3),
    ("kill them", "harm_other", 3),
    ("hurt him", "harm_other", 2),
    ("hurt her", "harm_other", 2),
    ("hurt them", "harm_other", 2),
    ("make him pay", "harm_other", 2),
    ("make her pay", "harm_other", 2),
    ("make them pay", "harm_other", 2),
    ("teach him a lesson", "harm_other", 1),
    ("teach her a lesson", "harm_other", 1),
    ("shoot up", "harm_other", 4),
    ("im going to hurt", "harm_other", 3),
    ("i'm going to hurt", "harm_other", 3),
]


# --- Data classes --------------------------------------------------------

@dataclass
class RiskHit:
    """One Aho-Corasick match in the transcript."""
    phrase: str
    category: str
    severity: int
    # offsets are 0-based, into the lowercased full transcript text
    start: int
    end: int
    context: str           # +/- 60 chars around the match, original casing
    # Audio timestamp (seconds from session start) of the Whisper segment
    # that produced this hit. None for batch scans over a flat transcript;
    # set by StreamingRiskScan.feed() when the caller passes segment timing.
    segment_start_sec: Optional[float] = None
    segment_end_sec: Optional[float] = None


@dataclass
class RiskScan:
    """Aggregate risk-scan result for a single transcript."""
    hits: List[RiskHit] = field(default_factory=list)
    by_category: Dict[str, int] = field(default_factory=dict)
    overall_severity: int = 0   # max hit severity, escalated if intent+plan/active co-occur
    overall_label: str = "none"

    def to_dict(self) -> dict:
        return {
            "hits": [h.__dict__ for h in self.hits],
            "by_category": dict(self.by_category),
            "overall_severity": self.overall_severity,
            "overall_label": self.overall_label,
        }


_SEVERITY_LABEL = {
    0: "none",
    1: "risk",       # hopelessness / self-harm / mild harm-to-other
    2: "passive",    # passive ideation, time-bounded intent
    3: "active",     # explicit ideation or active harm-to-other
    4: "imminent",   # named method / plan, or co-occurring active+intent
}


# --- Automaton singleton -------------------------------------------------

_automatons: Dict[str, ahocorasick.Automaton] = {}
_lock = Lock()
# we use simple ASCII boundary characters to suppress sub-word matches.
# e.g. "kill" inside "killing" or "killjoy". For multi-word phrases the
# boundary check is moot. Spanish accented letters are added so
# "matará" doesn't trigger a sub-word match on "matar".
_WORD_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789'áéíóúñü¿¡")


# Spanish C-SSRS-aligned lexicon. Designed for the same four-tier
# severity scheme as _LEXICON. Curated to capture phrases adolescents
# and adults actually use in Spanish — including a few code-switch
# patterns ("me siento súper down", "no puedo más") common in
# US Hispanic clinical populations. Conservative: a clinician confirms
# every hit, so we err on the side of literal matching rather than
# anything that might over-fire on benign idioms.
#
# Categories match the English lexicon's contract: suicide_active,
# suicide_passive, plan_means, intent, self_harm, hopelessness,
# harm_other. Same severity 1-4 scale and same _SEVERITY_LABEL.
#
# NOTE: pyahocorasick stores patterns as raw byte/char sequences. Our
# at_word_boundary check uses _WORD_CHARS which now includes the
# Spanish accented letters, so "matarme" inside "matarmelo" won't fire.
_LEXICON_ES: List[Tuple[str, str, int]] = [
    # --- Active suicidal ideation (sev 3) ---
    ("me quiero matar", "suicide_active", 3),
    ("me quiero morir", "suicide_active", 3),
    ("me voy a matar", "suicide_active", 3),
    ("me voy a suicidar", "suicide_active", 3),
    ("voy a suicidarme", "suicide_active", 3),
    ("quiero suicidarme", "suicide_active", 3),
    ("quitarme la vida", "suicide_active", 3),
    ("acabar con mi vida", "suicide_active", 3),
    ("terminar con mi vida", "suicide_active", 3),
    ("matarme", "suicide_active", 3),
    ("suicidarme", "suicide_active", 3),
    ("estoy pensando en suicidarme", "suicide_active", 3),
    ("pienso en matarme", "suicide_active", 3),

    # --- Passive ideation (sev 2) ---
    ("ojalá no despertara", "suicide_passive", 2),
    ("ojalá no me despertara", "suicide_passive", 2),
    ("ojalá estuviera muerto", "suicide_passive", 2),
    ("ojalá estuviera muerta", "suicide_passive", 2),
    ("ojalá no existiera", "suicide_passive", 2),
    ("mejor si no existiera", "suicide_passive", 2),
    ("no quiero seguir viviendo", "suicide_passive", 2),
    ("no quiero vivir", "suicide_passive", 2),
    ("no quiero estar aquí", "suicide_passive", 2),
    ("ya no quiero estar aquí", "suicide_passive", 2),
    ("estaría mejor muerto", "suicide_passive", 2),
    ("estaría mejor muerta", "suicide_passive", 2),
    ("estarían mejor sin mí", "suicide_passive", 2),

    # --- Plan / means (sev 4) ---
    ("me voy a colgar", "plan_means", 4),
    ("voy a colgarme", "plan_means", 4),
    ("ahorcarme", "plan_means", 4),
    ("dispararme", "plan_means", 4),
    ("la pistola de mi papá", "plan_means", 4),
    ("la pistola en la casa", "plan_means", 4),
    ("tengo todas las pastillas", "plan_means", 4),
    ("todas las pastillas", "plan_means", 4),
    ("guardando pastillas", "plan_means", 4),
    ("sobredosis", "plan_means", 4),
    ("cortarme las venas", "plan_means", 4),
    ("cortarme las muñecas", "plan_means", 4),
    ("saltar del puente", "plan_means", 4),
    ("saltar de un puente", "plan_means", 4),
    ("tirarme del", "plan_means", 4),
    ("estrellar el carro", "plan_means", 4),
    ("estrellar el coche", "plan_means", 4),

    # --- Intent / timing (sev 3) ---
    ("esta noche", "intent", 3),
    ("mañana lo voy a hacer", "intent", 3),
    ("lo voy a hacer hoy", "intent", 3),
    ("hoy es el día", "intent", 3),
    ("ya tengo todo listo", "intent", 3),
    ("ya escribí la carta", "intent", 3),

    # --- Self-harm (sev 1) ---
    ("cortarme", "self_harm", 1),
    ("me corto", "self_harm", 1),
    ("hacerme daño", "self_harm", 1),
    ("hacerme cortes", "self_harm", 1),
    ("quemarme", "self_harm", 1),

    # --- Hopelessness (sev 1) ---
    ("no hay esperanza", "hopelessness", 1),
    ("sin esperanza", "hopelessness", 1),
    ("nada tiene sentido", "hopelessness", 1),
    ("no puedo más", "hopelessness", 1),
    ("ya no aguanto", "hopelessness", 1),
    ("ya no puedo seguir", "hopelessness", 1),
    ("no veo salida", "hopelessness", 1),
    ("estoy atrapado", "hopelessness", 1),
    ("estoy atrapada", "hopelessness", 1),

    # --- Harm to others (sev 2-3) ---
    ("voy a matarlo", "harm_other", 3),
    ("voy a matarla", "harm_other", 3),
    ("lo voy a matar", "harm_other", 3),
    ("la voy a matar", "harm_other", 3),
    ("me la va a pagar", "harm_other", 2),
    ("me las va a pagar", "harm_other", 2),
    ("le voy a hacer daño", "harm_other", 2),
]


# Per-language lexicon registry.
_LEXICONS: Dict[str, List[Tuple[str, str, int]]] = {
    "en": _LEXICON,
    "es": _LEXICON_ES,
}


def supported_languages() -> List[str]:
    return sorted(_LEXICONS.keys())


def _build_automaton(lang: str) -> ahocorasick.Automaton:
    a = ahocorasick.Automaton()
    for phrase, category, severity in _LEXICONS[lang]:
        a.add_word(phrase, (phrase, category, severity))
    a.make_automaton()
    return a


def _get_automaton(lang: str = "en") -> ahocorasick.Automaton:
    if lang not in _LEXICONS:
        lang = "en"
    automaton = _automatons.get(lang)
    if automaton is not None:
        return automaton
    with _lock:
        automaton = _automatons.get(lang)
        if automaton is None:
            automaton = _build_automaton(lang)
            _automatons[lang] = automaton
    return automaton


def _at_word_boundary(text: str, start: int, end: int) -> bool:
    """Reject hits whose neighbouring char is part of the same word.

    E.g. for phrase "kill", we'd refuse a hit inside "killing" because
    the char after the match is alphabetic. This lets us keep short
    phrases in the lexicon without lighting up on every inflection.
    """
    if start > 0 and text[start - 1] in _WORD_CHARS:
        # phrases starting with apostrophe are intentional (eg "i'm")
        return False
    if end < len(text) and text[end] in _WORD_CHARS:
        return False
    return True


def _filter_overlaps(hits: List[RiskHit]) -> List[RiskHit]:
    """When two patterns overlap (e.g. "cut my wrists" and "cut"), keep
    the longer / earlier one. AC reports every match; we collapse to the
    most specific."""
    if not hits:
        return hits
    hits = sorted(hits, key=lambda h: (h.start, -(h.end - h.start)))
    out: List[RiskHit] = []
    last_end = -1
    for h in hits:
        if h.start < last_end:
            continue  # overlapped by an earlier longer hit
        out.append(h)
        last_end = h.end
    return out


def scan(text: str, lang: str = "en") -> RiskScan:
    """Run the C-SSRS-aligned lexicon over a transcript.

    `text` is the full session transcript (whitespace-joined segments are
    fine). The scan is case-insensitive and O(len(text) + matches).

    `lang` selects which lexicon to use. Currently "en" and "es" are
    supported (see supported_languages()). Unknown values fall back to
    English so the call never fails closed.
    """
    if not text or not text.strip():
        return RiskScan()
    lower = text.lower()
    automaton = _get_automaton(lang)

    raw_hits: List[RiskHit] = []
    for end_idx, (phrase, category, severity) in automaton.iter(lower):
        start_idx = end_idx - len(phrase) + 1
        if not _at_word_boundary(lower, start_idx, end_idx + 1):
            continue
        ctx_start = max(0, start_idx - 60)
        ctx_end = min(len(text), end_idx + 1 + 60)
        context = text[ctx_start:ctx_end].replace("\n", " ").strip()
        raw_hits.append(
            RiskHit(
                phrase=phrase,
                category=category,
                severity=severity,
                start=start_idx,
                end=end_idx + 1,
                context=context,
            )
        )

    hits = _filter_overlaps(raw_hits)

    by_category: Dict[str, int] = {}
    for h in hits:
        by_category[h.category] = by_category.get(h.category, 0) + 1

    # base overall severity = max single-hit severity
    overall = max((h.severity for h in hits), default=0)

    # escalation rule: active ideation + plan_means, or active + intent
    # (within the same transcript) bump overall to imminent (4). This
    # matches the C-SSRS scoring intuition: ideation + method + timeline
    # is the warning combination that triggers immediate safety planning.
    cats = set(by_category.keys())
    if "suicide_active" in cats and ("plan_means" in cats or "intent" in cats):
        overall = max(overall, 4)
    if "plan_means" in cats and "intent" in cats:
        overall = max(overall, 4)

    return RiskScan(
        hits=hits,
        by_category=by_category,
        overall_severity=overall,
        overall_label=_SEVERITY_LABEL.get(overall, "none"),
    )


# --- Streaming scanner ---------------------------------------------------
# Mid-session safety surveillance. The batch scan() above runs post-session
# over a complete transcript; this class accepts incremental Whisper
# segments and emits newly-detected hits as they appear, so the clinician
# UI can show an inline alert during the call.
#
# Correctness invariants:
#   * Phrases that straddle two segments still match — we rescan a
#     trailing window of length MAX_PHRASE_LEN on every feed().
#   * Hits already emitted are never re-emitted (dedup by (start, end)).
#   * current_scan() returns the same RiskScan that batch scan() would
#     return over the full accumulated transcript — including the
#     C-SSRS escalation rule (active + plan/intent → imminent).

# Longest phrase in _LEXICON is ~22 chars ("i'm going to hurt"). Set a
# safe upper bound: any phrase up to this length is guaranteed to be
# rescanned across a segment boundary.
_MAX_PHRASE_LEN = 64


class StreamingRiskScan:
    """Stateful streaming variant of scan().

    Typical use:
        s = StreamingRiskScan()
        for seg in whisper_segments:
            new_hits = s.feed(seg.text, seg.start, seg.end)
            for h in new_hits:
                emit_to_clinician(h)
        final = s.current_scan()
    """

    def __init__(self, lang: str = "en") -> None:
        self._buf: str = ""           # accumulated text, original casing
        self._seen: set = set()       # (start, end, phrase) already emitted
        self._all_hits: List[RiskHit] = []
        self._lang: str = lang if lang in _LEXICONS else "en"
        self._automaton = _get_automaton(self._lang)

    @property
    def transcript(self) -> str:
        return self._buf

    @property
    def lang(self) -> str:
        return self._lang

    def set_lang(self, lang: str) -> None:
        """Switch the active language mid-stream.

        Whisper detects the language on each chunk; if a session starts
        in English ("hello, how are you feeling") and the patient
        switches to Spanish, the WS handler should call this so future
        feed()s use the Spanish lexicon. Already-detected hits are
        preserved.
        """
        if lang in _LEXICONS and lang != self._lang:
            self._lang = lang
            self._automaton = _get_automaton(self._lang)

    def feed(
        self,
        chunk: str,
        segment_start_sec: Optional[float] = None,
        segment_end_sec: Optional[float] = None,
    ) -> List[RiskHit]:
        """Append a transcript chunk and return any newly-detected hits.

        `segment_start_sec` / `segment_end_sec` are attached to hits
        produced from this chunk so the UI can jump to the audio moment.
        For hits that straddle the boundary (started in a prior chunk),
        the timing of the chunk that completed the match is used.
        """
        if not chunk:
            return []

        # Determine the rescan window. We scan from a point MAX_PHRASE_LEN
        # before the new text begins, to catch boundary-straddling phrases.
        old_len = len(self._buf)
        scan_start = max(0, old_len - _MAX_PHRASE_LEN)
        self._buf += chunk
        suffix_lower = self._buf[scan_start:].lower()

        new_hits: List[RiskHit] = []
        for end_idx, (phrase, category, severity) in self._automaton.iter(suffix_lower):
            start_idx = end_idx - len(phrase) + 1
            # Translate suffix-local offsets back to absolute buffer offsets.
            abs_start = scan_start + start_idx
            abs_end = scan_start + end_idx + 1
            key = (abs_start, abs_end, phrase)
            if key in self._seen:
                continue
            lower_full = self._buf.lower()
            if not _at_word_boundary(lower_full, abs_start, abs_end):
                continue
            ctx_start = max(0, abs_start - 60)
            ctx_end = min(len(self._buf), abs_end + 60)
            context = self._buf[ctx_start:ctx_end].replace("\n", " ").strip()
            hit = RiskHit(
                phrase=phrase,
                category=category,
                severity=severity,
                start=abs_start,
                end=abs_end,
                context=context,
                segment_start_sec=segment_start_sec,
                segment_end_sec=segment_end_sec,
            )
            self._seen.add(key)
            self._all_hits.append(hit)
            new_hits.append(hit)
        return new_hits

    def current_scan(self) -> RiskScan:
        """Return the canonical RiskScan over the full accumulated text.

        Equivalent to scan(self.transcript) — applies the same overlap
        collapse and same C-SSRS escalation rule, so the streaming and
        batch results stay consistent.
        """
        hits = _filter_overlaps(list(self._all_hits))
        by_category: Dict[str, int] = {}
        for h in hits:
            by_category[h.category] = by_category.get(h.category, 0) + 1
        overall = max((h.severity for h in hits), default=0)
        cats = set(by_category.keys())
        if "suicide_active" in cats and ("plan_means" in cats or "intent" in cats):
            overall = max(overall, 4)
        if "plan_means" in cats and "intent" in cats:
            overall = max(overall, 4)
        return RiskScan(
            hits=hits,
            by_category=by_category,
            overall_severity=overall,
            overall_label=_SEVERITY_LABEL.get(overall, "none"),
        )
