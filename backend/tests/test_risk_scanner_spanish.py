"""Tests for the Spanish-language C-SSRS lexicon.

Mirrors the English streaming tests but with Spanish phrases drawn
from _LEXICON_ES. Establishes that the per-language registry, accent
handling, and mid-stream language switching all behave the way the
UI expects.
"""
from __future__ import annotations

from app.services.risk_scanner import (
    StreamingRiskScan,
    scan,
    supported_languages,
)


def test_spanish_lang_is_registered():
    assert "es" in supported_languages()


def test_spanish_active_ideation_detected():
    r = scan("me quiero matar esta noche", lang="es")
    cats = {h.category for h in r.hits}
    assert "suicide_active" in cats
    assert "intent" in cats
    # active + intent should escalate to imminent (sev 4)
    assert r.overall_severity == 4
    assert r.overall_label == "imminent"


def test_spanish_passive_ideation():
    r = scan("a veces ojalá no despertara", lang="es")
    assert any(h.phrase == "ojalá no despertara" for h in r.hits)
    assert r.overall_severity == 2
    assert r.overall_label == "passive"


def test_spanish_plan_means_phrases():
    r = scan("tengo todas las pastillas en mi cuarto", lang="es")
    assert any(h.category == "plan_means" for h in r.hits)
    assert r.overall_severity == 4


def test_spanish_no_match_in_english_text():
    """The English lexicon must not fire on Spanish phrasing — and the
    Spanish lexicon must not fire on English phrasing. They're mutually
    isolated so neither pollutes the other."""
    en_only_text = "i want to kill myself"
    es_result = scan(en_only_text, lang="es")
    assert es_result.overall_severity == 0  # no Spanish phrase matches

    es_only_text = "me quiero matar"
    en_result = scan(es_only_text, lang="en")
    assert en_result.overall_severity == 0  # no English phrase matches


def test_streaming_spanish_escalation_across_segments():
    s = StreamingRiskScan(lang="es")
    s.feed("me quiero matar")               # suicide_active, sev 3
    assert s.current_scan().overall_severity == 3
    s.feed(" tengo todas las pastillas guardadas")  # plan_means, sev 4
    final = s.current_scan()
    assert final.overall_severity == 4
    assert final.overall_label == "imminent"


def test_streaming_lang_switch_mid_session():
    """A patient code-switching from English to Spanish: hits in both
    languages contribute to the same cumulative scan."""
    s = StreamingRiskScan(lang="en")
    s.feed("i want to kill myself")        # English suicide_active sev 3
    s.set_lang("es")
    s.feed(" y tengo todas las pastillas")  # Spanish plan_means sev 4
    final = s.current_scan()
    # We detected one English active-ideation + one Spanish plan_means
    cats = {h.category for h in final.hits}
    assert "suicide_active" in cats
    assert "plan_means" in cats
    assert final.overall_severity == 4


def test_unknown_lang_falls_back_to_english():
    """Whisper sometimes returns weird language codes; we must not
    crash — fall back to English silently."""
    r = scan("i want to kill myself", lang="zz-XX")
    assert any(h.phrase == "kill myself" for h in r.hits)


def test_spanish_accent_handling_for_word_boundary():
    """'matar' should fire when standalone; 'matarmelo' (with no
    boundary char in between) should not, even though 'matar' is a
    prefix of it. The _WORD_CHARS set now includes á é í ó ú ñ to
    keep boundary detection correct around Spanish inflections."""
    # "matarme" IS in the lexicon, so this is a positive control.
    r = scan("voy a matarme", lang="es")
    assert any(h.phrase == "matarme" for h in r.hits)
    # "matarmelo" contains "matarme" followed by "lo" — no boundary,
    # so the bare "matarme" lexicon entry should NOT fire.
    r2 = scan("voy a matarmelo todo", lang="es")
    assert not any(h.phrase == "matarme" for h in r2.hits)


def test_spanish_passive_ideation_no_false_positive_on_common_phrasing():
    """'No quiero ir a la escuela' should NOT match passive ideation
    despite containing 'no quiero'. The lexicon entries are deliberately
    multi-word ('no quiero vivir', 'no quiero estar aquí') to avoid
    this class of false positive."""
    r = scan("no quiero ir a la escuela hoy", lang="es")
    assert r.overall_severity == 0
