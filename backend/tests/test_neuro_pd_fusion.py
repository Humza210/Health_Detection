"""Tests for the Phase A.5 multimodal PD fusion service.

Loads pd_fusion.py directly (bypassing the fastapi-importing package
__init__) and exercises the fusion logic with lightweight stub head
results — no tensorflow / xgboost / opencv needed.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
NEURO_SVC = REPO_ROOT / "app" / "modules" / "neuro" / "services"


def _load_module(name: str, path: Path):
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Stand-in head results — duck-typed to what fuse() reads.
@dataclass
class _VoiceStub:
    pd_probability: float
    def to_dict(self):
        return {"pd_probability": self.pd_probability, "stub": "voice"}


@dataclass
class _FaceStub:
    hypomimia_score: float
    def to_dict(self):
        return {"hypomimia_score": self.hypomimia_score, "stub": "face"}


def _load_fusion():
    # pd_fusion imports pd_face + pd_voice relatively; load standalone by
    # faking the package so the relative imports resolve to our stubs.
    # Simplest robust path: load the file with its real relative imports
    # disabled by injecting stub modules under the expected names.
    import types
    pkg = "app.modules.neuro.services"
    # Minimal stub modules exposing only what pd_fusion imports.
    face_mod = types.ModuleType(f"{pkg}.pd_face")
    face_mod.PdFaceResult = _FaceStub
    face_mod.analyse_face_clip = lambda b: None
    voice_mod = types.ModuleType(f"{pkg}.pd_voice")
    voice_mod.PdVoiceResult = _VoiceStub
    voice_mod.analyse_voice_clip = lambda b: None
    sys.modules[f"{pkg}.pd_face"] = face_mod
    sys.modules[f"{pkg}.pd_voice"] = voice_mod

    # Now load pd_fusion as a top-level module but patch its relative
    # imports by pre-seeding sys.modules with the package chain.
    # Easiest: read source, replace the relative imports with absolute
    # ones pointing at our stub module names, exec.
    src = (NEURO_SVC / "pd_fusion.py").read_text()
    src = src.replace("from .pd_face import", f"from {pkg}.pd_face import")
    src = src.replace("from .pd_voice import", f"from {pkg}.pd_voice import")
    mod_name = "pd_fusion_test_load"
    mod = types.ModuleType(mod_name)
    # @dataclass resolves cls.__module__ at class-definition time, so the
    # module MUST be registered in sys.modules before exec.
    sys.modules[mod_name] = mod
    exec(compile(src, str(NEURO_SVC / "pd_fusion.py"), "exec"), mod.__dict__)
    return mod


def test_risk_band_boundaries():
    fusion = _load_fusion()
    f = fusion.risk_to_band
    assert f(0.0)  == "minimal"
    assert f(0.24) == "minimal"
    assert f(0.25) == "watch"        # exact lower bound
    assert f(0.49) == "watch"
    assert f(0.50) == "refer"        # exact lower bound
    assert f(0.74) == "refer"
    assert f(0.75) == "urgent-refer"  # exact lower bound
    assert f(1.0)  == "urgent-refer"


def test_fuse_both_modalities_weighted():
    fusion = _load_fusion()
    # voice 0.8, face 0.4 -> 0.65*0.8 + 0.35*0.4 = 0.52 + 0.14 = 0.66
    res = fusion.fuse(_VoiceStub(0.8), _FaceStub(0.4))
    assert res is not None
    assert abs(res.pd_risk_score - 0.66) < 1e-6
    assert res.pd_risk_band == "refer"
    assert res.modalities_used == ["voice", "face"]
    assert res.voice is not None and res.face is not None


def test_fuse_voice_only_carries_full_weight():
    fusion = _load_fusion()
    res = fusion.fuse(_VoiceStub(0.9), None)
    assert res.pd_risk_score == 0.9
    assert res.modalities_used == ["voice"]
    assert res.agreement is None        # no second modality to compare
    assert res.face is None


def test_fuse_face_only_carries_full_weight():
    fusion = _load_fusion()
    res = fusion.fuse(None, _FaceStub(0.3))
    assert res.pd_risk_score == 0.3
    assert res.modalities_used == ["face"]
    assert res.pd_risk_band == "watch"
    assert res.voice is None


def test_fuse_returns_none_when_both_absent():
    fusion = _load_fusion()
    assert fusion.fuse(None, None) is None


def test_agreement_concordant_and_discordant():
    fusion = _load_fusion()
    # both positive -> concordant
    assert fusion.fuse(_VoiceStub(0.8), _FaceStub(0.7)).agreement == "concordant"
    # both negative -> concordant
    assert fusion.fuse(_VoiceStub(0.2), _FaceStub(0.1)).agreement == "concordant"
    # split -> discordant
    assert fusion.fuse(_VoiceStub(0.8), _FaceStub(0.2)).agreement == "discordant"
    assert fusion.fuse(_VoiceStub(0.2), _FaceStub(0.9)).agreement == "discordant"


def test_to_dict_shape():
    fusion = _load_fusion()
    d = fusion.fuse(_VoiceStub(0.8), _FaceStub(0.4)).to_dict()
    for key in ("pd_risk_score", "pd_risk_band", "modalities_used",
                "agreement", "voice", "face", "disclaimer"):
        assert key in d
    assert "neurologist" in d["disclaimer"].lower()


def test_score_clamped_to_unit_interval():
    fusion = _load_fusion()
    # Even with out-of-range stub inputs, score stays in [0,1].
    res = fusion.fuse(_VoiceStub(1.5), _FaceStub(1.5))
    assert 0.0 <= res.pd_risk_score <= 1.0
