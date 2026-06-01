"""Tests for the Phase A.4 PD face hypomimia service.

Layered like the voice tests:

  * Pure-contract tests that exercise the 8-d feature ordering,
    the hypomimia-band collapse, and the no-decoder / no-face
    fallback to None — these run in any environment.
  * Integration smoke test (skipped unless opencv + the YuNet
    onnx are present + a real video file lands in a known path).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SERVICE_PATH = REPO_ROOT / "app" / "modules" / "neuro" / "services" / "pd_face.py"


def _load_pd_face():
    """Load pd_face.py directly to bypass the fastapi-importing package
    __init__ — same trick used by test_neuro_pd_voice_inference."""
    mod_name = "pd_face_test_load"
    sys.modules.pop(mod_name, None)
    spec = importlib.util.spec_from_file_location(mod_name, SERVICE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def test_face_feature_contract_is_8d_stable():
    """The 8-d face feature vector order is part of the model contract.
    Reordering one without the other silently misroutes inputs to the
    (future) learnable head."""
    pd_face = _load_pd_face()
    assert pd_face.N_FACE_FEATURES == 8
    assert pd_face.FACE_FEATURES[0] == "mean_flow_magnitude"
    assert "upper_face_mean_flow" in pd_face.FACE_FEATURES
    assert "asymmetry_lr_mean_flow" in pd_face.FACE_FEATURES


def test_hypomimia_band_boundaries():
    pd_face = _load_pd_face()
    f = pd_face.hypomimia_to_band
    assert f(0.0)  == "normal"
    assert f(0.24) == "normal"
    assert f(0.25) == "mild"      # exact lower bound
    assert f(0.30) == "mild"
    assert f(0.50) == "moderate"  # exact lower bound
    assert f(0.60) == "moderate"
    assert f(0.75) == "marked"    # exact lower bound
    assert f(1.00) == "marked"


def test_analyse_returns_none_for_garbage_bytes():
    """Garbage bytes don't decode -> None, no crash."""
    pd_face = _load_pd_face()
    assert pd_face.analyse_face_clip(b"") is None
    assert pd_face.analyse_face_clip(b"\x00\x01\x02\x03") is None


def test_hand_calibrated_mapping_is_monotonic():
    """Stronger flow signal should produce a LOWER hypomimia score
    (more movement = more expressive = less hypomimic). Validates the
    fallback mapping that the endpoint uses when no learnable head is
    on disk."""
    pd_face = _load_pd_face()
    feats_still = {k: 0.0 for k in pd_face.FACE_FEATURES}
    feats_still["n_frames_used"] = 30.0
    feats_some  = dict(feats_still)
    feats_some["upper_face_mean_flow"] = 1.0
    feats_some["lower_face_mean_flow"] = 1.0
    feats_lots = dict(feats_still)
    feats_lots["upper_face_mean_flow"] = 5.0
    feats_lots["lower_face_mean_flow"] = 5.0

    s_still, _ = pd_face._hypomimia_from_features(feats_still)
    s_some,  _ = pd_face._hypomimia_from_features(feats_some)
    s_lots,  _ = pd_face._hypomimia_from_features(feats_lots)

    assert s_still > s_some > s_lots
    # Boundaries: a totally still face should land in "marked"
    assert s_still >= 0.75
    # A highly mobile face should land in "normal"
    assert s_lots < 0.25


def test_features_from_flows_handles_empty_input():
    """If decoding produced no frame pairs, _features_from_flows must
    return a well-formed dict (the caller never receives None from this
    helper)."""
    pd_face = _load_pd_face()
    out = pd_face._features_from_flows([], [], [], [])
    assert set(out.keys()) == set(pd_face.FACE_FEATURES)
    # Empty input -> safe defaults: zero motion, full near-zero fraction.
    assert out["mean_flow_magnitude"] == 0.0
    assert out["frac_near_zero_flow"] == 1.0
