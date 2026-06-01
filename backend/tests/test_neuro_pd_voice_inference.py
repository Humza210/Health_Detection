"""Tests for the Phase A.3 PD voice inference service.

Two layers of coverage:

  * Pure contract tests (run in any environment) — exercise the
    feature-vector ordering, severity-to-band collapse, and the
    "checkpoints missing -> None" fallback path. These run without
    tensorflow / xgboost / parselmouth / fastapi installed.

  * Integration test (skipped unless the optional deps + a real
    .keras + .json checkpoint set are on disk) — runs `analyse_voice_clip`
    end-to-end on a synthetic 16 kHz tone. This is the smoke test the
    full CI environment runs after a successful deploy.

Implementation note: pd_voice.py lives inside the `app.modules.neuro`
package whose __init__.py pulls in FastAPI. To keep these tests
runnable in any env (the sandbox here has no fastapi), we load the
service file directly via importlib.util — same pattern used by
test_neuro_module.py for the keras_models file.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SERVICE_PATH = REPO_ROOT / "app" / "modules" / "neuro" / "services" / "pd_voice.py"


def _load_pd_voice():
    """Force a fresh load of pd_voice.py without going through the
    fastapi-importing package __init__."""
    mod_name = "pd_voice_test_load"
    sys.modules.pop(mod_name, None)
    spec = importlib.util.spec_from_file_location(mod_name, SERVICE_PATH)
    module = importlib.util.module_from_spec(spec)
    # MUST register in sys.modules BEFORE exec — @dataclass looks up
    # cls.__module__ at class-definition time and crashes otherwise.
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


# ---- Pure-contract tests ------------------------------------------------

def test_feature_contract_matches_training_module():
    """The 26-d order in the inference service MUST match the training
    module's order — they're the same physical contract baked into the
    saved Keras `feature_norm` layer."""
    pd_voice = _load_pd_voice()
    # Read the training-side list from source so we don't import keras.
    import ast
    src = (REPO_ROOT / "ml" / "neuro" / "keras_models.py").read_text()
    tree = ast.parse(src)
    train = None
    for node in ast.walk(tree):
        # Plain assignment: ACOUSTIC_FEATURES = [...]
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "ACOUSTIC_FEATURES"
                        for t in node.targets)):
            train = ast.literal_eval(node.value)
            break
        # Annotated assignment: ACOUSTIC_FEATURES: List[str] = [...]
        if (isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "ACOUSTIC_FEATURES"
                and node.value is not None):
            train = ast.literal_eval(node.value)
            break
    assert train is not None, "could not parse training ACOUSTIC_FEATURES"
    assert pd_voice.ACOUSTIC_FEATURES == train, (
        "inference and training feature-vector orders DIVERGED — the saved "
        "Normalization layer's stats are aligned to the training order, so "
        "any reorder silently misroutes inputs."
    )
    assert pd_voice.N_FEATURES == 26


def test_severity_band_collapse_boundaries():
    pd_voice = _load_pd_voice()
    f = pd_voice.severity_to_band
    assert f(0.0)  == "normal"
    assert f(0.69) == "normal"
    assert f(0.7)  == "mild"      # exact lower bound
    assert f(1.0)  == "mild"
    assert f(1.5)  == "moderate"  # exact lower bound
    assert f(2.0)  == "moderate"
    assert f(2.5)  == "marked"    # exact lower bound
    assert f(4.0)  == "marked"


def test_analyse_returns_none_when_checkpoints_missing(tmp_path, monkeypatch):
    """If the .keras / .json checkpoints aren't on disk, the service
    must return None — the router maps this to HTTP 503 so the
    rest of the platform keeps serving."""
    monkeypatch.setenv("NEURO_PD_VOICE_DIR", str(tmp_path))
    pd_voice = _load_pd_voice()
    # tmp_path is empty -> no checkpoints -> load returns False
    # -> analyse returns None without raising.
    assert pd_voice.analyse_voice_clip(b"\x00" * 64) is None


def test_analyse_returns_none_for_garbage_input(tmp_path, monkeypatch):
    """Even when checkpoints are absent, garbage bytes don't crash —
    the function returns None at the load-models step."""
    monkeypatch.setenv("NEURO_PD_VOICE_DIR", str(tmp_path))
    pd_voice = _load_pd_voice()
    assert pd_voice.analyse_voice_clip(b"\x00\x01\x02") is None


# ---- Optional integration smoke test ------------------------------------

def _checkpoints_exist() -> bool:
    ckpt = REPO_ROOT / "ml" / "checkpoints" / "neuro"
    return all((ckpt / f).exists() for f in (
        "pd_voice.keras", "pd_voice_xgb_clf.json", "pd_voice_xgb_reg.json",
    ))


def _deps_available() -> bool:
    for mod in ("tensorflow", "xgboost", "parselmouth", "librosa", "soundfile"):
        try:
            __import__(mod)
        except Exception:
            return False
    return True


@pytest.mark.skipif(
    not (_checkpoints_exist() and _deps_available()),
    reason="requires trained checkpoints + tensorflow + xgboost + parselmouth + librosa + soundfile",
)
def test_end_to_end_inference_on_synthetic_audio():
    """Smoke test: a 2 s synthetic tone is decoded, feature-extracted,
    and run through the ensemble. We don't assert on the *value* of
    pd_probability (synthetic input has no clinical meaning) — only
    that the pipeline returns a well-formed result dict.
    """
    import io
    import soundfile as sf
    pd_voice = _load_pd_voice()

    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    pcm = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, pcm, sr, format="WAV")

    result = pd_voice.analyse_voice_clip(buf.getvalue())
    assert result is not None
    d = result.to_dict()
    assert 0.0 <= d["pd_probability"] <= 1.0
    assert 0.0 <= d["speech_severity"] <= 4.0
    assert d["severity_band"] in {"normal", "mild", "moderate", "marked"}
    assert 0.0 <= d["feature_completeness"] <= 1.0
    assert "disclaimer" in d
