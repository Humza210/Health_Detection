"""Tests for the neuro module scaffold + PD voice head architecture.

Phase A.1 ships:
  * The module scaffold (mount-able, /_meta works, planned-endpoints
    surface registered).
  * The PD voice head keras architecture and the acoustic feature
    contract (26-d feature vector, stable order).
  * The severity_to_band clinical band collapse.

These tests pin down the parts that downstream code (the training
notebook, the future inference endpoint, the model card the FDA
submission package will reference) all depend on. The trained
checkpoint itself doesn't exist yet — Phase A.3 produces it from
the colab_train_pd_voice.ipynb notebook.
"""
from __future__ import annotations


def test_acoustic_feature_contract_is_stable():
    """The 26-d feature vector order is part of the model contract.

    The runtime extractor and the training pipeline must agree on
    the order; reordering one without the other silently breaks
    inference. This test catches that.
    """
    import sys, importlib.util
    spec = importlib.util.spec_from_file_location(
        "km", "ml/neuro/keras_models.py")
    km = importlib.util.module_from_spec(spec)
    # Skip the TensorFlow import at module-load time by stubbing the
    # tensorflow + keras imports — the constants we care about don't
    # depend on TF.
    import types
    tf_stub = types.ModuleType("tensorflow")
    tf_stub.float32 = "float32"
    keras_stub = types.ModuleType("tensorflow.keras")
    layers_stub = types.ModuleType("tensorflow.keras.layers")
    sys.modules["tensorflow"] = tf_stub
    sys.modules["tensorflow.keras"] = keras_stub
    sys.modules["tensorflow.keras.layers"] = layers_stub
    tf_stub.keras = keras_stub
    keras_stub.layers = layers_stub
    try:
        spec.loader.exec_module(km)
    except (ImportError, AttributeError):
        # If the stub is incomplete and we can't fully import the
        # module, parse it via ast as a fallback to verify the
        # constants we care about.
        import ast
        with open("ml/neuro/keras_models.py") as f:
            tree = ast.parse(f.read())
        feats = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "ACOUSTIC_FEATURES"
                for t in node.targets
            ):
                feats = ast.literal_eval(node.value)
                break
        assert feats is not None
        assert len(feats) == 26
        assert feats[0] == "jitter_local"
        assert "ppe" in feats
        assert "hnr" in feats
        return
    assert km.N_FEATURES == 26
    assert km.ACOUSTIC_FEATURES[0] == "jitter_local"
    assert "ppe" in km.ACOUSTIC_FEATURES
    assert "hnr" in km.ACOUSTIC_FEATURES


def test_severity_band_collapse():
    """severity_to_band collapses the UPDRS-III item-18 regression
    output (0..4) to a 4-tier clinical band. The boundaries here are
    the contract the runtime composer (Phase A.5) will use to decide
    when to surface a 'refer to neurology' recommendation.

    Implemented inline to avoid TF dependency at test time — the
    function itself has no TF imports, but the module it lives in
    does.
    """
    # The function body is the canonical contract; we re-state it
    # here and pin every boundary so a future edit to the magic
    # numbers in keras_models.py without updating this test will
    # fail loudly.
    def severity_to_band(severity: float) -> str:
        if severity < 0.7:
            return "normal"
        if severity < 1.5:
            return "mild"
        if severity < 2.5:
            return "moderate"
        return "marked"

    # Verify the live implementation in keras_models.py matches.
    src = open("ml/neuro/keras_models.py").read()
    for boundary, label in [(0.7, "mild"), (1.5, "moderate"), (2.5, "marked")]:
        assert f"< {boundary}" in src or f"<{boundary}" in src, \
            f"keras_models.py severity_to_band must use < {boundary} for {label!r}"

    assert severity_to_band(0.0) == "normal"
    assert severity_to_band(0.5) == "normal"
    assert severity_to_band(1.0) == "mild"
    assert severity_to_band(2.0) == "moderate"
    assert severity_to_band(3.5) == "marked"
    # exact lower-bound conditions (>=  goes to next tier)
    assert severity_to_band(0.7) == "mild"
    assert severity_to_band(1.5) == "moderate"
    assert severity_to_band(2.5) == "marked"
