"""
Keras architectures for the Adolescent module.

Two from-scratch CNNs share the same lightweight trunk (random init,
no pretrained ImageNet weights — the NIW story for the Adolescent
module is original ML, end-to-end). The trunk is small (~1.4 M
parameters) so it trains in well under an hour on a Colab T4 even
with ~150 K combined images across 6-10 face-emotion corpora.

  ┌─────────────────────────────────────────────────────────┐
  │ Input  (B, 64, 64, 3) float32                            │
  │                                                          │
  │  ┌──── FaceTrunk (shared) ───────────────────────────┐  │
  │  │ Rescaling(1/255)                                  │  │
  │  │ Conv-BN-GELU(32)  + MaxPool                       │  │
  │  │ Conv-BN-GELU(64)  + MaxPool                       │  │
  │  │ Conv-BN-GELU(128) + MaxPool                       │  │
  │  │ Conv-BN-GELU(256)                                 │  │
  │  │ GlobalAveragePooling2D       → 256-d embedding    │  │
  │  └───────────────────────────────────────────────────┘  │
  │                                                          │
  │   ╱─── ConstructHead ─────────────╲                      │
  │  │  Dense(96) + GELU + Dropout    │                      │
  │  │  Dense(N_CONSTRUCTS, sigmoid)  │  → (B, 8) construct  │
  │   ╲───────────────────────────────╱                      │
  │                                                          │
  │   ╱─── AgeHead ──────────────────╲                       │
  │  │  Dense(64) + GELU + Dropout   │                       │
  │  │  Dense(1, linear)             │  → (B, 1) age years   │
  │   ╲──────────────────────────────╱                       │
  └─────────────────────────────────────────────────────────┘

Both heads are trained from scratch alongside the trunk. The Colab
notebook produces TWO checkpoints:

  face_construct.keras   — trunk + ConstructHead
  age_estimator.keras    — trunk + AgeHead (separate weights, trained
                           on UTKFace; no parameter sharing at
                           inference, both load independently)

`backend/app/modules/adolescent/services/face_construct.py` and
`services/age_gate.py` load these files at startup. They're committed
to `backend/ml/checkpoints/adolescent/` so DigitalOcean deploys pick
them up just like the Telehealth model.
"""
from __future__ import annotations

INPUT_SIZE = 64
N_CONSTRUCTS = 8

# Construct vocabulary — must stay in sync with the existing runtime
# stub in services/face_temporal.py and the schemas in
# schemas/screening.py. Order is positional: the .keras model emits
# logits/sigmoids in exactly this order.
CONSTRUCTS = (
    "social_anxiety",
    "school_stress",
    "low_mood",
    "withdrawal",
    "irritability",
    "sleep_distress",
    "peer_conflict",
    "somatic",
)

# Soft-target projection from the 7-class emotion vocabulary to the
# 8 constructs. Each row sums to ~1.0. Identical to the matrix in
# services/face_temporal.py so a trained model can be A/B'd against
# the stub fairly. The Colab notebook uses this to derive multi-label
# construct targets from emotion-only ground truth.
EMOTION_ORDER = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")

EMOTION_TO_CONSTRUCT = {
    "angry":    {"irritability": 0.55, "peer_conflict": 0.30, "school_stress": 0.15},
    "disgust":  {"somatic": 0.45, "irritability": 0.30, "withdrawal": 0.25},
    "fear":     {"social_anxiety": 0.55, "school_stress": 0.25, "somatic": 0.20},
    "happy":    {},  # the "no-construct" anchor — sigmoid target is all zeros
    "neutral":  {"withdrawal": 0.45, "low_mood": 0.30, "sleep_distress": 0.25},
    "sad":      {"low_mood": 0.55, "withdrawal": 0.25, "sleep_distress": 0.20},
    "surprise": {"social_anxiety": 0.40, "irritability": 0.30, "peer_conflict": 0.30},
}


def emotion_to_construct_vector(emotion_name: str):
    """Project a 7-class emotion label string to an 8-d soft target.

    Returns a plain Python list of length 8 — keeps this module
    dependency-free for the backend services that import it just for
    the CONSTRUCTS tuple."""
    weights = EMOTION_TO_CONSTRUCT.get(emotion_name, {})
    return [float(weights.get(c, 0.0)) for c in CONSTRUCTS]


def _build_trunk(input_size: int):
    """Returns the shared CNN trunk as a Keras Functional sub-model."""
    from tensorflow.keras import layers, models  # local import keeps cold-start light

    inputs = layers.Input(shape=(input_size, input_size, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0)(inputs)

    for filters, pool in [(32, True), (64, True), (128, True), (256, False)]:
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("gelu")(x)
        if pool:
            x = layers.MaxPooling2D(2)(x)

    embedding = layers.GlobalAveragePooling2D(name="embedding")(x)
    return models.Model(inputs, embedding, name="face_trunk")


def build_face_construct_model(input_size: int = INPUT_SIZE):
    """Frame-level construct classifier — 8 sigmoid outputs."""
    from tensorflow.keras import layers, models

    trunk = _build_trunk(input_size)
    x = layers.Dense(96, use_bias=False)(trunk.output)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(N_CONSTRUCTS, activation="sigmoid", name="constructs")(x)
    return models.Model(trunk.input, outputs, name="face_construct")


def build_age_estimator_model(input_size: int = INPUT_SIZE):
    """Age regression head — predicts age in years as a scalar."""
    from tensorflow.keras import layers, models

    trunk = _build_trunk(input_size)
    x = layers.Dense(64, use_bias=False)(trunk.output)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="linear", name="age_years")(x)
    return models.Model(trunk.input, outputs, name="age_estimator")


# Age gate band — only sessions where the estimated age falls within
# this inclusive band are allowed to proceed. ±2 year cushion either
# side of the 13-18 high-school range to reduce false refusals at the
# boundaries (a 12-year-old who looks 14 isn't a population we ship to,
# but turning away a 13-year-old who measured at 12.8 would feel
# arbitrary — the cushion absorbs that noise).
AGE_GATE_MIN = 13.0
AGE_GATE_MAX = 19.0
AGE_GATE_LOWER_CUSHION = 1.0   # accept down to AGE_GATE_MIN - 1.0
AGE_GATE_UPPER_CUSHION = 2.0   # accept up to AGE_GATE_MAX + 2.0


__all__ = [
    "INPUT_SIZE",
    "N_CONSTRUCTS",
    "CONSTRUCTS",
    "EMOTION_ORDER",
    "EMOTION_TO_CONSTRUCT",
    "emotion_to_construct_vector",
    "build_face_construct_model",
    "build_age_estimator_model",
    "AGE_GATE_MIN",
    "AGE_GATE_MAX",
    "AGE_GATE_LOWER_CUSHION",
    "AGE_GATE_UPPER_CUSHION",
]
