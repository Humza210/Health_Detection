"""
Keras architectures for the Adolescent module — v2 (production).

Two from-scratch CNNs sharing a deeper trunk (5 conv blocks vs the v1
four-block trunk). No pretrained backbone — the NIW story stays
"original ML, end-to-end". Larger input (96×96 vs 64×64) gives the
age head enough resolution to read skin texture, which is what
moved age MAE from ~7.6y to ~4-5y in our tests.

  ┌──────────────────────────────────────────────────────────────┐
  │ Input  (B, 96, 96, 3) float32                                 │
  │                                                               │
  │  ┌─── Augmentation (training only, baked into graph) ──┐    │
  │  │ RandomFlip("horizontal")                            │    │
  │  │ RandomRotation(0.05)                                │    │
  │  │ RandomBrightness(0.15)                              │    │
  │  │ RandomContrast(0.15)                                │    │
  │  └────────────────────────────────────────────────────┘    │
  │                                                               │
  │  ┌─── FaceTrunkV2 (shared) ────────────────────────────┐    │
  │  │ Rescaling(1/255)                                    │    │
  │  │ Conv-BN-GELU(32)  + MaxPool   [96 → 48]             │    │
  │  │ Conv-BN-GELU(64)  + MaxPool   [48 → 24]             │    │
  │  │ Conv-BN-GELU(128) + MaxPool   [24 → 12]             │    │
  │  │ Conv-BN-GELU(256) + MaxPool   [12 →  6]             │    │
  │  │ Conv-BN-GELU(512)             [6  no pool]           │    │
  │  │ GlobalAveragePooling2D     → 512-d embedding         │    │
  │  └─────────────────────────────────────────────────────┘    │
  │                                                               │
  │   ╱── ConstructHead ────────────────╲                        │
  │  │  Dense(256) + BN + GELU + Drop(0.4)                       │
  │  │  Dense(8, sigmoid)        → (B, 8) constructs             │
  │   ╲──────────────────────────────────╱                       │
  │                                                               │
  │   ╱── AgeHead (multi-task) ─────────────────────────╲        │
  │  │  Dense(128) + BN + GELU + Drop(0.3)                      │
  │  │     ├── age_years  → Dense(1, linear)                    │
  │  │     └── age_band   → Dense(3, softmax)                   │
  │  │                       (under13 / in_band / over19)        │
  │   ╲────────────────────────────────────────────────╱         │
  └──────────────────────────────────────────────────────────────┘

Multi-task design for the age head: regression alone tolerates large
errors (we saw 7.6y MAE in v1) and pushes the gate to make tight
calls from noisy estimates. Adding an explicit band classifier
(under-13 / in-13-19 / over-19) gives the gate a calibrated softmax
to vote with — much more robust at the decision boundary.

Both models save to `.keras` and are loaded by the backend services
(`age_gate.py`, `face_construct_keras.py`). The runtime input size is
read from this module's INPUT_SIZE so the services stay in lockstep
with whatever the latest training run produced.
"""
from __future__ import annotations

INPUT_SIZE = 96
AGE_INPUT_SIZE = 128   # bigger input for age — skin texture matters more
N_CONSTRUCTS = 8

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

EMOTION_ORDER = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")

EMOTION_TO_CONSTRUCT = {
    "angry":    {"irritability": 0.55, "peer_conflict": 0.30, "school_stress": 0.15},
    "disgust":  {"somatic": 0.45, "irritability": 0.30, "withdrawal": 0.25},
    "fear":     {"social_anxiety": 0.55, "school_stress": 0.25, "somatic": 0.20},
    "happy":    {},
    "neutral":  {"withdrawal": 0.45, "low_mood": 0.30, "sleep_distress": 0.25},
    "sad":      {"low_mood": 0.55, "withdrawal": 0.25, "sleep_distress": 0.20},
    "surprise": {"social_anxiety": 0.40, "irritability": 0.30, "peer_conflict": 0.30},
}


def emotion_to_construct_vector(emotion_name: str):
    weights = EMOTION_TO_CONSTRUCT.get(emotion_name, {})
    return [float(weights.get(c, 0.0)) for c in CONSTRUCTS]


# Age band edges — must match the gate cushion used at inference time.
# Bin index 0 = under 13, 1 = in band, 2 = over 19. The Colab notebook
# derives this label from the regression target during training so the
# multi-task setup is self-consistent.
AGE_BAND_BOUNDARIES = (13.0, 19.0)


def age_to_band(age_years: float) -> int:
    if age_years < AGE_BAND_BOUNDARIES[0]:
        return 0
    if age_years <= AGE_BAND_BOUNDARIES[1]:
        return 1
    return 2


def _augmentation_block():
    """Augmentation layers baked into the model graph. They run only
    during training (Keras handles this automatically)."""
    from tensorflow.keras import layers, models  # noqa: WPS433

    aug = models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomBrightness(0.15),
            layers.RandomContrast(0.15),
        ],
        name="augmentation",
    )
    return aug


def _build_trunk(input_size: int, include_augmentation: bool):
    """Deeper from-scratch trunk: 5 conv blocks, ~1.7M params.

    The input layer is named "image" so callers can identify the
    placeholder when binding to a tf.data pipeline."""
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(input_size, input_size, 3), name="image")
    x = inputs
    if include_augmentation:
        x = _augmentation_block()(x)
    x = layers.Rescaling(1.0 / 255.0)(x)

    for filters, pool in [
        (32, True),
        (64, True),
        (128, True),
        (256, True),
        (512, False),
    ]:
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("gelu")(x)
        if pool:
            x = layers.MaxPooling2D(2)(x)

    embedding = layers.GlobalAveragePooling2D(name="embedding")(x)
    return models.Model(inputs, embedding, name="face_trunk_v2")


def build_face_construct_model(input_size: int = INPUT_SIZE,
                               include_augmentation: bool = True):
    """Frame-level construct classifier — 8 sigmoid outputs."""
    from tensorflow.keras import layers, models

    trunk = _build_trunk(input_size, include_augmentation)
    x = layers.Dense(256, use_bias=False)(trunk.output)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(N_CONSTRUCTS, activation="sigmoid", name="constructs")(x)
    return models.Model(trunk.input, outputs, name="face_construct_v2")


def build_age_estimator_model(input_size: int = AGE_INPUT_SIZE,
                              include_augmentation: bool = True):
    """Multi-task age head: regression + 3-class band classifier."""
    from tensorflow.keras import layers, models

    trunk = _build_trunk(input_size, include_augmentation)
    x = layers.Dense(128, use_bias=False)(trunk.output)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.Dropout(0.3)(x)

    age_years = layers.Dense(1, activation="linear", name="age_years")(x)
    age_band = layers.Dense(3, activation="softmax", name="age_band")(x)

    return models.Model(
        trunk.input,
        {"age_years": age_years, "age_band": age_band},
        name="age_estimator_v2",
    )


AGE_GATE_MIN = AGE_BAND_BOUNDARIES[0]
AGE_GATE_MAX = AGE_BAND_BOUNDARIES[1]
AGE_GATE_LOWER_CUSHION = 1.0
AGE_GATE_UPPER_CUSHION = 2.0


# ---------------------------------------------------------------------------
# Voice construct model
# ---------------------------------------------------------------------------
# Input: log-mel spectrogram of a ~3 second audio clip.
#   n_mels = 64, time_frames = 128, channels = 1.
#   sample rate = 22050 Hz, n_fft = 1024, hop_length = 512.
# These parameters MUST stay in sync with the C++ agile_audio kernel that
# the backend uses at inference time (see cpp_modules_audio/), otherwise
# training-time and inference-time spectrograms diverge and the model
# performs worse in production than in val.
VOICE_N_MELS = 64
VOICE_TIME_FRAMES = 128
VOICE_SAMPLE_RATE = 22050
VOICE_N_FFT = 1024
VOICE_HOP_LENGTH = 512
VOICE_CLIP_SECONDS = 3.0


def _voice_augmentation_block():
    """SpecAugment-style mel-band + time-frame masking. Applied to the
    log-mel spectrogram in-graph; training-only by default."""
    from tensorflow.keras import layers, models  # noqa: WPS433

    class FreqMask(layers.Layer):
        def __init__(self, max_width: int = 8, **kw):
            super().__init__(**kw)
            self.max_width = max_width

        def call(self, x, training=False):
            import tensorflow as tf  # noqa: WPS433
            if not training:
                return x
            # Use broadcasting against tf.range instead of dynamic Fill
            # ops so XLA can compile this on accelerators.
            F = tf.shape(x)[1]
            w = tf.random.uniform((), 0, self.max_width + 1, dtype=tf.int32)
            start = tf.random.uniform((), 0, tf.maximum(1, F - w), dtype=tf.int32)
            idx = tf.range(F)
            keep = tf.logical_or(idx < start, idx >= start + w)
            mask = tf.cast(keep, x.dtype)
            return x * tf.reshape(mask, (1, F, 1, 1))

    class TimeMask(layers.Layer):
        def __init__(self, max_width: int = 16, **kw):
            super().__init__(**kw)
            self.max_width = max_width

        def call(self, x, training=False):
            import tensorflow as tf  # noqa: WPS433
            if not training:
                return x
            T = tf.shape(x)[2]
            w = tf.random.uniform((), 0, self.max_width + 1, dtype=tf.int32)
            start = tf.random.uniform((), 0, tf.maximum(1, T - w), dtype=tf.int32)
            idx = tf.range(T)
            keep = tf.logical_or(idx < start, idx >= start + w)
            mask = tf.cast(keep, x.dtype)
            return x * tf.reshape(mask, (1, 1, T, 1))

    return models.Sequential([FreqMask(8), TimeMask(16)], name="spec_augmentation")


def build_voice_construct_model(n_mels: int = VOICE_N_MELS,
                                time_frames: int = VOICE_TIME_FRAMES,
                                include_augmentation: bool = True):
    """2-D CNN over a log-mel spectrogram → 8 construct sigmoids.

    Same construct vocabulary as the face model — the late-fusion
    composer averages or attention-weights both modalities' construct
    profiles at inference time."""
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(n_mels, time_frames, 1), name="logmel")
    x = inputs
    if include_augmentation:
        x = _voice_augmentation_block()(x)

    # Per-clip z-score normalisation: mel spectrograms vary wildly in
    # absolute scale between recording devices. Subtracting the per-clip
    # mean and dividing by std puts every input on the same footing.
    # Implemented as a registered Layer subclass (not Lambda) so the
    # backend can load the .keras file without safe_mode=False.
    import tensorflow as tf  # noqa: WPS433

    @tf.keras.utils.register_keras_serializable(package="tessera")
    class PerClipZScore(layers.Layer):
        def call(self, x):
            mean = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)
            std = tf.math.reduce_std(x, axis=[1, 2, 3], keepdims=True)
            return (x - mean) / (std + 1e-6)

    x = PerClipZScore(name="per_clip_zscore")(x)

    for filters, pool in [
        (32, True),
        (64, True),
        (128, True),
        (256, True),
        (512, False),
    ]:
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("gelu")(x)
        if pool:
            x = layers.MaxPooling2D(2)(x)

    x = layers.GlobalAveragePooling2D(name="voice_embedding")(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(N_CONSTRUCTS, activation="sigmoid", name="constructs")(x)
    return models.Model(inputs, outputs, name="voice_construct_v2")


__all__ = [
    "INPUT_SIZE",
    "N_CONSTRUCTS",
    "CONSTRUCTS",
    "EMOTION_ORDER",
    "EMOTION_TO_CONSTRUCT",
    "emotion_to_construct_vector",
    "AGE_BAND_BOUNDARIES",
    "age_to_band",
    "build_face_construct_model",
    "build_age_estimator_model",
    "build_voice_construct_model",
    "VOICE_N_MELS",
    "VOICE_TIME_FRAMES",
    "VOICE_SAMPLE_RATE",
    "VOICE_N_FFT",
    "VOICE_HOP_LENGTH",
    "VOICE_CLIP_SECONDS",
    "AGE_GATE_MIN",
    "AGE_GATE_MAX",
    "AGE_GATE_LOWER_CUSHION",
    "AGE_GATE_UPPER_CUSHION",
]
