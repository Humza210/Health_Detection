"""
Keras architectures for the Neuro module — Phase A.1.

Phase A.1 ships ONE architecture: the voice acoustic head for
Parkinson's prodromal screening. Inputs are a 26-d feature vector
of classical PD-relevant acoustic features (jitter, shimmer, HNR,
MFCC summary stats, PPE). Outputs are two heads sharing a small
MLP trunk:

  * speech_severity — UPDRS-III item-18 regression (0..4)
  * pd_probability  — binary classifier (sigmoid)

We deliberately do NOT use a CNN-over-spectrogram architecture in
Phase A.1 even though we ship one in the adolescent module. The
clinical PD-voice literature (Little 2009, Tsanas 2012, Sakar 2018,
Arora 2021) is grounded in the classical acoustic feature set and
all the public PD voice corpora are tabular (feature-vector) rather
than raw-audio. Mirroring that lets us:

  1. Train + validate against the same metrics the literature
     reports (sensitivity/specificity vs reference), so the
     publication path is unambiguous.
  2. Avoid the cross-corpus generalization failures the 2025 MDPI
     Bioengineering review (12/11/1279) flagged for raw-audio
     CNNs (different recording conditions tank held-out accuracy).
  3. Pin the architecture to ~50k trainable parameters so it
     trains in minutes on CPU and the FDA submission package can
     describe it without obscuring the prediction surface.

The multi-task design (regression + classification) is a deliberate
echo of the age-estimator head from the adolescent module — same
pattern, same justification: the regression alone has too much
slack at the decision boundary, the classifier alone collapses the
fine-grained severity scale, the two together stabilize each other.

A future Phase A.2 may add a CNN-over-spectrogram branch that fuses
with this head; for now the simple feature-vector model is the
deployable + defensible baseline.
"""
from __future__ import annotations

from typing import List, Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# --- Acoustic feature vector contract -------------------------------------
# The 26-d input vector layout. Pinning the order here lets the runtime
# and the training notebook agree without a separate schema file. The
# notebook computes these via librosa + parselmouth-praat in the same
# order before feeding into the model.
ACOUSTIC_FEATURES: List[str] = [
    # Jitter family (frequency perturbation) — Praat conventions.
    "jitter_local",            # local jitter (%)
    "jitter_abs",              # absolute jitter (s)
    "jitter_rap",              # relative average perturbation
    "jitter_ppq5",             # 5-point period perturbation quotient
    "jitter_ddp",              # difference of differences of periods
    # Shimmer family (amplitude perturbation).
    "shimmer_local",           # local shimmer (%)
    "shimmer_db",              # local shimmer (dB)
    "shimmer_apq3",            # 3-point amplitude perturbation quotient
    "shimmer_apq5",            # 5-point amplitude perturbation quotient
    "shimmer_apq11",           # 11-point amplitude perturbation quotient
    "shimmer_dda",             # average difference of consecutive amplitudes
    # Harmonics-to-noise ratio + noise-to-harmonics ratio.
    "hnr",                     # harmonics-to-noise ratio (dB)
    "nhr",                     # noise-to-harmonics ratio
    # Pitch.
    "f0_mean",                 # mean fundamental frequency (Hz)
    "f0_std",                  # f0 standard deviation
    "f0_min",
    "f0_max",
    # MFCC summary (mean of first 5 coefficients over the utterance).
    "mfcc_mean_1",
    "mfcc_mean_2",
    "mfcc_mean_3",
    "mfcc_mean_4",
    "mfcc_mean_5",
    # Non-linear measures from Little 2007 PPE paper.
    "ppe",                     # pitch period entropy
    "dfa",                     # detrended fluctuation analysis
    "rpde",                    # recurrence period density entropy
    # Spectral roll-off (additional voice quality marker).
    "spectral_centroid",
]
N_FEATURES = len(ACOUSTIC_FEATURES)
assert N_FEATURES == 26, "Update N_FEATURES if ACOUSTIC_FEATURES changes."


def build_pd_voice_model(
    n_features: int = N_FEATURES,
    *,
    dropout: float = 0.30,
    hidden_units: Tuple[int, int] = (128, 64),
) -> keras.Model:
    """Multi-task PD voice head.

    Inputs:  (B, n_features) float32 — z-scored acoustic features.
    Outputs:
      * 'speech_severity' — (B, 1) regression, 0..4 (UPDRS-III item-18).
      * 'pd_probability'  — (B, 1) sigmoid binary classifier.

    Loss configuration (set at compile time by the training notebook):
      * speech_severity: Huber(delta=1.0)        — robust to label noise.
      * pd_probability:  BinaryCrossentropy
      * loss_weights:    {'speech_severity': 1.0, 'pd_probability': 0.5}
    """
    inputs = layers.Input(shape=(n_features,), name="acoustic_features",
                          dtype=tf.float32)

    # Per-batch standardization layer — the training notebook fits
    # mean/std on the train fold; the saved model carries those stats
    # so inference doesn't need an external normalizer.
    x = layers.Normalization(name="feature_norm")(inputs)

    for i, units in enumerate(hidden_units):
        x = layers.Dense(units, name=f"trunk_dense_{i+1}")(x)
        x = layers.BatchNormalization(name=f"trunk_bn_{i+1}")(x)
        x = layers.Activation("gelu", name=f"trunk_gelu_{i+1}")(x)
        x = layers.Dropout(dropout, name=f"trunk_drop_{i+1}")(x)

    speech_severity = layers.Dense(
        1, activation="linear", name="speech_severity"
    )(x)
    pd_probability = layers.Dense(
        1, activation="sigmoid", name="pd_probability"
    )(x)

    model = keras.Model(
        inputs=inputs,
        outputs={"speech_severity": speech_severity,
                 "pd_probability":  pd_probability},
        name="pd_voice_head_v1",
    )
    return model


def severity_to_band(severity: float) -> str:
    """Map a UPDRS-III item-18 regression output to a clinical band.

    Item 18 (speech) is rated 0 (normal) to 4 (unintelligible). The
    band collapse used by the runtime composer:

      0.0 - 0.7  → 'normal'      (no follow-up)
      0.7 - 1.5  → 'mild'        (clinician chart note)
      1.5 - 2.5  → 'moderate'    (recommend neurology review)
      >= 2.5     → 'marked'      (referral, treat as positive screen)
    """
    if severity < 0.7:
        return "normal"
    if severity < 1.5:
        return "mild"
    if severity < 2.5:
        return "moderate"
    return "marked"


__all__ = [
    "ACOUSTIC_FEATURES",
    "N_FEATURES",
    "build_pd_voice_model",
    "severity_to_band",
]
