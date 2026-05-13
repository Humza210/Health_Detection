"""
CNN architecture for facial-emotion classification.

Design:
* EfficientNetB0 backbone (ImageNet pretrained). Replaces MobileNetV2 —
  EfficientNetB0 gets ~5pp better top-1 on FER-style problems at the
  same parameter count, and handles diverse demographic data (beards,
  skin tone) noticeably better.
* Global average pooling → dropout → dense head with `num_classes`
  outputs.
* The first N backbone layers are frozen; the rest are fine-tuned in a
  second stage (`build_model(fine_tune=True)`).

Input contract:
  The model expects float32 images in [0, 1]. The first Rescaling layer
  scales to [0, 255] which is what EfficientNet's internal Normalization
  layer expects. This matches the deployed `services/preprocessor.py`
  output range so a model trained here loads cleanly into production.

Training data sources (see ml/DATASETS.md for the full rationale):
* FER-2013 (Kaggle: msambare/fer2013) — 7-class facial expression
* RAF-DB (Kaggle: shuvoalok/raf-db-dataset) — more demographic diversity
  including bearded subjects
"""
from __future__ import annotations

from typing import Tuple


def build_model(
    input_size: int = 224,
    num_classes: int = 7,
    fine_tune: bool = False,
    fine_tune_last_n: int = 30,
):
    """Build the CNN. Imports tensorflow lazily so the API package stays light."""
    import tensorflow as tf
    from tensorflow.keras import layers, models  # noqa: WPS433

    inputs = layers.Input(shape=(input_size, input_size, 3), name="image")
    # Pipeline gives [0, 1]; EfficientNet's built-in Normalization expects
    # [0, 255], so scale up here. The model is self-contained: callers
    # don't need to know which backbone they're targeting.
    x = layers.Rescaling(scale=255.0)(inputs)

    backbone = tf.keras.applications.EfficientNetB0(
        input_shape=(input_size, input_size, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = fine_tune
    if fine_tune:
        # Freeze everything except the last N layers — EfficientNetB0 has
        # ~238 layers; the last ~30 cover the top inverted-residual blocks.
        for layer in backbone.layers[:-fine_tune_last_n]:
            layer.trainable = False

    x = backbone(x, training=fine_tune)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu", name="proj")(x)
    x = layers.Dropout(0.2)(x)
    # dtype="float32" keeps the output in fp32 even with mixed-precision —
    # softmax in fp16 can produce NaNs.
    outputs = layers.Dense(
        num_classes, activation="softmax", dtype="float32", name="probs"
    )(x)

    model = models.Model(inputs, outputs, name="emotion_cnn")
    return model


def compile_model(model, learning_rate: float = 1e-3) -> None:
    import tensorflow as tf

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2")],
    )


def input_shape(size: int) -> Tuple[int, int, int]:
    return (size, size, 3)
