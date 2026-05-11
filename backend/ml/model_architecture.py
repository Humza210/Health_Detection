"""
CNN architecture for facial mental-health indicator classification.

Design:
* MobileNetV2 backbone (ImageNet pretrained) — small, fast, and well-suited
  to limited training data. Easy to swap for ResNet50/EfficientNetB0.
* Global average pooling → dropout → dense head with 3 outputs:
  (depression, anxiety, neutral). We use softmax for a single-label output
  but the head is designed so you can flip to sigmoid for multi-label.
* The first N backbone layers are frozen; the rest are fine-tuned in a
  second stage (`build_model(fine_tune=True)`).

Training data sources (typical for research replication, NOT included here):
* AffectNet / FER-2013 for facial-affect proxy labels.
* DAIC-WOZ frames for self-reported depression (PHQ-8) — requires approval.
* The mapping from affect → depression/anxiety is an *approximation* and
  should be validated against ground-truth clinical labels before any
  real-world use.
"""
from __future__ import annotations

from typing import Tuple


def build_model(
    input_size: int = 224,
    num_classes: int = 3,
    fine_tune: bool = False,
    fine_tune_from: int = 100,
):
    """Build the CNN. Imports tensorflow lazily so the API package stays light."""
    import tensorflow as tf
    from tensorflow.keras import layers, models  # noqa: WPS433

    inputs = layers.Input(shape=(input_size, input_size, 3), name="image")
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)  # [0,1] → [-1,1]

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(input_size, input_size, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = fine_tune
    if fine_tune:
        for layer in backbone.layers[:fine_tune_from]:
            layer.trainable = False

    x = backbone(x, training=fine_tune)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu", name="proj")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    model = models.Model(inputs, outputs, name="mental_health_cnn")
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
