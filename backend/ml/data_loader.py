"""tf.data pipeline for training the mental-health CNN."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple


def build_datasets(
    data_dir: str,
    image_size: int = 224,
    batch_size: int = 32,
    val_split: float = 0.15,
    seed: int = 1337,
) -> Tuple["tf.data.Dataset", "tf.data.Dataset"]:  # noqa: F821
    """
    Expects an ImageFolder-style layout:

        data_dir/
            depression/*.jpg
            anxiety/*.jpg
            neutral/*.jpg
    """
    import tensorflow as tf

    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"data_dir not found: {root}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        root,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        root,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
    )

    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ])

    train_ds = train_ds.map(
        lambda x, y: (aug(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds
