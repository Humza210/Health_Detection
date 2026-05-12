"""
Two-stage training script for the mental-health CNN.

Stage 1 — head only (backbone frozen, lr=1e-3).
Stage 2 — fine-tune top of backbone (lr=1e-5).

Saves after every epoch so a Colab disconnect mid-training only costs the
in-flight epoch:

    {output}/latest.keras       — overwritten after each epoch (resume from here)
    {output}/best.keras         — best val_accuracy seen so far
    {output}/training_log.csv   — per-epoch metrics, appended

At the end of each stage we also save a labelled snapshot
(`stage1_head.keras`, `mental_health_cnn.keras`) so the final artifact has
a known name regardless of which epoch was last.

Usage:
    python -m ml.train --data ./ml/data/prepared --epochs 12 --fine-tune-epochs 6
"""
from __future__ import annotations

import argparse
from pathlib import Path


def _callbacks(out: Path):
    """Per-epoch checkpoint + best-so-far + CSV log."""
    import tensorflow as tf  # noqa: WPS433

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(out / "latest.keras"),
            save_freq="epoch",
            save_best_only=False,
            save_weights_only=False,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(out / "best.keras"),
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
            save_weights_only=False,
        ),
        tf.keras.callbacks.CSVLogger(
            str(out / "training_log.csv"),
            append=True,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="path to image folder dataset")
    parser.add_argument("--output", default="./ml/checkpoints")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    args = parser.parse_args()

    # imported here so `--help` works without tensorflow installed
    from .data_loader import build_datasets
    from .model_architecture import build_model, compile_model

    train_ds, val_ds = build_datasets(
        args.data, image_size=args.image_size, batch_size=args.batch_size,
    )

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # ---- Stage 1: head training ----
    print(">>> Stage 1: training the head with backbone frozen")
    model = build_model(input_size=args.image_size, fine_tune=False)
    compile_model(model, learning_rate=1e-3)
    print(model.summary())
    model.fit(
        train_ds, validation_data=val_ds,
        epochs=args.epochs,
        callbacks=_callbacks(out),
    )

    stage1_path = out / "stage1_head.keras"
    model.save(stage1_path)
    print(f"saved stage 1 → {stage1_path}")

    # ---- Stage 2: fine-tune backbone ----
    print(">>> Stage 2: fine-tuning the top backbone layers")
    model_ft = build_model(input_size=args.image_size, fine_tune=True)
    model_ft.set_weights(model.get_weights())
    compile_model(model_ft, learning_rate=1e-5)
    model_ft.fit(
        train_ds, validation_data=val_ds,
        epochs=args.fine_tune_epochs,
        callbacks=_callbacks(out),
    )

    final_path = out / "mental_health_cnn.keras"
    model_ft.save(final_path)
    print(f"saved final → {final_path}")


if __name__ == "__main__":
    main()
