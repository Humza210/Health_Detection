"""
Two-stage training script for the mental-health CNN.

Stage 1 — head only (backbone frozen, lr=1e-3).
Stage 2 — fine-tune top of backbone (lr=1e-5).

Usage:
    python -m ml.train --data ./ml/data --epochs 10 --output ./ml/checkpoints
"""
from __future__ import annotations

import argparse
from pathlib import Path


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
    model = build_model(input_size=args.image_size, fine_tune=False)
    compile_model(model, learning_rate=1e-3)
    print(model.summary())
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    stage1_path = out / "stage1_head.keras"
    model.save(stage1_path)
    print(f"saved stage 1 → {stage1_path}")

    # ---- Stage 2: fine-tune backbone ----
    model_ft = build_model(input_size=args.image_size, fine_tune=True)
    model_ft.set_weights(model.get_weights())
    compile_model(model_ft, learning_rate=1e-5)
    model_ft.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs)

    final_path = out / "mental_health_cnn.keras"
    model_ft.save(final_path)
    print(f"saved final → {final_path}")


if __name__ == "__main__":
    main()
