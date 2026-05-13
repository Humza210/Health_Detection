"""
Downloads the facial-expression datasets we use as a proxy for
depression/anxiety/neutral labels.

Auth:
    Either drop ~/.kaggle/kaggle.json (chmod 600) or export:
        KAGGLE_USERNAME=...
        KAGGLE_KEY=...

Usage:
    python -m ml.kaggle_download                 # all default slugs
    python -m ml.kaggle_download --only fer2013  # one
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

DATASETS = {
    "fer2013": "msambare/fer2013",
    "face-expression": "jonathanoheix/face-expression-recognition-dataset",
    # RAF-DB — much better demographic diversity than FER-2013 (more
    # ethnicities, includes facial hair). Folder layout uses numeric
    # labels 1..7; prepare_dataset.py knows how to remap them.
    "raf-db": "shuvoalok/raf-db-dataset",
}


def _check_credentials() -> None:
    kaggle_home = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_home.exists() and not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
        print(
            "No Kaggle credentials found. Either:\n"
            "  1. Put kaggle.json at ~/.kaggle/kaggle.json (chmod 600)\n"
            "  2. Export KAGGLE_USERNAME and KAGGLE_KEY env vars\n"
            "See https://www.kaggle.com/docs/api",
            file=sys.stderr,
        )
        sys.exit(2)


def download(slug: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    # imported lazily so `--help` works without kaggle installed
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print(f"[kaggle] downloading {slug} → {out_dir}")
    api.dataset_download_files(slug, path=str(out_dir), unzip=True, quiet=False)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        choices=list(DATASETS),
        action="append",
        help="restrict to one or more datasets (repeatable)",
    )
    parser.add_argument(
        "--output",
        default="ml/data/raw",
        help="root output directory",
    )
    parser.add_argument("--clean", action="store_true", help="wipe target dirs before downloading")
    args = parser.parse_args()

    _check_credentials()

    names = args.only or list(DATASETS)
    root = Path(args.output)
    for name in names:
        slug = DATASETS[name]
        target = root / name
        if args.clean and target.exists():
            shutil.rmtree(target)
        download(slug, target)

    print(f"\nDone. Run `python -m ml.prepare_dataset --input {root}` next.")


if __name__ == "__main__":
    main()
