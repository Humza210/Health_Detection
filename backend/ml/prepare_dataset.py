"""
Remap raw Kaggle facial-expression datasets into the 7-class FER layout
the CNN expects:

    ml/data/prepared/
        angry/*.jpg
        disgust/*.jpg
        fear/*.jpg
        happy/*.jpg
        neutral/*.jpg
        sad/*.jpg
        surprise/*.jpg

We keep all 7 classes — the API derives 3 wellbeing indicators
(depression/anxiety/neutral) from these emotions at inference time, but the
model itself is trained on the full emotion space. This gives users a
useful primary signal (the actual emotion) plus the experimental derived
indicators as supplementary context.

The script walks every dataset under ml/data/raw/, finds folders whose
*name* matches the source emotion labels (case-insensitive), and copies
their images into the target layout. Duplicate filenames are
disambiguated with a per-source prefix.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
from pathlib import Path
from typing import Dict, List

log = logging.getLogger("prepare")

# Source folder name (lower-cased) → target FER-2013 class.
# Includes a few common synonyms found across the Kaggle re-distributions.
LABEL_MAP: Dict[str, str] = {
    # word labels (FER-2013 and most Kaggle redistributions)
    "angry": "angry",
    "anger": "angry",
    "disgust": "disgust",
    "disgusted": "disgust",
    "fear": "fear",
    "fearful": "fear",
    "happy": "happy",
    "happiness": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprise",
    "surprised": "surprise",
    # RAF-DB numeric labels — the dataset uses folder names 1..7 with
    # this canonical mapping per the RAF-DB documentation.
    "1": "surprise",
    "2": "fear",
    "3": "disgust",
    "4": "happy",
    "5": "sad",
    "6": "angry",
    "7": "neutral",
}

# Final canonical class list — what the model is trained on, in this order.
CLASSES: List[str] = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _find_class_dirs(root: Path) -> List[Path]:
    """Find every directory under `root` whose name is a known expression."""
    matches: List[Path] = []
    for path in root.rglob("*"):
        if path.is_dir() and path.name.lower() in LABEL_MAP:
            matches.append(path)
    return matches


def _copy_class(src_dir: Path, dst_dir: Path, prefix: str) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for img in src_dir.rglob("*"):
        if not img.is_file() or img.suffix.lower() not in VALID_SUFFIXES:
            continue
        # short content-hash prevents collisions across source datasets
        h = hashlib.sha1(str(img).encode()).hexdigest()[:8]
        new_name = f"{prefix}_{h}_{img.name}"
        shutil.copy2(img, dst_dir / new_name)
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="ml/data/raw", help="root of downloaded Kaggle data")
    parser.add_argument("--output", default="ml/data/prepared", help="destination ImageFolder root")
    parser.add_argument("--clean", action="store_true", help="wipe output before writing")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    in_root = Path(args.input)
    out_root = Path(args.output)
    if not in_root.exists():
        raise SystemExit(f"input dir not found: {in_root}")

    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    totals: Dict[str, int] = {c: 0 for c in CLASSES}

    # iterate per source dataset (each top-level dir under input)
    for source_dir in sorted(p for p in in_root.iterdir() if p.is_dir()):
        log.info("processing source: %s", source_dir.name)
        class_dirs = _find_class_dirs(source_dir)
        if not class_dirs:
            log.warning("no recognised class folders under %s", source_dir)
            continue
        for class_dir in class_dirs:
            target_label = LABEL_MAP[class_dir.name.lower()]
            n = _copy_class(class_dir, out_root / target_label, prefix=source_dir.name)
            totals[target_label] += n
            log.info("  %-32s %s → %s (%d images)", class_dir.relative_to(in_root), class_dir.name, target_label, n)

    log.info("---- totals ----")
    for k, v in totals.items():
        log.info("  %-12s %d", k, v)

    # sanity-check: refuse to produce a wildly imbalanced empty dataset
    if min(totals.values()) == 0:
        raise SystemExit("ERROR: at least one class has 0 images — check input layout")


if __name__ == "__main__":
    main()
