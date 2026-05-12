"""Synthetic test for ml.prepare_dataset — proves the remap walks the
expected directory shape and produces the 7-class FER-2013 layout."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

# allow `python -m ml.*` style imports in tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import prepare_dataset  # noqa: E402


def _write_blank(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (123, 45, 67)).save(path)


def test_remaps_all_seven_classes(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    prepared = tmp_path / "prepared"

    # source A — has all 7 emotions with a few synonyms mixed in
    counts_a = {
        "angry": 3, "disgust": 2, "fear": 2, "happy": 4,
        "neutral": 5, "sad": 3, "surprise": 2,
    }
    for label, n in counts_a.items():
        for i in range(n):
            _write_blank(raw / "fer2013" / "train" / label / f"img_{i}.jpg")

    # source B — synonyms (`sadness`, `fearful`) and unknown folder (`other`)
    for label, n in [("sadness", 2), ("fearful", 1), ("other", 5)]:
        for i in range(n):
            _write_blank(raw / "face-expression" / label / f"x_{i}.png")

    monkeypatch.setattr(sys, "argv", [
        "prepare_dataset",
        "--input", str(raw),
        "--output", str(prepared),
        "--clean",
    ])
    prepare_dataset.main()

    expected = {"angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"}
    assert {p.name for p in prepared.iterdir()} == expected

    assert len(list((prepared / "sad").iterdir())) == 5         # 3 sad + 2 sadness
    assert len(list((prepared / "fear").iterdir())) == 3        # 2 fear + 1 fearful
    assert len(list((prepared / "happy").iterdir())) == 4
    assert len(list((prepared / "neutral").iterdir())) == 5
    assert len(list((prepared / "angry").iterdir())) == 3
    assert len(list((prepared / "disgust").iterdir())) == 2
    assert len(list((prepared / "surprise").iterdir())) == 2
    # `other/` was unknown — should not produce a folder
    assert not (prepared / "other").exists()


def test_empty_class_aborts(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    prepared = tmp_path / "prepared"
    # only `sad` — most classes will be empty
    _write_blank(raw / "fer2013" / "sad" / "img.jpg")

    monkeypatch.setattr(sys, "argv", [
        "prepare_dataset",
        "--input", str(raw),
        "--output", str(prepared),
        "--clean",
    ])
    with pytest.raises(SystemExit):
        prepare_dataset.main()
