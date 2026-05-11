"""Synthetic test for ml.prepare_dataset — proves the remap walks the
expected directory shape and the LABEL_MAP filters everything else out."""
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


def test_remaps_known_classes_and_skips_others(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    prepared = tmp_path / "prepared"

    # source A — has the three classes we want and one to drop
    for label, n in [("sad", 3), ("fear", 2), ("neutral", 4), ("happy", 5)]:
        for i in range(n):
            _write_blank(raw / "fer2013" / "train" / label / f"img_{i}.jpg")

    # source B — uses a synonym (`sadness`) and an unrelated class (`angry`)
    for label, n in [("sadness", 2), ("angry", 3)]:
        for i in range(n):
            _write_blank(raw / "face-expression" / label / f"x_{i}.png")

    monkeypatch.setattr(sys, "argv", [
        "prepare_dataset",
        "--input", str(raw),
        "--output", str(prepared),
        "--clean",
    ])
    prepare_dataset.main()

    assert sorted(p.name for p in prepared.iterdir()) == ["anxiety", "depression", "neutral"]
    assert len(list((prepared / "depression").iterdir())) == 5   # 3 sad + 2 sadness
    assert len(list((prepared / "anxiety").iterdir())) == 2      # 2 fear
    assert len(list((prepared / "neutral").iterdir())) == 4      # 4 neutral
    # happy/angry must have been dropped
    assert not (prepared / "happy").exists()
    assert not (prepared / "angry").exists()


def test_empty_class_aborts(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    prepared = tmp_path / "prepared"
    # only sad — anxiety + neutral will be empty
    _write_blank(raw / "fer2013" / "sad" / "img.jpg")

    monkeypatch.setattr(sys, "argv", [
        "prepare_dataset",
        "--input", str(raw),
        "--output", str(prepared),
        "--clean",
    ])
    with pytest.raises(SystemExit):
        prepare_dataset.main()
