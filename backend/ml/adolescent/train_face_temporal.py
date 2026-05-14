"""
Two-stage trainer for the Adolescent face-temporal model.

STAGE 1 — Frame-level pretrain on a public face-emotion corpus.
  Goal: give the CNN a useful initial representation. The corpus only
  has emotion labels (7 classes), so we project each label to an 8-d
  soft construct target via `emotion_to_construct_target` and minimise
  binary cross-entropy against it. This bootstraps the conv weights
  without inventing labels we don't have.

  Recommended corpora (one is fine; combining helps):
    - AffectNet     (manual subset, 7-class)
    - FER+          (10-vote majority over FER-2013)
    - RAF-DB        (single-label, basic emotions)

STAGE 2 — Sequence-level fine-tune on labeled clips.
  Goal: learn temporal patterns once we have multi-frame clips with
  construct labels (initially weakly-supervised by aggregating the
  pretrained model's frame predictions; later, by direct counselor
  annotation from real screenings).

This script is intentionally Colab-ready: no env-specific paths, no
implicit GPU, a single CLI surface. Drop into Colab, mount Drive, point
DATA_ROOT at your dataset, run.

USAGE (Colab):

    !python train_face_temporal.py \\
        --stage 1 \\
        --data-root /content/drive/MyDrive/datasets/affectnet \\
        --csv-train manual_set/train.csv \\
        --csv-val   manual_set/val.csv \\
        --epochs 30 --batch-size 128 --lr 3e-4 \\
        --out /content/drive/MyDrive/tessera/face_temporal_stage1.pt

Then (later, once you have clip data):

    !python train_face_temporal.py \\
        --stage 2 \\
        --pretrained /content/drive/MyDrive/tessera/face_temporal_stage1.pt \\
        --clip-csv /content/drive/MyDrive/datasets/clips/train.csv \\
        --epochs 15 --batch-size 32 --lr 1e-4 \\
        --out /content/drive/MyDrive/tessera/face_temporal_stage2.pt
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Path-insensitive import: works both as `python train_face_temporal.py`
# from this directory and as `python -m backend.ml.adolescent.train_face_temporal`
# from the project root.
try:
    from face_temporal_model import (
        CONSTRUCTS,
        N_CONSTRUCTS,
        AdolescentFaceTemporalNet,
        FaceFrameCNN,
        FrameLevelHead,
        emotion_to_construct_target,
    )
except ImportError:  # running as a package
    from .face_temporal_model import (  # type: ignore
        CONSTRUCTS,
        N_CONSTRUCTS,
        AdolescentFaceTemporalNet,
        FaceFrameCNN,
        FrameLevelHead,
        emotion_to_construct_target,
    )


log = logging.getLogger("train_face_temporal")

IMG_SIZE = 64
NORMALISE_MEAN = (0.485, 0.456, 0.406)
NORMALISE_STD = (0.229, 0.224, 0.225)


# =====================================================================
# Stage 1 — frame-level pretrain
# =====================================================================

@dataclass
class FrameSample:
    path: str
    emotion: int  # index into _EMOTION_ORDER


class FrameEmotionDataset(Dataset):
    """Reads a CSV of (relative_path, emotion_index) lines.

    Expected emotion vocabulary: angry=0, disgust=1, fear=2, happy=3,
    neutral=4, sad=5, surprise=6. (AffectNet's 8-class label set
    includes "contempt"; remap or drop it before passing to this
    loader.)
    """

    def __init__(self, data_root: str, csv_path: str, augment: bool = False):
        self.data_root = Path(data_root)
        self.augment = augment
        self.samples: List[FrameSample] = []
        with open(self.data_root / csv_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            for row in reader:
                if not row:
                    continue
                path, label = row[0], int(row[1])
                if 0 <= label <= 6:
                    self.samples.append(FrameSample(path=path, emotion=label))

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: str) -> np.ndarray:
        # Avoid OpenCV here — Colab images are typically JPEG/PNG and
        # PIL is sufficient. Keeping deps light = faster Colab boot.
        from PIL import Image
        img = Image.open(self.data_root / path).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return arr.transpose(2, 0, 1)  # (3, H, W)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        x = self._load_image(s.path)
        if self.augment:
            x = self._augment(x)
        x = (x - np.array(NORMALISE_MEAN).reshape(3, 1, 1)) \
            / np.array(NORMALISE_STD).reshape(3, 1, 1)
        target = emotion_to_construct_target(s.emotion)  # (8,)
        return torch.from_numpy(x.astype(np.float32)), target

    @staticmethod
    def _augment(x: np.ndarray) -> np.ndarray:
        # Light, label-preserving — random horizontal flip + small
        # brightness jitter. No rotation / colour-channel shuffling
        # because they can change apparent affect.
        if np.random.rand() < 0.5:
            x = x[:, :, ::-1].copy()
        if np.random.rand() < 0.5:
            x = np.clip(x * np.random.uniform(0.85, 1.15), 0.0, 1.0)
        return x


def train_stage1(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device: %s", device)

    train_ds = FrameEmotionDataset(args.data_root, args.csv_train, augment=True)
    val_ds = FrameEmotionDataset(args.data_root, args.csv_val, augment=False)
    log.info("dataset sizes: train=%d val=%d", len(train_ds), len(val_ds))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=2, pin_memory=True)

    backbone = FaceFrameCNN().to(device)
    head = FrameLevelHead().to(device)
    params = list(backbone.parameters()) + list(head.parameters())
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    # BCEWithLogitsLoss against soft targets: the targets aren't hard
    # one-hot, so this is effectively a multi-label calibration objective.
    loss_fn = nn.BCEWithLogitsLoss()

    best_val = float("inf")
    for epoch in range(args.epochs):
        backbone.train(); head.train()
        tr_loss = 0.0
        n = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = head(backbone(x))
            loss = loss_fn(logits, y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            tr_loss += loss.item() * x.size(0)
            n += x.size(0)
        tr_loss /= max(n, 1)

        backbone.eval(); head.eval()
        val_loss = 0.0
        n = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device); y = y.to(device)
                logits = head(backbone(x))
                val_loss += loss_fn(logits, y).item() * x.size(0)
                n += x.size(0)
        val_loss /= max(n, 1)
        scheduler.step()

        log.info("epoch %d/%d  train=%.4f  val=%.4f  lr=%.2e",
                 epoch + 1, args.epochs, tr_loss, val_loss, scheduler.get_last_lr()[0])
        if val_loss < best_val:
            best_val = val_loss
            _save_stage1(args.out, backbone, head)
            log.info("  saved best to %s", args.out)


def _save_stage1(out_path: str, backbone: FaceFrameCNN, head: FrameLevelHead) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "stage": 1,
        "constructs": CONSTRUCTS,
        "backbone": backbone.state_dict(),
        "frame_head": head.state_dict(),
    }, out_path)


# =====================================================================
# Stage 2 — sequence-level fine-tune
# =====================================================================

@dataclass
class ClipSample:
    frame_paths: List[str]
    labels: torch.Tensor  # (8,) float — multi-label construct target


class FaceClipDataset(Dataset):
    """Reads a CSV where each row is:

        clip_id, n_frames, frame1_path, frame2_path, ..., frameN_path, <8 labels>

    Hardly anyone has this for adolescent screenings yet; the loader is
    here so a labeled clip set produced by counselor annotation slots in
    cleanly.
    """

    def __init__(self, csv_path: str, T: int = 16):
        self.T = T
        self.samples: List[ClipSample] = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)  # header
            for row in reader:
                n_frames = int(row[1])
                frames = row[2:2 + n_frames]
                labels = torch.tensor([float(v) for v in row[-N_CONSTRUCTS:]],
                                      dtype=torch.float32)
                self.samples.append(ClipSample(frame_paths=frames, labels=labels))

    def __len__(self) -> int:
        return len(self.samples)

    def _sample_indices(self, n: int) -> List[int]:
        if n <= self.T:
            return list(range(n)) + [n - 1] * (self.T - n)
        step = n / self.T
        return [int(i * step) for i in range(self.T)]

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        idxs = self._sample_indices(len(s.frame_paths))
        from PIL import Image
        frames = []
        mean = np.array(NORMALISE_MEAN).reshape(3, 1, 1)
        std = np.array(NORMALISE_STD).reshape(3, 1, 1)
        for i in idxs:
            img = Image.open(s.frame_paths[i]).convert("RGB")
            img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            arr = (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)
            arr = (arr - mean) / std
            frames.append(arr.astype(np.float32))
        seq = np.stack(frames, axis=0)  # (T, 3, H, W)
        return torch.from_numpy(seq), s.labels


def train_stage2(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device: %s", device)

    if not args.pretrained:
        raise SystemExit("--pretrained is required for stage 2")
    ckpt = torch.load(args.pretrained, map_location=device)
    backbone = FaceFrameCNN().to(device)
    backbone.load_state_dict(ckpt["backbone"])

    net = AdolescentFaceTemporalNet(backbone=backbone).to(device)

    dataset = FaceClipDataset(args.clip_csv, T=args.seq_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=True)

    optim = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(args.epochs):
        net.train()
        tr_loss = 0.0
        n = 0
        for seq, y in loader:
            seq = seq.to(device); y = y.to(device)
            logits = net(seq)
            loss = loss_fn(logits, y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            tr_loss += loss.item() * seq.size(0)
            n += seq.size(0)
        scheduler.step()
        log.info("epoch %d/%d  train=%.4f  lr=%.2e",
                 epoch + 1, args.epochs, tr_loss / max(n, 1),
                 scheduler.get_last_lr()[0])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"stage": 2, "constructs": CONSTRUCTS,
                "state_dict": net.state_dict()}, args.out)
    log.info("saved %s", args.out)


# =====================================================================
# CLI
# =====================================================================

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument("--data-root", type=str, default=".")
    p.add_argument("--csv-train", type=str, default="train.csv")
    p.add_argument("--csv-val", type=str, default="val.csv")
    p.add_argument("--clip-csv", type=str, default="clips.csv")
    p.add_argument("--pretrained", type=str, default="")
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()
    if args.stage == 1:
        train_stage1(args)
    else:
        train_stage2(args)


if __name__ == "__main__":
    main()
