"""
Face-temporal model — from-scratch CNN + LSTM in PyTorch.

Architecture (no pretrained backbone — random init, end-to-end trained):

  ┌─────────────────────────────────────────────────────────────────┐
  │ INPUT  (B, T, 3, 64, 64)   batch of T-frame face crops           │
  │                                                                  │
  │  ┌──────────── FaceFrameCNN ─────────────┐                       │
  │  │ Conv-BN-ReLU(32)  → MaxPool          │                       │
  │  │ Conv-BN-ReLU(64)  → MaxPool          │                       │
  │  │ Conv-BN-ReLU(128) → MaxPool          │                       │
  │  │ Conv-BN-ReLU(256) → AdaptiveAvgPool  │   per-frame embedding │
  │  └────────────────┬─────────────────────┘   (B*T, 256)           │
  │                   │ reshape to (B, T, 256)                       │
  │  ┌────────────── LSTM ─────────────────┐                         │
  │  │ 2-layer, hidden=192, dropout=0.2    │   final hidden state    │
  │  │ ↓ (B, 192)                          │                         │
  │  └─────────────────────────────────────┘                         │
  │                                                                  │
  │  ┌────────── ConstructHead ────────────┐                         │
  │  │ Linear(192 → 96) + GELU + Dropout   │                         │
  │  │ Linear(96  → 8)                     │                         │
  │  └─────────────────────────────────────┘                         │
  │                                                                  │
  │ OUTPUT  (B, 8)  per-construct logits                              │
  └─────────────────────────────────────────────────────────────────┘

The 8 constructs are the same vocabulary the rest of the Adolescent
module uses (see app/modules/adolescent/schemas/screening.py). We train
on a frame-level emotion corpus (AffectNet / FER+ / RAF-DB) by mapping
the 7-emotion label to a soft target over our 8 constructs via the same
weight matrix as the runtime stub — that lets us bootstrap supervision
from publicly available labels until we collect adolescent-specific
ground truth.

OOP design: three nn.Module subclasses with explicit roles, so each
piece can be swapped (e.g. replace the FaceFrameCNN with a vision-
transformer trunk later) without re-touching the rest. The composite
AdolescentFaceTemporalNet just wires them.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ordered list of constructs — must match the runtime stub. Index 0 is
# social_anxiety; index 7 is somatic. The trained checkpoint emits logits
# in this exact order.
CONSTRUCTS: Tuple[str, ...] = (
    "social_anxiety",
    "school_stress",
    "low_mood",
    "withdrawal",
    "irritability",
    "sleep_distress",
    "peer_conflict",
    "somatic",
)
N_CONSTRUCTS = len(CONSTRUCTS)

# Map from 7-class FER labels (FER+ / AffectNet basic emotions) into the
# 8 construct logits, used during pretraining when we only have emotion
# ground truth. Each row sums to 1.0 over constructs. Identical to the
# runtime stub matrix in app/modules/adolescent/services/face_temporal.py
# so the trained head can later be A/B'd against the stub fairly.
_EMOTION_ORDER = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
_FER_TO_CONSTRUCTS = {
    "angry":    {"irritability": 0.55, "peer_conflict": 0.30, "school_stress": 0.15},
    "disgust":  {"somatic": 0.45, "irritability": 0.30, "withdrawal": 0.25},
    "fear":     {"social_anxiety": 0.55, "school_stress": 0.25, "somatic": 0.20},
    "happy":    {"social_anxiety": 0.0},  # happy is "no construct" → zero vector
    "neutral":  {"withdrawal": 0.45, "low_mood": 0.30, "sleep_distress": 0.25},
    "sad":      {"low_mood": 0.55, "withdrawal": 0.25, "sleep_distress": 0.20},
    "surprise": {"social_anxiety": 0.40, "irritability": 0.30, "peer_conflict": 0.30},
}


def emotion_to_construct_target(emotion_label: int) -> torch.Tensor:
    """Convert a 7-class emotion index into an 8-d soft target vector.

    Used as the pretraining target when only emotion labels are available.
    """
    name = _EMOTION_ORDER[emotion_label]
    weights = _FER_TO_CONSTRUCTS.get(name, {})
    target = torch.zeros(N_CONSTRUCTS, dtype=torch.float32)
    for k, w in weights.items():
        target[CONSTRUCTS.index(k)] = w
    return target


# ---------------------------------------------------------------------
# CNN backbone — small, deliberate. ~1.1 M parameters.
# ---------------------------------------------------------------------
class ConvBlock(nn.Module):
    """3x3 Conv → BN → GELU → optional MaxPool. Composition primitive
    so the backbone stays readable."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(F.gelu(self.bn(self.conv(x))))


class FaceFrameCNN(nn.Module):
    """Per-frame face → 256-d embedding. Input expected as (B, 3, 64, 64).

    Trained from random init in two phases:
      1. Pretrain end-to-end with a soft-target emotion-to-construct
         cross-entropy on AffectNet / FER+ / RAF-DB (frame-level).
      2. Freeze BN running stats but keep the conv weights trainable,
         then fine-tune as the front-end of the temporal stack.
    """

    EMBED_DIM = 256

    def __init__(self):
        super().__init__()
        self.b1 = ConvBlock(3, 32)
        self.b2 = ConvBlock(32, 64)
        self.b3 = ConvBlock(64, 128)
        self.b4 = ConvBlock(128, 256, pool=False)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        x = self.pool(x).flatten(1)
        return x  # (B, 256)


# ---------------------------------------------------------------------
# Auxiliary head for stage-1 pretraining (frame-level emotion -> construct).
# ---------------------------------------------------------------------
class FrameLevelHead(nn.Module):
    """Maps a per-frame embedding to the 8 construct logits. Trained
    against soft targets derived from emotion labels."""

    def __init__(self, in_dim: int = FaceFrameCNN.EMBED_DIM):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 64)
        self.fc2 = nn.Linear(64, N_CONSTRUCTS)
        self.drop = nn.Dropout(0.2)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(emb))))


# ---------------------------------------------------------------------
# LSTM head — consumes a sequence of frame embeddings.
# ---------------------------------------------------------------------
class FaceSequenceLSTM(nn.Module):
    """T frame embeddings → final hidden state. Stage-2 training takes
    the pretrained FaceFrameCNN, freezes / fine-tunes it, and stacks
    this on top for the temporal pattern."""

    HIDDEN = 192
    LAYERS = 2

    def __init__(self, in_dim: int = FaceFrameCNN.EMBED_DIM):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=self.HIDDEN,
            num_layers=self.LAYERS,
            batch_first=True,
            dropout=0.2 if self.LAYERS > 1 else 0.0,
            bidirectional=False,
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, 256). LSTM returns (output, (h_n, c_n)).
        _, (h_n, _) = self.lstm(seq)
        # h_n: (num_layers, B, H). Take the final layer's hidden state.
        return h_n[-1]


class ConstructHead(nn.Module):
    """Sequence-level construct head: LSTM final hidden → 8 logits."""

    def __init__(self, in_dim: int = FaceSequenceLSTM.HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 96)
        self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(96, N_CONSTRUCTS)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(h))))


# ---------------------------------------------------------------------
# Composite network — Stage 2 inference target.
# ---------------------------------------------------------------------
class AdolescentFaceTemporalNet(nn.Module):
    """Frame-level CNN + temporal LSTM + construct head, end-to-end.

    Input: (B, T, 3, 64, 64). Output: (B, 8) logits.
    Apply torch.sigmoid for the 0..1 construct magnitudes used by the
    runtime composer.
    """

    def __init__(self, backbone: FaceFrameCNN | None = None,
                 lstm: FaceSequenceLSTM | None = None,
                 head: ConstructHead | None = None):
        super().__init__()
        self.backbone = backbone or FaceFrameCNN()
        self.lstm = lstm or FaceSequenceLSTM()
        self.head = head or ConstructHead()

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.dim() != 5:
            raise ValueError(
                f"frames must be (B, T, 3, 64, 64); got shape {tuple(frames.shape)}"
            )
        B, T, C, H, W = frames.shape
        flat = frames.view(B * T, C, H, W)
        emb = self.backbone(flat)             # (B*T, 256)
        emb = emb.view(B, T, -1)              # (B, T, 256)
        h = self.lstm(emb)                    # (B, 192)
        return self.head(h)                   # (B, 8)

    @torch.no_grad()
    def predict_constructs(self, frames: torch.Tensor) -> torch.Tensor:
        """Sigmoid'd construct scores in [0, 1]."""
        return torch.sigmoid(self.forward(frames))


__all__ = [
    "CONSTRUCTS",
    "N_CONSTRUCTS",
    "AdolescentFaceTemporalNet",
    "FaceFrameCNN",
    "FaceSequenceLSTM",
    "FrameLevelHead",
    "ConstructHead",
    "emotion_to_construct_target",
]
