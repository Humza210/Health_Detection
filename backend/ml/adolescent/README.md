# Adolescent model training — runbook

Phase B-2 — **face-temporal CNN-LSTM**, trained from scratch on
public face-emotion corpora, then sequence-fine-tuned on labeled
clip data.

## What's here

| File | Purpose |
|---|---|
| `face_temporal_model.py` | nn.Module classes — `FaceFrameCNN`, `FaceSequenceLSTM`, `ConstructHead`, `AdolescentFaceTemporalNet`. Random-init, no pretrained backbone. |
| `train_face_temporal.py` | Two-stage trainer (frame-level emotion pretrain → sequence fine-tune). Colab-friendly CLI. |
| `README.md` | This document. |

## Architecture (from scratch)

```
(B, T, 3, 64, 64) face crops
   │
   ▼
FaceFrameCNN
   Conv-BN-GELU(32)  → MaxPool
   Conv-BN-GELU(64)  → MaxPool
   Conv-BN-GELU(128) → MaxPool
   Conv-BN-GELU(256) → AdaptiveAvgPool   →  (B*T, 256)
   │
   ▼  reshape
(B, T, 256)
   │
   ▼
FaceSequenceLSTM
   2-layer LSTM, hidden=192, dropout=0.2 →  (B, 192)
   │
   ▼
ConstructHead
   Linear(192→96) + GELU + Dropout(0.3)
   Linear(96 → 8)                        →  (B, 8) logits
```

~1.4 M parameters total. Apply `torch.sigmoid` for `[0, 1]` construct
magnitudes that line up with the runtime composer.

## Stage 1 — frame-level pretrain

Run this once. Gives the CNN a useful initial representation from a
public face-emotion corpus before we have multi-frame clip data
labeled for our 8 constructs.

**Data format.** A CSV per split with two columns:

```
relpath,emotion
images/0001.png,3
images/0002.png,5
...
```

`emotion` ∈ `{0=angry, 1=disgust, 2=fear, 3=happy, 4=neutral, 5=sad, 6=surprise}`.

**Recommended corpora** (one suffices; combining helps):
- **AffectNet** (manual subset, 7-class). Best demographic coverage.
- **FER+** (10-vote majority over FER-2013). Free.
- **RAF-DB**. Already integrated in the Telehealth pipeline.

For AffectNet's 8-class label set (which includes "contempt"),
remap or drop the contempt class before exporting the CSV — the loader
ignores rows with `emotion` outside `[0, 6]`.

**Run (Colab):**

```python
!pip install -q torch pillow

!python train_face_temporal.py \
    --stage 1 \
    --data-root /content/drive/MyDrive/datasets/affectnet \
    --csv-train manual_set/train.csv \
    --csv-val   manual_set/val.csv \
    --epochs 30 --batch-size 128 --lr 3e-4 \
    --out /content/drive/MyDrive/tessera/face_temporal_stage1.pt
```

The script targets `cuda` automatically when available and falls back
to CPU otherwise.

**Loss.** `BCEWithLogitsLoss` against soft 8-d targets derived from
the emotion label via the construct projection matrix in
`face_temporal_model._FER_TO_CONSTRUCTS` — same matrix as the runtime
stub, so a stage-1-only checkpoint already matches the stub's
behaviour and only improves on it.

## Stage 2 — sequence fine-tune

Once you have multi-frame clips with construct labels — either from
counselor annotation of real Tessera screenings or from a held-out
labeled study — fine-tune the full CNN+LSTM.

**Data format.** CSV where each row is:

```
clip_id, n_frames, frame1.png, frame2.png, ..., frameN.png, l0, l1, l2, l3, l4, l5, l6, l7
```

`l0…l7` are the construct labels in `CONSTRUCTS` order (see
`face_temporal_model.py`).

**Run (Colab):**

```python
!python train_face_temporal.py \
    --stage 2 \
    --pretrained /content/drive/MyDrive/tessera/face_temporal_stage1.pt \
    --clip-csv  /content/drive/MyDrive/datasets/clips/train.csv \
    --seq-len 16 --epochs 15 --batch-size 32 --lr 1e-4 \
    --out /content/drive/MyDrive/tessera/face_temporal_stage2.pt
```

The stage-2 checkpoint is the artifact the production runtime loads.

## Deploying the checkpoint

Drop the `.pt` file onto the backend host and set:

```
ADOLESCENT_FACE_MODEL_PATH=/path/to/face_temporal_stage2.pt
```

The runtime adapter
(`app/modules/adolescent/services/face_temporal.py::get_trained_model`)
loads it lazily on first inference and uses it from then on; if the
env var is unset or the file is missing, the runtime falls back to
the stub. So you can ship the trained model without coupling its
release to a backend deploy — just upload + set the env var + restart.

## What's deliberately NOT here

- Pretrained backbones. You asked for **from scratch**, so the
  random-init CNN is the trunk. (A pretrained-EfficientNet variant
  would be ~3 lines if we ever pivot — `torchvision.models.efficientnet_b0(weights=...)` slots in as a drop-in replacement for `FaceFrameCNN`.)
- Augmentation beyond a light horizontal flip + brightness jitter.
  Rotation / colour shuffling can change apparent affect.
- Self-supervised pretraining. SimCLR / MAE on a face corpus is the
  obvious next move if data scales hit a wall.
