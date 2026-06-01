# Neuro module training runbook — Phase A.1

Phase A.1 of the neuro module: voice acoustic head for prodromal
Parkinson's-disease screening.

## What's here

| File | Purpose |
|---|---|
| `keras_models.py` | PD voice head architecture + acoustic feature contract + clinical band collapse. The architecture is multi-task: UPDRS-III item-18 (speech) severity regression **plus** binary PD-probability classifier sharing a small MLP trunk. |
| `colab_train_pd_voice.ipynb` | End-to-end Colab notebook: downloads UCI Sakar + Czech corpora, extracts the 26-d acoustic feature vector, trains the multi-task head, pushes the checkpoint to a fresh branch. |
| `README.md` | This document. |

## Architecture

```
(B, 26) acoustic feature vector
    │   jitter (5) + shimmer (6) + HNR/NHR (2)
    │   + f0 stats (4) + MFCC mean (5) + PPE/DFA/RPDE (3)
    │   + spectral centroid (1)
    ▼
Normalization (per-batch z-score; mean/std baked into the saved model)
    ▼
Dense(128) → BN → GELU → Dropout(0.30)
    ▼
Dense(64) → BN → GELU → Dropout(0.30)
    │
    ├── Dense(1, linear)   →  speech_severity   (0..4 UPDRS-III item-18)
    └── Dense(1, sigmoid)  →  pd_probability    (binary)
```

~30k parameters total. Trains in ~3 minutes on CPU.

## Why this architecture (and not a CNN over spectrograms)

Phase A.1 ships the feature-vector model and not a CNN-over-spectrogram
because:

1. **Cross-corpus generalization.** The 2025 MDPI Bioengineering
   systematic review (12/11/1279) flagged that raw-audio CNNs trained
   on UCI Sakar fail to generalize to PC-GITA — different recording
   rigs, different feature distributions. Tabular acoustic features
   (Praat-style) are recording-rig-invariant by construction.

2. **Literature anchoring.** Every public PD voice benchmark — Little
   2009, Tsanas 2012, Sakar 2018, Arora 2021 — reports sensitivity /
   specificity on tabular acoustic features. The Phase A.1 paper
   target is "head-to-head with the published baselines" — easier
   when our input matches theirs.

3. **FDA submission surface.** A 30k-parameter MLP over 26 named
   features is auditable. A black-box CNN is not.

4. **Speed of iteration.** Trains in 3 minutes on CPU; the team can
   sweep hyperparameters and cross-corpus splits in a single afternoon.

A future Phase A.2 may add a CNN-over-spectrogram branch that fuses
with this head. The feature-vector model stays the deployable baseline.

## Corpora

| Corpus | Subjects | Access | License |
|---|---|---|---|
| **UCI Sakar 2018** | 188 PD / 64 HC | Kaggle: `vikasukani/parkinsons-disease-data-set` | Open |
| **Czech PD Speech Corpus (Rusz)** | ~60 PD + matched HC | Direct download from authors' page | CC BY 4.0 |
| **PC-GITA** | ~100 Spanish | Request-only — *evaluation-only*, not training | Academic |

Train on UCI Sakar + Czech, **hold PC-GITA out** for cross-corpus
generalization assessment (this is the Phase A.1 publication's
headline number).

## Run (Colab)

1. `Runtime → Change runtime type → CPU` (training is fast; GPU
   wastes a Colab session).
2. Open `colab_train_pd_voice.ipynb`.
3. Run cells in order. Prompts for a GitHub PAT (Contents:
   Read+Write) and kaggle.json.
4. Cell 12 pushes the trained `.keras` to a fresh branch for review.

## Expected metrics (cell 11 reports)

| Metric | Target | Literature baseline |
|---|---|---|
| `val_speech_severity_mae` (item-18 regression) | < 0.55 | Tsanas 2012: 0.32 in-sample on Tsanas's own data |
| `val_pd_probability_auc` | > 0.85 | Sakar 2018: 0.88 on UCI Sakar |
| Cross-corpus generalization to PC-GITA (sens / spec) | > 0.70 / 0.70 | Arora 2021 (PVI): 0.67 / 0.67 voice-only |

## Output contract

The trained model saves to
`backend/ml/checkpoints/neuro/pd_voice.keras`. Inputs are a (B, 26)
feature vector in the order pinned in `keras_models.ACOUSTIC_FEATURES`.
Outputs are a dict:

```python
{
    "speech_severity": np.ndarray,  # (B, 1) in 0..4 UPDRS-III scale
    "pd_probability":  np.ndarray,  # (B, 1) sigmoid in 0..1
}
```

Apply `severity_to_band(s)` to map the regression output to a
clinical band — that's what the runtime composer (Phase A.5) uses
to decide when to surface a "refer to neurology" flag.
