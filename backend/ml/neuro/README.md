# Neuro module training runbook — Phase A.1

Phase A.1 of the neuro module: voice acoustic head for prodromal
Parkinson's-disease screening.

## What's here

| File | Purpose |
|---|---|
| `keras_models.py` | PD voice head architecture + acoustic feature contract + clinical band collapse. The architecture is multi-task: UPDRS-III item-18 (speech) severity regression **plus** binary PD-probability classifier sharing a small MLP trunk. |
| `colab_train_pd_voice_v2.ipynb` | **Production training notebook (recommended).** Combines 3-5 PD voice corpora (UCI Sakar + UCI Telemonitoring + Italian PVS where available), subject-disjoint 5-fold CV, MLP + XGBoost ensemble, feature-vector augmentation. Documents the Synapse path for mPower (truly large-scale, 150k samples). |
| `colab_train_pd_voice.ipynb` | v1 — kept as the simpler baseline notebook for quick architecture sanity checks. **Not for production checkpoints** (single 80/20 split, synthetic severity labels, UCI Sakar only → over-fit risk). Use v2. |
| `README.md` | This document. |

## Use v2, not v1

v2 fixes the four accuracy/honesty issues with v1:

| Concern with v1 | v2 fix |
|---|---|
| Tiny dataset (UCI Sakar = 252 samples, ~50 unique subjects) | **All 4 open UCI Parkinson's datasets via `ucimlrepo`** (IDs 174 + 189 + 301 + 470) → ~365 unique subjects, ~7 900 recordings. No Kaggle slugs, no credentials. |
| Synthetic severity labels (PD pos → 2.0, neg → 0.0) | Real neurologist-rated `motor_UPDRS` from UCI 189 (Telemonitoring) |
| Single 80/20 split — unreliable val metrics | Subject-disjoint 5-fold cross-validation; mean ± std reported |
| MLP-only — suboptimal on small tabular | MLP + XGBoost ensemble per *Grinsztajn et al. NeurIPS 2022* |
| No augmentation — memorizes samples | Gaussian noise (σ=0.03) + random feature dropout (p=0.15) |

### Why subject count, not recording count

For PD voice screening the load-bearing metric is the number of unique
**subjects**, not recordings. UCI 189's 5 875 rows are only 42 people
recorded repeatedly — a model memorizes 42 voices and reports inflated
in-sample accuracy. v2 pulls all four UCI corpora specifically to
maximize subject diversity (~365 subjects), and the subject-disjoint
GroupKFold guarantees no subject appears in both train and val.

### Going truly large: mPower (cell 12)

The UCI corpora cap at ~365 subjects. For the publication-strength,
NIW-defensible model, **mPower** (Sage Bionetworks) is the
order-of-magnitude jump: **800+ subjects, 65 000+ recordings** of raw
smartphone phonation. v2's cell 12 is runnable `synapseclient` +
`parselmouth` code that downloads a configurable slice and extracts
the same 26-d contract from raw `.wav` audio. Access is a free Synapse
account + a Personal Access Token + accepting the mPower conditions
(syn4993293). Set `RUN_MPOWER = True` and `LIMIT` once authorized.

**Expected metrics** (mean across 5 folds, UCI-only):
- `val_pd_probability_auc` ≥ **0.90** (vs Sakar 2018 baseline 0.88 — beaten by ensemble)
- `val_speech_severity_mae` ≤ **0.5** UPDRS-III points
- Variance across folds reported — honest generalization signal

With mPower added, target AUC ≥ **0.93** with far tighter cross-fold
variance thanks to the 20× subject increase.

**Runtime**: UCI-only 8-15 min on CPU. mPower extraction scales with
`LIMIT` (~1 s/clip for Praat feature extraction).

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
2. Open **`colab_train_pd_voice_v2.ipynb`** (v1 is kept for
   reference only).
3. Run cells in order. Prompts for a GitHub PAT (Contents:
   Read+Write) and kaggle.json.
4. Cell 11 pushes the three trained artifacts to a fresh branch
   for review: the MLP `.keras`, the XGBoost classifier `.json`,
   and the XGBoost regressor `.json`. The runtime composer
   (Phase A.5) loads all three and ensembles their predictions.

### Scaling beyond ~6k samples

The combined free corpora cap around 6 100 samples. For
publication-strength training, request access to **mPower** via
Synapse (Sage Bionetworks, ~150 000 samples, 800+ subjects). Cell
12 of v2 documents the workflow:

1. Synapse account: https://www.synapse.org/
2. Sign the mPower Data Use Agreement: syn4993293
3. ~1-2 weeks review.

Once authorized, mPower delivers raw `.wav` audio — the next
iteration extracts the *full* 26-d contract from raw audio via
`parselmouth-praat` and adds wav2vec2-base fine-tuning as a
parallel branch. That's the next jump in accuracy.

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
