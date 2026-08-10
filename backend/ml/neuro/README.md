# Neuro module training runbook

Training runbook for the neuro module's voice acoustic head (prodromal
Parkinson's-disease screening). The module itself is at Phase A.5 —
voice, face and fusion endpoints are all live; this document covers only
the voice head's training.

## What's here

| File | Purpose |
|---|---|
| `keras_models.py` | PD voice head architecture + acoustic feature contract + clinical band collapse. The architecture is multi-task: UPDRS-III item-18 (speech) severity regression **plus** binary PD-probability classifier sharing a small MLP trunk. |
| `colab_train_pd_voice_v2.ipynb` | **Production training notebook.** Combines 3 PD voice corpora (UCI 174 Little + UCI 189 Telemonitoring + the Sakar 2018 Kaggle mirror), 5-fold `GroupKFold` CV, MLP + XGBoost ensemble, feature-vector augmentation. Cell 24 documents the Synapse path for mPower (unrun scaffolding). Committed **with no cell outputs** — see "Reproducing the reported figure" below. |
| `colab_train_pd_voice.ipynb` | v1 — kept as the simpler baseline notebook for quick architecture sanity checks. **Not for production checkpoints** (single 80/20 split, synthetic severity labels, UCI Sakar only → over-fit risk). Use v2. |
| `README.md` | This document. |

## Use v2, not v1

v2 fixes the four accuracy/honesty issues with v1:

| Concern with v1 | v2 fix |
|---|---|
| Tiny dataset (UCI Sakar = 252 samples, ~50 unique subjects) | Three corpora → 325 biological subjects, 6 826 recordings. UCI 174 + 189 come from `ucimlrepo` (no credentials); Sakar 2018 comes from a **Kaggle mirror that does need a `kaggle.json` token**. UCI 301 and 470 are *not* fetched — cell 10 notes `ucimlrepo` cannot serve them. |
| Synthetic severity labels (PD pos → 2.0, neg → 0.0) | Real neurologist-rated `motor_UPDRS` from UCI 189 (Telemonitoring), rescaled `/27` to the item-18 range. The other two corpora still get the 2.0 / 0.0 proxy. |
| Single 80/20 split — unreliable val metrics | 5-fold `GroupKFold` grouped by subject id; mean ± std reported. See the grouping caveat below — it is not fully subject-disjoint. |
| MLP-only — suboptimal on small tabular | MLP + XGBoost ensemble per *Grinsztajn et al. NeurIPS 2022* |
| No augmentation — memorizes samples | Gaussian noise (σ=0.03) + random feature dropout (p=0.15) |

### Why subject count, not recording count

For PD voice screening the load-bearing metric is the number of unique
**subjects**, not recordings. UCI 189's 5 875 rows are only 42 people
recorded repeatedly — a model memorizes 42 voices and reports inflated
in-sample accuracy. v2 pools three corpora specifically to widen subject
diversity to 325 people.

### Known caveats on the grouping and the labels

Two issues are open; both inflate the reported CV number by an unmeasured
amount. Do not quote the figure without them.

**1. The `GroupKFold` is not fully subject-disjoint.** Cell 12 derives
the group key from whichever column matches
`subject#` / `subject` / `id` / `patient_id` / `name`. For UCI 189
(`subject#` → 42 groups) and Sakar 2018 (`id` → 252 groups) that is the
subject. For UCI 174 the match is `name`, whose values are
per-*recording* (`phon_R01_S01_1`, `phon_R01_S01_2`, …) — so its 195
rows from 31 people become 195 groups, and one person's recordings can
land in both train and val. The pipeline forms **489 groups, not 325**.
UCI 174 is 2.9% of rows so the direct effect is small, but it is
precisely the recording-level leak the manuscript criticises in prior
work. Fix: parse the subject out of `name` (`phon_R01_S01_1` → `S01`)
before building the group key.

**2. Corpus identity is nearly a label, and is readable from the
features.** UCI 189 has no status column, so cell 12 assigns
`pd_label = 1.0` to all 5 875 of its rows; the pooled set is ~96% PD.
Feature coverage differs per corpus — `f0_mean` / `f0_min` / `f0_max`
are supplied only by UCI 174 (`MDVP:Fo/Flo/Fhi`) and `mfcc_mean_1..5`
only by Sakar 2018 — so "neither group present" identifies UCI 189,
which is 100% PD. Grouping by subject cannot break this, because
subjects nest inside corpora and every fold sees all three corpora on
both sides. A **leave-one-corpus-out** evaluation is the check that
separates dysphonia signal from corpus fingerprint; it has not been run.

Note also that only 2 of the 26 features (`f0_std`, `spectral_centroid`)
are absent from *all three* corpora and neutral-filled — not 5, as the
manuscript's limitation (3) currently states.

### Going truly large: mPower (cell 24)

The three pooled corpora cap at 325 subjects. For a
publication-strength model, **mPower** (Sage Bionetworks) is the
order-of-magnitude jump: **800+ subjects, 65 000+ recordings** of raw
smartphone phonation. v2's cell 24 is `synapseclient` + `parselmouth`
code that downloads a configurable slice and extracts the same 26-d
contract from raw `.wav` audio. It has never been run — access needs a
free Synapse account, a Personal Access Token, and acceptance of the
mPower conditions (syn4993293). Set `RUN_MPOWER = True` and `LIMIT`
once authorized.

**Last reported metrics** (mean ± std across 5 folds, three corpora, no
mPower) — subject to both caveats above:
- ensemble `ens_auc` **0.978 ± 0.009** (vs Sakar 2018 baseline 0.88).
  Recorded in the subject line of commit `e1e600c`, which is the only
  place in the repo it is written down.
- ensemble `ens_mae` **0.35 ± 0.05** UPDRS-III points. This appears only
  in `paper/parkinsons_voice_screening.tex` Table 1; unlike the AUC it
  has no commit-message record, so its provenance is weaker still.

## Reproducing the reported figure

**It is not reproducible from what is committed.** The notebook is
stored with every code cell's outputs stripped, so 0.978 ± 0.009 appears
nowhere in it; the only record is the commit subject of `e1e600c`, which
cell 22 generates automatically from that run's `mdf['ens_auc']`. The
committed checkpoints cannot be used to recompute it either — they come
from cell 20, which trains on all data with no fold held out.

To regenerate it, re-run the training:

**Data** (none is vendored in the repo):
- UCI 174 + 189 — fetched by `ucimlrepo`; no credentials, but outbound
  access to `archive.ics.uci.edu` is required.
- Sakar 2018 — Kaggle mirror
  `dipayanbiswas/parkinsons-disease-speech-signal-features`; needs a
  `kaggle.json` API token, which cell 8 uploads interactively.

**Cells to run**, in order, on a Colab CPU runtime:

| Cell | Purpose |
|---|---|
| 2 | install deps |
| 6 | clone the repo for `keras_models.py` (prompts for a GitHub PAT) |
| 8 | Kaggle credentials |
| 10 | download the three corpora |
| 12 | map each corpus to the 26-d contract |
| 14 | assemble `X_full` / `y_*` / `subjects_full` |
| 16 | build the 5 folds |
| **18** | **per-fold MLP + XGBoost; prints the `ens_auc` mean ± std** |

Cells 4, 20 and 22 are needed only to save and push new checkpoints.
Cell 24 (mPower) is unrun scaffolding.

**Expect drift between runs.** Cell 18 seeds only the augmentation
(`augment_features(seed=fold_idx)`); Keras initialization, batch
shuffling and XGBoost's `subsample`/`colsample_bytree` are unseeded.
`GroupKFold` itself is deterministic, so the folds are stable.

**Runtime**: 8-15 min on CPU for the three corpora. mPower extraction
scales with `LIMIT` (~1 s/clip for Praat feature extraction).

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

The voice head is a feature-vector model and not a CNN-over-spectrogram
because:

1. **Cross-corpus generalization.** The 2025 MDPI Bioengineering
   systematic review (12/11/1279) flagged that raw-audio CNNs trained
   on UCI Sakar fail to generalize to PC-GITA — different recording
   rigs, different feature distributions. Tabular acoustic features
   (Praat-style) are recording-rig-invariant by construction.

2. **Literature anchoring.** Every public PD voice benchmark — Little
   2009, Tsanas 2012, Sakar 2018, Arora 2021 — reports sensitivity /
   specificity on tabular acoustic features. The paper target is
   "head-to-head with the published baselines" — easier when our input
   matches theirs.

3. **FDA submission surface.** A 30k-parameter MLP over 26 named
   features is auditable. A black-box CNN is not.

4. **Speed of iteration.** Trains in 3 minutes on CPU; the team can
   sweep hyperparameters and cross-corpus splits in a single afternoon.

A CNN-over-spectrogram branch may later fuse with this head. The
feature-vector model stays the deployable baseline.

## Corpora

What cell 10 actually downloads:

| Corpus | Subjects | Rows | Access | Label |
|---|---|---|---|---|
| **UCI 174 — Parkinsons (Little 2007)** | 31 | 195 | `ucimlrepo`, no credentials | `status` (binary) |
| **UCI 189 — Telemonitoring (Tsanas 2010)** | 42 | 5 875 | `ucimlrepo`, no credentials | none → all rows labelled PD; supplies `motor_UPDRS` |
| **Sakar 2018** | 252 | 756 | Kaggle mirror `dipayanbiswas/parkinsons-disease-speech-signal-features` — **needs `kaggle.json`** | `class` (binary) |

325 subjects, 6 826 rows, ~96% PD.

Not currently used, despite being referenced elsewhere in the project:
UCI 301 (Sakar 2013) and UCI 470 — cell 10 excludes both, noting
`ucimlrepo` cannot serve them; the Czech PD Speech Corpus (Rusz); and
PC-GITA. Holding PC-GITA out as a cross-corpus generalization set
remains the right evaluation, but no such run exists yet.

## Run (Colab)

1. `Runtime → Change runtime type → CPU` (training is fast; GPU
   wastes a Colab session).
2. Open **`colab_train_pd_voice_v2.ipynb`** (v1 is kept for
   reference only).
3. Run cells in order. Prompts for a GitHub PAT (Contents:
   Read+Write) and kaggle.json.
4. Cell 18 prints the per-fold and mean ± std CV metrics — this is
   the cell that produces the reported AUC.
5. Cell 22 pushes the three trained artifacts (from cell 20) to a
   fresh branch for review: the MLP `.keras`, the XGBoost classifier
   `.json`, and the XGBoost regressor `.json`. It uses `git add -f`
   because `.gitignore` excludes `*.keras` and
   `backend/ml/checkpoints/` without a negation for the `neuro/`
   subdirectory. The runtime composer loads all three and ensembles
   their predictions.

### Scaling beyond ~6.8k samples

The three free corpora cap at 6 826 rows. For publication-strength
training, request access to **mPower** via Synapse (Sage Bionetworks,
~150 000 samples, 800+ subjects). Cell 24 of v2 documents the workflow:

1. Synapse account: https://www.synapse.org/
2. Sign the mPower Data Use Agreement: syn4993293
3. ~1-2 weeks review.

Once authorized, mPower delivers raw `.wav` audio — the next
iteration extracts the *full* 26-d contract from raw audio via
`parselmouth-praat` and adds wav2vec2-base fine-tuning as a
parallel branch. That's the next jump in accuracy.

## Target metrics (cell 18 reports `ens_auc` / `ens_mae`)

| Metric | Target | Literature baseline |
|---|---|---|
| `ens_mae` (item-18 regression) | < 0.55 | Tsanas 2012: 0.32 in-sample on Tsanas's own data |
| `ens_auc` | > 0.85 | Sakar 2018: 0.88 on UCI Sakar |
| Cross-corpus generalization to PC-GITA (sens / spec) | > 0.70 / 0.70 | Arora 2021 (PVI): 0.67 / 0.67 voice-only |

Cell 18 names its metrics `ens_auc` / `ens_mae` (and `mlp_*` / `xgb_*`
per head), not `val_pd_probability_auc` / `val_speech_severity_mae` —
those are the Keras metric names visible only inside `mlp.fit`. The
PC-GITA row is a target, not a result: that evaluation has not been run.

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
