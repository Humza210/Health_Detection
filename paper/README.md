# Tessera — research manuscripts

## `parkinsons_voice_screening.tex`

Preprint: *A Multi-Corpus, Subject-Disjoint Ensemble for Parkinson's
Disease Voice Screening.*

Reports the Neuro module's voice head: a multi-task MLP + XGBoost
ensemble over a 26-d acoustic feature contract, trained on UCI
Parkinsons + UCI Telemonitoring + Sakar 2018 (~325 unique subjects),
achieving **AUC 0.978 ± 0.009 on subject-disjoint 5-fold CV**.

### Build

```bash
cd paper
pdflatex parkinsons_voice_screening.tex
pdflatex parkinsons_voice_screening.tex   # second pass resolves refs
```

No `.bib` file is needed — references are inline `\bibitem`s.

If you don't have a local LaTeX install, use [Overleaf](https://overleaf.com):
upload `parkinsons_voice_screening.tex`, it compiles in-browser.

### Submitting to arXiv

1. Build the PDF locally (or on Overleaf) to confirm it compiles clean.
2. Create an arXiv account; you may need an endorsement for first
   submission in `cs.LG` — endorsement is automatic once you've been
   referred, otherwise request one (the arXiv UI guides this).
3. Upload the `.tex` source (arXiv compiles it server-side).
4. Primary category: **cs.LG**; cross-list: **q-bio.QM**.
5. On acceptance arXiv assigns a DOI — add that DOI to your ORCID
   record via "Add work with a DOI" and it auto-populates.

### Reproducing the numbers

Every figure in the manuscript comes from
`backend/ml/neuro/colab_train_pd_voice_v2.ipynb`. The cross-validation
block — **cell 18**, under the "## 9." markdown heading — is what prints
the `ens_auc` / `ens_mae` values cited in Table 1.

**The committed repo does not reproduce them.** The notebook is stored
with all cell outputs stripped, so `0.978 ± 0.009` appears nowhere in it;
its only record is the subject line of commit `e1e600c`. No data is
vendored, and the committed checkpoints come from the train-on-everything
cell (20), not from a held-out fold. See "Reproducing the reported
figure" in
[`backend/ml/neuro/README.md`](../backend/ml/neuro/README.md) for the
dataset acquisition steps and the exact cells to run.

### Status / honesty notes

- The severity MAE is anchored on a single corpus (Telemonitoring) and
  uses a linear UPDRS-III → item-18 rescaling; it is indicative, not
  calibrated. The manuscript says so explicitly.
- The planned next step (mPower, 800+ subjects, raw audio) is named in
  the Limitations section — that's the version that tightens external
  validity.
- **Two claims in the manuscript need correcting before submission**, both
  detailed in `backend/ml/neuro/README.md`:
  1. The split is described as subject-disjoint. It is
     `GroupKFold` on an id column that is per-recording for UCI
     Parkinsons (`name` = `phon_R01_S01_1`, …), so that corpus's 31
     people become 195 groups and can straddle folds. The pipeline forms
     489 groups, not the ≈325 subjects stated in the abstract and §2.
  2. Limitation (3) says five of the 26 features are absent from all
     three corpora. Only two are (`f0_std`, `spectral_centroid`);
     `f0_mean`/`f0_min`/`f0_max` come from UCI Parkinsons and
     `mfcc_mean_1..5` from Sakar 2018. That per-corpus coverage makes
     corpus identity recoverable from the feature vector — and since
     Telemonitoring is labelled 100% PD and is 86% of rows, corpus
     identity is close to a label. A leave-one-corpus-out result is
     needed to bound how much of the AUC that accounts for.

---

## `pd_leakage_experiment.py` + `results.json`

The reproducibility harness for the leakage analysis. It exists to answer
the two questions the honesty notes above leave open: how much of the
reported AUC is the recording-level grouping, and how much is corpus
identity standing in for the label.

### What it does

Eight evaluation protocols over **the same pooled data and the same
model**, changing only the split (or, for the two probes, the target).
Any difference between rows is therefore attributable to the evaluation
protocol, not to the model.

| | Protocol | What it changes |
|---|---|---|
| **A** | Leaky | Groups by the raw id column — for Little that falls through to `name`, which is per-*recording* — plus imputation fitted on all data before splitting. This is what the original pipeline did. |
| **B** | Grouped | Little regrouped to its true 31 subjects via the `S`-token in `phon_R01_S01_1`; imputation still fitted globally. Isolates the subject leak. |
| **C** | Clean | Correct grouping **and** imputation fitted inside each fold. Isolates the additional preprocessing leak. |
| **D** | Leave-one-corpus-out | Train on two corpora, test on the third. Tests whether the model learned dysphonia or corpus identity. |
| **E** | Missingness-only control | Predict the label from the missingness **mask** alone — no acoustic values at all, logistic regression. If this scores well, corpus identity is doing the work. |
| **F** | Feature intersection | Restrict to the 16 features present in every corpus, so there is no missingness pattern left to exploit. Correct grouping, in-fold imputation. The script marks this the recommended protocol. |
| **G** | Within-corpus | Train and test inside a single corpus with subject-disjoint folds. No pooling, so no corpus shortcut is available. |
| **H** | Corpus-identity probe | Predict *corpus* from the shared feature values alone, PD label discarded. Explains why F stays high: corpus is recoverable from the values themselves, not only from which columns are missing. |

Everything downstream of the split is held fixed: XGBoost (300 trees,
depth 4, lr 0.05; falls back to sklearn `GradientBoostingClassifier` if
xgboost is unavailable), median imputation, standard scaling, and
`GroupKFold` at 5 folds. Each protocol reports AUC, PR-AUC and balanced
accuracy.

The pooled table is 6 826 rows at a 96.5% positive rate — Little 195
(75.4% PD), Sakar 2018 756 (74.6% PD), Telemonitoring 5 875 (100% PD, as
it carries no status column). The two groupings it contrasts are the
**489** groups the leaky key produces against the **326** the corrected
key produces.

### Running it

```bash
pip install ucimlrepo kagglehub xgboost scikit-learn pandas numpy
python pd_leakage_experiment.py
```

The Sakar 2018 corpus is fetched through `kagglehub`, which needs Kaggle
API credentials at `~/.kaggle/kaggle.json`. The UCI corpora need no
credentials, only outbound access to `archive.ics.uci.edu`.

It runs all eight protocols across **five seeds** (0–4) and takes several
minutes. Progress and a per-seed summary table print to stdout; the final
across-seed table prints at the end and `results.json` is written to the
working directory.

### No data is redistributed

Nothing is vendored in this repo. All three corpora are fetched from
their public sources at runtime — UCI 174 (Little) and UCI 189
(Telemonitoring) via `ucimlrepo`, Sakar 2018 via the Kaggle mirror
`dipayanbiswas/parkinsons-disease-speech-signal-features`. The harness
reads them, maps them onto the 26-d feature contract, and keeps nothing.

### `results.json`

The output of the run reported in the paper. It holds both levels of
detail:

- `per_seed` — the full result for each of the five seeds, every protocol,
  with mean and standard deviation **across the 5 folds** of that seed.
- `across_seeds` — the aggregate: mean of the per-seed means, with the
  standard deviation **across the five seed means**.
- `dataset` and `F_features` — the pooled composition, both group counts,
  and the 16 shared features protocol F selected.

Note that the two standard deviations mean different things, and the
across-seed one is much the smaller of the two. The fold-to-fold spread
in `per_seed` is the honest measure of run-to-run variability; the
across-seed spread mostly reflects how little the seed matters once the
folds are fixed, since `GroupKFold` is deterministic and only the model
is reseeded.
