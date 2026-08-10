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
