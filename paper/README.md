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
`backend/ml/neuro/colab_train_pd_voice_v2.ipynb`. The 5-fold
subject-disjoint cross-validation block (cell 9) prints the exact
`ens_auc 0.978 ± 0.009` / `ens_mae` values cited in Table 1.

### Status / honesty notes

- The severity MAE is anchored on a single corpus (Telemonitoring) and
  uses a linear UPDRS-III → item-18 rescaling; it is indicative, not
  calibrated. The manuscript says so explicitly.
- The planned next step (mPower, 800+ subjects, raw audio) is named in
  the Limitations section — that's the version that recovers the 5
  neutral-filled features and tightens external validity.
