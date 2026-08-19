# Tessera — research manuscripts

> ## ⚠️ The Parkinson's voice-screening manuscript is superseded
>
> `parkinsons_voice_screening.tex` reports a headline AUC that **did not
> survive audit**. The evaluation was not subject-disjoint as described,
> the pooled class ratio makes AUC uninformative, and corpus identity
> turns out to be recoverable from the acoustic features almost
> perfectly. The manuscript is retained here for transparency. **Do not
> cite it for its performance figures.**
>
> The audit is in this directory: `pd_leakage_experiment.py` (the
> harness) and `results.json` (its output). What it found is summarised
> below.

---

## What happened

The manuscript — *A Multi-Corpus, Subject-Disjoint Ensemble for
Parkinson's Disease Voice Screening* — described a multi-task MLP +
XGBoost ensemble over a 26-d acoustic feature contract, pooling three
open corpora (UCI Little, UCI Telemonitoring, Sakar 2018). Its central
methodological claim was that prior work inflates its numbers with
recording-level splits that leak a speaker across folds, and that this
model avoided that by evaluating subject-disjoint.

The audit found the manuscript commits the error it identifies in others,
plus two more it did not consider. Three defects, compounding:

**1. The folds were not subject-disjoint.** The grouping key was each
corpus's id column. For Telemonitoring (`subject#`) and Sakar 2018 (`id`)
that is genuinely the subject. For UCI Little there is no subject column,
so it fell through to `name` — whose values are per-*recording*
(`phon_R01_S01_1`, `phon_R01_S01_2`, …). Little's 195 recordings from 31
people became 195 groups, and one person's recordings could land on both
sides of a fold. The pipeline formed **489 groups where there are 326
subjects**.

**2. The pooled set is 96.5% positive, which makes AUC uninformative.**
Telemonitoring carries no status column, so all 5 875 of its rows are
labelled PD. It is 86% of the pooled data. A metric reported against that
base rate says very little, and the accompanying balanced accuracy —
0.693 even under the clean protocol — is the more honest read.

**3. Corpus identity is recoverable from the features, and is nearly the
label.** Feature coverage differs by corpus, so the *pattern of missing
columns* identifies the corpus. Worse, and not anticipated: even after
restricting to the 16 features present in all three corpora, a classifier
predicts which corpus a row came from at AUC 0.999–1.000 from the values
alone. Since Telemonitoring is 100% PD, a model trained to predict PD can
reach that signal by proxy without learning anything about dysphonia.

## What the audit measured

Eight protocols over the same pooled data and the same model, changing
only the split. Because everything downstream of the split is held fixed,
the differences between rows are attributable to the evaluation protocol
rather than the model. AUC below is the across-seed aggregate from
`results.json`:

| | Protocol | AUC | What it isolates |
|---|---|---|---|
| **A** | Leaky | 0.979 | Recording-level groups + imputation fitted before the split. Reproduces the original pipeline. |
| **B** | Grouped | 0.970 | Little regrouped to its true 31 subjects. The subject leak alone. |
| **C** | Clean | 0.970 | Correct grouping **and** in-fold imputation. The preprocessing leak alone. |
| **D** | Leave-one-corpus-out | 0.439 / 0.598 / — | Train on two corpora, test on the third (Little / Sakar; Telemonitoring is single-class, so undefined). |
| **E** | Missingness-only control | 0.943 | Predicts the label from the **missingness mask alone** — no acoustic values at all. |
| **F** | Feature intersection | 0.962 | Restricted to the 16 features present in every corpus, so no missingness pattern remains to exploit. |
| **G** | Within-corpus | 0.754 / 0.761 / — | Train and test inside a single corpus, subject-disjoint. No pooling, so no corpus shortcut. |
| **H** | Corpus-identity probe | 1.000 / 0.999 / 1.000 | Predicts *corpus* from the shared features, PD label discarded. |

Read A → C first: correcting both leaks costs less than a point of AUC.
That is not a reassurance, it is the tell — if fixing the leak barely
moves the number, the number was never measuring the leak. It was
measuring something else.

**E is the result that settles it.** A logistic regression given only a
binary mask of which features are missing — no acoustic values whatsoever
— scores 0.943. Nearly all of the headline figure is available before any
voice data is read. (Its balanced accuracy is exactly 0.500: the mask
ranks the classes well while the classifier predicts a single class
throughout, which is what a 96.5%-positive base rate does to a threshold
metric.)

**D and H explain why F does not rescue it.** Removing the missingness
signal leaves AUC at 0.962, but H shows why: corpus is still readable
from the feature *values* at essentially AUC 1.000. And under D, training
on two corpora and testing on the held-out third collapses to 0.44–0.60 —
at or below chance. The model did not learn dysphonia that transfers; it
learned which corpus a row came from.

**G is the defensible estimate.** Training and testing inside a single
corpus with subject-disjoint folds gives **roughly 0.76** — Little 0.754,
Sakar 2018 0.761. That is the number this data supports. It is well below
the 0.88 single-corpus baseline the manuscript positioned itself against.

One caveat on that 0.76, in the spirit of the rest of this: the ± in
`across_seeds` is the spread across seed means and is very small
(±0.005–0.008), but the fold-to-fold spread in `per_seed` is not — Little
varies by ±0.21–0.24 across folds, on 31 subjects. The within-corpus estimate
is honest about *what* it measures; it is not precise.

## Reproducing the audit

```bash
pip install ucimlrepo kagglehub xgboost scikit-learn pandas numpy
python pd_leakage_experiment.py
```

The Sakar 2018 corpus is fetched through `kagglehub`, which needs Kaggle
API credentials at `~/.kaggle/kaggle.json`. The UCI corpora need no
credentials, only outbound access to `archive.ics.uci.edu`.

It runs all eight protocols across **five seeds** (0–4) and takes several
minutes. Progress and a per-seed table print to stdout; the across-seed
table prints at the end and `results.json` is written to the working
directory.

Everything downstream of the split is held fixed: XGBoost (300 trees,
depth 4, lr 0.05; falls back to sklearn `GradientBoostingClassifier` if
xgboost is unavailable), median imputation, standard scaling, and
`GroupKFold` at 5 folds. Each protocol reports AUC, PR-AUC and balanced
accuracy.

### No data is redistributed

Nothing is vendored in this repo. All three corpora are fetched from
their public sources at runtime — UCI 174 (Little) and UCI 189
(Telemonitoring) via `ucimlrepo`, Sakar 2018 via the Kaggle mirror
`dipayanbiswas/parkinsons-disease-speech-signal-features`. The harness
reads them, maps them onto the 26-d feature contract, and keeps nothing.

### What `results.json` holds

The run reported above, at two levels of detail:

- `per_seed` — the full result for each of the five seeds, every protocol,
  with mean and standard deviation **across the 5 folds** of that seed.
- `across_seeds` — the aggregate: mean of the per-seed means, with the
  standard deviation **across the five seed means**.
- `dataset` and `F_features` — the pooled composition, both group counts
  (489 leaky / 326 correct), and the 16 shared features protocol F
  selected.

The two standard deviations mean different things and the across-seed one
is much the smaller. The fold-to-fold spread in `per_seed` is the honest
measure of variability; the across-seed spread mostly reflects how little
the seed matters once the folds are fixed, since `GroupKFold` is
deterministic and only the model is reseeded.

## Note on a caveat that is *not* resolved

The manuscript also reports a severity MAE of 0.35 ± 0.05 UPDRS-III
points. The audit does not cover it. That figure is anchored on a single
corpus (Telemonitoring) via a linear UPDRS-III → item-18 rescaling, has
no provenance in the repo beyond Table 1 of the manuscript itself, and
should be treated as unverified rather than as refuted.

---

## `parkinsons_voice_screening.tex` — building it

The manuscript still compiles; the supersession notice is rendered as a
box at the top of page 1.

```bash
cd paper
pdflatex parkinsons_voice_screening.tex
pdflatex parkinsons_voice_screening.tex   # second pass resolves refs
```

No `.bib` file is needed — references are inline `\bibitem`s. If you
don't have a local LaTeX install, [Overleaf](https://overleaf.com)
compiles it in-browser.

**It should not be submitted in its current form.** The title, abstract,
and Table 1 all rest on the superseded figure, and the framing —
subject-disjoint evaluation as the contribution — is the specific claim
the audit refutes. Correcting it is not an erratum; it is a different
paper, and the interesting one: the leakage analysis is a more useful
result than the original would have been if it had held.
