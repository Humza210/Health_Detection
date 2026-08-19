# Tessera — research manuscripts

## `corpus_identity_leakage.pdf` — current

**Corpus Identity, Not Dysphonia: Why Pooled Parkinson's Voice Benchmarks
Report Inflated Accuracy.** Source: `corpus_identity_leakage.tex`.

Pooling the public Parkinson's voice corpora is a standard way to grow
sample size. This manuscript shows the practice produces severely
inflated performance estimates on these particular corpora, and
identifies the mechanism. Combining UCI Little, UCI Telemonitoring and
Sakar 2018 gives 6 826 recordings at a 96.5% positive rate, on which a
gradient-boosted classifier reports AUC 0.979. The same model transfers
at or below chance, and the honest within-corpus estimate is
approximately 0.76.

Three compounding effects account for the gap:

1. **A subject-grouping error.** The Little corpus has no subject column.
   Subject identity is encoded inside a recording identifier
   (`phon_R01_S01_1`), so a grouping key chosen by searching for the
   first `subject` / `id` / `name` column selects `name` and groups by
   *recording* — treating 195 recordings from 31 people as 195
   independent subjects.
2. **A class-composition artifact.** Telemonitoring carries no diagnostic
   label column and contains no controls; pipelines that default to a
   positive label make it uniformly positive, and it supplies 86% of
   pooled rows. At a 96.5% positive rate, AUC alone is close to
   uninformative.
3. **Corpus identity recoverable from the features.** Most consequential,
   and not anticipated by the earlier work: corpus membership is
   predictable from the 16 features shared across all three corpora at
   AUC 0.999–1.000. Because corpus is nearly collinear with the label, a
   model nominally detecting dysphonia reaches ceiling performance by
   detecting recording protocol.

### The eight protocols

Each runs over the same pooled data and the same model, changing only the
split (or, for the two probes, the target), so differences are
attributable to the evaluation procedure. AUC below is from
`results.json`:

| | Protocol | AUC | What it isolates |
|---|---|---|---|
| **A** | Leaky | 0.979 | Recording-level groups + imputation fitted before the split. Reproduces the original pipeline. |
| **B** | Grouped | 0.970 | Little regrouped to true subjects. The subject leak alone. |
| **C** | Clean | 0.970 | Correct grouping **and** in-fold imputation. The preprocessing leak alone. |
| **D** | Leave-one-corpus-out | 0.439 / 0.598 / — | Train on two corpora, test on the third (Little / Sakar; Telemonitoring single-class, undefined). |
| **E** | Missingness control | 0.943 | Predicts the label from the **missingness mask alone** — no acoustic values at all. |
| **F** | Intersection | 0.962 | The 16 features present in every corpus, so no missingness pattern remains. |
| **G** | Within-corpus | 0.754 / 0.761 / — | Train and test inside one corpus, subject-disjoint. No pooling, no corpus shortcut. |
| **H** | Corpus-identity probe | 1.000 / 0.999 / 1.000 | Predicts *corpus* from the shared features, diagnostic label discarded. |

Read A → C first: correcting both leaks costs less than a point of AUC.
That is the tell, not a reassurance — if fixing the leak barely moves the
number, the number was never measuring the leak.

**E settles it.** A logistic regression given only a binary mask of which
features are missing scores 0.943, at balanced accuracy of exactly 0.500
— it assigns the positive class to everything and separates nothing.
Nearly all of the headline figure is available before any acoustic value
is read.

**D and H explain why F does not rescue it.** Removing the missingness
signal leaves AUC at 0.962, because corpus is still readable from the
feature *values* at essentially 1.000. Under D, training on two corpora
and testing on the held-out third collapses to 0.44–0.60 — at or below
chance, and reliably below chance on Little, which is what anti-correlated
transfer looks like when the decision rule encodes acquisition conditions
rather than pathology.

**G is the defensible estimate:** roughly **0.76** (Little 0.754, Sakar
0.761). The manuscript is explicit that this is not precise — Little's
fold-level standard deviation is 0.225 on 31 subjects. It establishes an
order of magnitude, clearly separated from 0.97.

The manuscript's general recommendation is the **corpus-identity probe**
as a cheap diagnostic for any pooled clinical dataset: it needs no labels,
runs in seconds, and answers a question grouped cross-validation cannot —
is a sample's provenance recoverable from its features?

---

## `parkinsons_voice_screening.tex` — superseded

> ⚠️ **The earlier manuscript's headline result did not survive audit.**
> *A Multi-Corpus, Subject-Disjoint Ensemble for Parkinson's Disease Voice
> Screening* reported an AUC that is inflated by exactly the artifacts
> described above: the evaluation was not subject-disjoint as claimed, the
> pooled class ratio makes AUC uninformative, and corpus identity is
> recoverable from the features. It is retained here for transparency.
> **Do not cite it for its performance figures.** The compiled PDF carries
> a supersession notice on page 1.

Its central methodological claim was that prior work inflates results with
recording-level splits that leak a speaker across folds, and that this
model avoided that. The audit found it commits that error itself, plus two
it did not consider. The pipeline formed **489 groups where there are 326
subjects**.

**It should not be submitted in its current form.** The title, abstract
and Table 1 all rest on the superseded figure, and the framing —
subject-disjoint evaluation as the contribution — is the specific claim
the audit refutes. Correcting it is not an erratum; it is a different
paper, and `corpus_identity_leakage.tex` is that paper.

One claim is **not** refuted, only unverified: the severity MAE of
0.35 ± 0.05 UPDRS-III points. The harness evaluates the classification
task only, so nothing in `results.json` speaks to it either way. It is
anchored on a single corpus via a linear UPDRS-III → item-18 rescaling and
has no provenance in the repo beyond Table 1 of the manuscript itself.

---

## Reproducing the analysis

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

Nothing is vendored in this repo. All three corpora are fetched from their
public sources at runtime — UCI 174 (Little) and UCI 189 (Telemonitoring)
via `ucimlrepo`, Sakar 2018 via the Kaggle mirror
`dipayanbiswas/parkinsons-disease-speech-signal-features`. The harness
reads them, maps them onto the 26-d feature contract, and keeps nothing.

### What `results.json` holds

The run reported in the manuscript, at two levels of detail:

- `per_seed` — the full result for each of the five seeds, every protocol,
  with mean and standard deviation **across the 5 folds** of that seed.
- `across_seeds` — the aggregate: mean of the per-seed means, with the
  standard deviation **across the five seed means**.
- `dataset` and `F_features` — the pooled composition, both group counts
  (489 leaky / 326 correct), and the 16 shared features protocol F
  selected.

The two standard deviations mean different things. The manuscript tabulates
the fold-level one, which is the quantity that limits interpretation; the
across-seed spread is much smaller and mostly reflects how little the seed
matters once the folds are fixed, since `GroupKFold` is deterministic and
only the model is reseeded.

## Building the manuscripts

```bash
cd paper
pdflatex corpus_identity_leakage.tex      # twocolumn, needs `times`, `titlesec`, `authblk`
pdflatex parkinsons_voice_screening.tex   # run twice; second pass resolves refs
```

Neither needs a `.bib` — references are inline `\bibitem`s. If you don't
have a local LaTeX install, [Overleaf](https://overleaf.com) compiles both
in-browser.
