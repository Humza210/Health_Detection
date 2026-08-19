"""
Leakage in pooled Parkinson's voice corpora — experiment harness.

Runs four evaluation protocols over the same pooled dataset and the same
model, changing ONLY how the data is split. Any difference in reported
performance is therefore attributable to the evaluation protocol, not to
the model.

  A. LEAKY      grouping by the raw id column (Little falls through to
                `name`, which is per-recording) + imputation fitted on
                all data before splitting.
  B. GROUPED    Little regrouped to its true 31 subjects; imputation
                still fitted globally. Isolates the subject-leak effect.
  C. CLEAN      correct grouping AND imputation fitted inside each fold.
                Isolates the additional preprocessing-leak effect.
  D. LOCO       leave-one-corpus-out: train on two corpora, test on the
                third. Tests whether the model learned dysphonia or
                corpus identity.

  E. SHORTCUT   a control: predict the label from the missingness mask
                alone (no acoustic values at all). If this scores well,
                corpus identity is doing the work.

Usage (Colab recommended):
    !pip install -q ucimlrepo kagglehub xgboost scikit-learn pandas numpy
    !python pd_leakage_experiment.py

Outputs results.json and prints a table.
"""

import json
import re
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
N_FOLDS = 5
SEEDS = [0, 1, 2, 3, 4]

# --------------------------------------------------------------------------
# 1. Canonical 26-d feature contract (same as the Tessera training notebook)
# --------------------------------------------------------------------------
COL_ALIASES = {
    "jitter_local":  ["MDVP:Jitter(%)", "Jitter(%)", "locPctJitter"],
    "jitter_abs":    ["MDVP:Jitter(Abs)", "Jitter(Abs)", "locAbsJitter"],
    "jitter_rap":    ["MDVP:RAP", "Jitter:RAP", "RAP", "rapJitter"],
    "jitter_ppq5":   ["MDVP:PPQ", "Jitter:PPQ5", "PPQ5", "PPQ", "ppq5Jitter"],
    "jitter_ddp":    ["Jitter:DDP", "DDP", "ddpJitter"],
    "shimmer_local": ["MDVP:Shimmer", "Shimmer", "locShimmer"],
    "shimmer_db":    ["MDVP:Shimmer(dB)", "Shimmer(dB)", "locDbShimmer"],
    "shimmer_apq3":  ["Shimmer:APQ3", "APQ3", "apq3Shimmer"],
    "shimmer_apq5":  ["Shimmer:APQ5", "APQ5", "apq5Shimmer"],
    "shimmer_apq11": ["MDVP:APQ", "Shimmer:APQ11", "APQ11", "APQ", "apq11Shimmer"],
    "shimmer_dda":   ["Shimmer:DDA", "DDA", "ddaShimmer"],
    "hnr":           ["HNR", "meanHarmToNoiseHarmonicity", "meanHnr"],
    "nhr":           ["NHR", "meanNoiseToHarmHarmonicity", "meanNhr"],
    "f0_mean":       ["MDVP:Fo(Hz)", "Fo(Hz)", "meanF0Hz"],
    "f0_std":        ["F0_Std"],
    "f0_min":        ["MDVP:Flo(Hz)", "Flo(Hz)"],
    "f0_max":        ["MDVP:Fhi(Hz)", "Fhi(Hz)"],
    "mfcc_mean_1":   ["MFCC_1", "mean_MFCC_0th_coef", "mean_MFCC_1st_coef"],
    "mfcc_mean_2":   ["MFCC_2", "mean_MFCC_2nd_coef"],
    "mfcc_mean_3":   ["MFCC_3", "mean_MFCC_3rd_coef"],
    "mfcc_mean_4":   ["MFCC_4", "mean_MFCC_4th_coef"],
    "mfcc_mean_5":   ["MFCC_5", "mean_MFCC_5th_coef"],
    "ppe":           ["PPE", "ppe"],
    "dfa":           ["DFA", "dfa"],
    "rpde":          ["RPDE", "rpde"],
    "spectral_centroid": ["spectral_centroid", "Centroid"],
}
FEATURES = list(COL_ALIASES)


def _dedupe(df):
    """Rename duplicate columns instead of dropping them.

    ucimlrepo strips parenthetical suffixes, so UCI 174 returns
    MDVP:Jitter(%) and MDVP:Jitter(Abs) BOTH as 'MDVP:Jitter'. Dropping
    duplicates silently discards the second column and its data. We
    suffix instead, then restore the canonical names positionally.
    """
    df = df.copy()
    seen, out = {}, []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            out.append(f"{c}__dup{seen[c]}")
        else:
            seen[c] = 0
            out.append(c)
    df.columns = out
    return df


# Canonical column order of UCI 174 (Little), which ucimlrepo returns with
# parentheses stripped and therefore with collisions.
LITTLE_CANONICAL = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR",
    "RPDE", "DFA", "spread1", "spread2", "D2", "PPE",
]


def restore_little_names(df):
    """Map the 22 feature columns of UCI 174 back to their canonical names
    by position. Non-feature columns (name, status) are left alone."""
    feat_like = [c for c in df.columns
                 if c.split("__dup")[0] not in ("name", "status")]
    if len(feat_like) != len(LITTLE_CANONICAL):
        print(f"  ! Little: expected {len(LITTLE_CANONICAL)} feature columns, "
              f"saw {len(feat_like)} — leaving names unchanged")
        return df
    return df.rename(columns=dict(zip(feat_like, LITTLE_CANONICAL)))


def _find(df, aliases):
    lower = {c.lower(): c for c in df.columns}
    for a in aliases:
        if a in df.columns:
            return a
        if a.lower() in lower:
            return lower[a.lower()]
    return None


def _scalar(v):
    if isinstance(v, pd.Series):
        v = v.iloc[0] if len(v) else np.nan
    try:
        return float(v) if pd.notna(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


# --------------------------------------------------------------------------
# 2. Load the three corpora
# --------------------------------------------------------------------------
def load_corpora():
    frames = {}

    from ucimlrepo import fetch_ucirepo
    for uid, name in {174: "little", 189: "telemonitoring"}.items():
        ds = fetch_ucirepo(id=uid)
        parts = [ds.data.features]
        if ds.data.targets is not None:
            parts.append(ds.data.targets)
        if getattr(ds.data, "ids", None) is not None:
            parts.insert(0, ds.data.ids)
        frame = _dedupe(
            pd.concat([p.reset_index(drop=True) for p in parts], axis=1))
        if name == "little":
            frame = restore_little_names(frame)
        frames[name] = frame
        n_ok = sum(1 for f, a in COL_ALIASES.items() if _find(frame, a))
        print(f"  loaded {name:16s} rows={len(frame):5d}  "
              f"features mapped: {n_ok}/{len(COL_ALIASES)}")

    import kagglehub
    from pathlib import Path
    p = Path(kagglehub.dataset_download(
        "dipayanbiswas/parkinsons-disease-speech-signal-features"))
    for cf in p.rglob("*.csv"):
        d = pd.read_csv(cf)
        if len(d) > 100 and any(c.lower() in ("class", "status") for c in d.columns):
            frames["sakar2018"] = _dedupe(d)
            print(f"  loaded {'sakar2018':16s} rows={len(d):5d}")
            break
    return frames


def _subject_leaky(df, name, ridx, row):
    """The grouping the original pipeline used: first matching id-ish column.
    For Little there is no subject column, so it falls through to `name`,
    which is PER RECORDING (phon_R01_S01_1)."""
    col = next((c for c in df.columns if c.lower() in
                ("subject#", "subject", "id", "patient_id", "name")), None)
    raw = str(row[col]) if col is not None else f"{name}_row{ridx}"
    return f"{name}_{raw}"


def _subject_corrected(df, name, ridx, row):
    """Corrected grouping. Little's `name` encodes the true subject in the
    S-token: phon_R01_S01_1 -> S01. 195 recordings collapse to 31 people."""
    if name == "little":
        raw = str(row["name"]) if "name" in df.columns else f"row{ridx}"
        m = re.search(r"_S(\d+)_", raw)
        return f"little_S{m.group(1)}" if m else f"little_{raw}"
    return _subject_leaky(df, name, ridx, row)


def build_table(frames):
    rows = []
    for name, df in frames.items():
        df = _dedupe(df)
        feat_cols = {f: _find(df, a) for f, a in COL_ALIASES.items()}
        status_col = next((c for c in df.columns if c.lower() in
                           ("status", "class", "label", "target")), None)
        status_vals = pd.unique(df[status_col].dropna()) if status_col else None

        for ridx, r in df.reset_index(drop=True).iterrows():
            feats = [_scalar(r[feat_cols[f]]) if feat_cols[f] else np.nan
                     for f in FEATURES]
            if status_col is not None:
                sv = _scalar(r[status_col])
                if status_vals is not None and len(status_vals) <= 3 and not np.isnan(sv):
                    label = float(sv == max(status_vals))
                else:
                    label = float(sv > 0.5) if not np.isnan(sv) else 1.0
            else:
                label = 1.0  # Telemonitoring carries no status column
            rows.append({
                "corpus": name,
                "subject_leaky": _subject_leaky(df, name, ridx, r),
                "subject_correct": _subject_corrected(df, name, ridx, r),
                "pd": label,
                **dict(zip(FEATURES, feats)),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 3. Model + metrics (identical across every protocol)
# --------------------------------------------------------------------------
CURRENT_SEED = RANDOM_STATE


def make_model():
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            eval_metric="logloss", random_state=CURRENT_SEED, n_jobs=2)
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(random_state=CURRENT_SEED)


def score(y_true, y_prob):
    y_hat = (y_prob >= 0.5).astype(int)
    out = {"n": int(len(y_true)), "pos_rate": float(np.mean(y_true))}
    if len(np.unique(y_true)) < 2:
        out.update(auc=None, pr_auc=None, balanced_acc=None)
        return out
    out.update(
        auc=float(roc_auc_score(y_true, y_prob)),
        pr_auc=float(average_precision_score(y_true, y_prob)),
        balanced_acc=float(balanced_accuracy_score(y_true, y_hat)))
    return out


def run_cv(X, y, groups, impute_inside_fold):
    folds = []
    gkf = GroupKFold(n_splits=N_FOLDS)
    for tr, vl in gkf.split(X, y, groups=groups):
        if impute_inside_fold:
            imp = SimpleImputer(strategy="median").fit(X[tr])
            sc = StandardScaler().fit(imp.transform(X[tr]))
            Xtr = sc.transform(imp.transform(X[tr]))
            Xvl = sc.transform(imp.transform(X[vl]))
        else:  # leaky: fitted on everything before the split
            imp = SimpleImputer(strategy="median").fit(X)
            sc = StandardScaler().fit(imp.transform(X))
            Xtr, Xvl = sc.transform(imp.transform(X[tr])), sc.transform(imp.transform(X[vl]))
        m = make_model().fit(Xtr, y[tr])
        folds.append(score(y[vl], m.predict_proba(Xvl)[:, 1]))
    return folds


def run_loco(df, X, y):
    out = {}
    for held in sorted(df["corpus"].unique()):
        te = (df["corpus"] == held).to_numpy()
        tr = ~te
        imp = SimpleImputer(strategy="median").fit(X[tr])
        sc = StandardScaler().fit(imp.transform(X[tr]))
        m = make_model().fit(sc.transform(imp.transform(X[tr])), y[tr])
        prob = m.predict_proba(sc.transform(imp.transform(X[te])))[:, 1]
        out[held] = score(y[te], prob)
    return out


def run_shortcut(df, X, y):
    """Control: predict the label from the MISSINGNESS MASK only — no
    acoustic values. High performance here means corpus identity, not
    dysphonia, is carrying the signal."""
    mask = np.isnan(X).astype(np.float32)
    keep = mask.std(axis=0) > 0
    mask = mask[:, keep]
    if mask.shape[1] == 0:
        return None
    folds = []
    gkf = GroupKFold(n_splits=N_FOLDS)
    for tr, vl in gkf.split(mask, y, groups=df["subject_correct"].to_numpy()):
        m = LogisticRegression(max_iter=2000).fit(mask[tr], y[tr])
        folds.append(score(y[vl], m.predict_proba(mask[vl])[:, 1]))
    return folds


def run_intersection(df, X, y):
    """F. Restrict to features present in EVERY corpus, so there is no
    missingness pattern to exploit. Correct grouping, in-fold imputation.
    This is the recommended protocol."""
    present = []
    for i, f in enumerate(FEATURES):
        by_corpus = df.groupby("corpus")[f].apply(lambda s: s.notna().mean())
        if (by_corpus > 0.5).all():
            present.append(i)
    if len(present) < 3:
        return None, []
    Xi = X[:, present]
    folds = run_cv(Xi, y, df["subject_correct"].to_numpy(),
                   impute_inside_fold=True)
    return folds, [FEATURES[i] for i in present]


def run_within_corpus(df, X, y):
    """G. Train and test inside a single corpus with subject-disjoint folds.
    No pooling, so no corpus shortcut is available."""
    out = {}
    for corpus, g in df.groupby("corpus"):
        idx = g.index.to_numpy()
        yc = y[idx]
        if len(np.unique(yc)) < 2:
            out[corpus] = {"note": "single-class corpus, AUC undefined"}
            continue
        Xc = X[idx]
        keep = ~np.all(np.isnan(Xc), axis=0)
        Xc = Xc[:, keep]
        groups = g["subject_correct"].to_numpy()
        n_groups = len(set(groups))
        folds = min(N_FOLDS, n_groups)
        if folds < 2:
            out[corpus] = {"note": "too few subjects"}
            continue
        gkf = GroupKFold(n_splits=folds)
        res = []
        for tr, vl in gkf.split(Xc, yc, groups=groups):
            if len(np.unique(yc[vl])) < 2:
                continue
            imp = SimpleImputer(strategy="median").fit(Xc[tr])
            sc = StandardScaler().fit(imp.transform(Xc[tr]))
            m = make_model().fit(sc.transform(imp.transform(Xc[tr])), yc[tr])
            prob = m.predict_proba(sc.transform(imp.transform(Xc[vl])))[:, 1]
            res.append(score(yc[vl], prob))
        out[corpus] = summarise(res) if res else {"note": "no valid folds"}
    return out


def run_corpus_id(df, X, y, feature_idx=None):
    """H. Predict CORPUS IDENTITY from acoustic values alone, with the PD
    label discarded entirely. High performance here explains why protocol F
    stays high: corpus is recoverable from the feature values themselves,
    not only from which columns are missing. Since corpus is nearly
    collinear with the label (Telemonitoring is 100% PD), a classifier
    trained to predict PD can reach the same signal by proxy."""
    corpora = sorted(df["corpus"].unique())
    if len(corpora) < 2:
        return None
    Xc = X if feature_idx is None else X[:, feature_idx]
    groups = df["subject_correct"].to_numpy()
    out = {}
    for target in corpora:
        yc = (df["corpus"] == target).to_numpy().astype(float)
        folds = []
        gkf = GroupKFold(n_splits=N_FOLDS)
        for tr, vl in gkf.split(Xc, yc, groups=groups):
            if len(np.unique(yc[vl])) < 2:
                continue
            imp = SimpleImputer(strategy="median").fit(Xc[tr])
            sc = StandardScaler().fit(imp.transform(Xc[tr]))
            m = make_model().fit(sc.transform(imp.transform(Xc[tr])), yc[tr])
            prob = m.predict_proba(sc.transform(imp.transform(Xc[vl])))[:, 1]
            folds.append(score(yc[vl], prob))
        out[target] = summarise(folds) if folds else {"note": "no valid folds"}
    return out


def summarise(folds):
    def agg(k):
        vals = [f[k] for f in folds if f.get(k) is not None]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)
    return {k: agg(k) for k in ("auc", "pr_auc", "balanced_acc")}


# --------------------------------------------------------------------------
def run_once(df, X, y, seed):
    global CURRENT_SEED
    CURRENT_SEED = seed
    print(f"\nPooled: {len(df)} rows, positive rate {y.mean():.3f}")
    print("Per-corpus rows / positive rate:")
    for c, g in df.groupby("corpus"):
        print(f"  {c:16s} {len(g):5d}  {g['pd'].mean():.3f}")
    print(f"Groups under LEAKY grouping    : {df['subject_leaky'].nunique()}")
    print(f"Groups under CORRECTED grouping: {df['subject_correct'].nunique()}")
    print("Per-feature missing rate by corpus (>0 means corpus is identifiable):")
    miss = df.groupby("corpus")[FEATURES].apply(lambda g: g.isna().mean())
    print(miss.T[miss.T.std(axis=1) > 0].round(2).to_string())

    results = {
        "dataset": {
            "n_rows": int(len(df)),
            "pos_rate": float(y.mean()),
            "per_corpus": {c: {"n": int(len(g)), "pos_rate": float(g["pd"].mean())}
                           for c, g in df.groupby("corpus")},
            "n_groups_leaky": int(df["subject_leaky"].nunique()),
            "n_groups_correct": int(df["subject_correct"].nunique()),
        }
    }

    print("\nA. LEAKY   (recording-level groups + global imputation)")
    results["A_leaky"] = summarise(
        run_cv(X, y, df["subject_leaky"].to_numpy(), impute_inside_fold=False))

    print("B. GROUPED (subject-level groups + global imputation)")
    results["B_grouped"] = summarise(
        run_cv(X, y, df["subject_correct"].to_numpy(), impute_inside_fold=False))

    print("C. CLEAN   (subject-level groups + in-fold imputation)")
    results["C_clean"] = summarise(
        run_cv(X, y, df["subject_correct"].to_numpy(), impute_inside_fold=True))

    print("D. LOCO    (leave-one-corpus-out)")
    results["D_loco"] = run_loco(df, X, y)

    print("E. SHORTCUT (missingness mask only — no acoustic values)")
    sc_folds = run_shortcut(df, X, y)
    results["E_shortcut"] = summarise(sc_folds) if sc_folds else None

    print("F. INTERSECTION (features present in every corpus)")
    f_folds, f_feats = run_intersection(df, X, y)
    results["F_intersection"] = summarise(f_folds) if f_folds else None
    results["F_features"] = f_feats
    print(f"   using {len(f_feats)} shared features: {', '.join(f_feats)}")

    print("G. WITHIN-CORPUS (no pooling)")
    results["G_within"] = run_within_corpus(df, X, y)

    print("H. CORPUS-ID (predict corpus from the 16 shared features only)")
    f_idx = [FEATURES.index(f) for f in f_feats] if f_feats else None
    results["H_corpus_id"] = run_corpus_id(df, X, y, feature_idx=f_idx)

    print("\n" + "=" * 66)
    print(f"{'protocol':<12}{'AUC':>16}{'PR-AUC':>16}{'bal. acc':>16}")
    print("=" * 66)
    for key, label in [("A_leaky", "A leaky"), ("B_grouped", "B grouped"),
                       ("C_clean", "C clean"), ("E_shortcut", "E shortcut"),
                       ("F_intersection", "F intersect")]:
        r = results.get(key)
        if not r:
            continue
        cells = []
        for m in ("auc", "pr_auc", "balanced_acc"):
            mu, sd = r[m]
            cells.append(f"{mu:.3f} ± {sd:.3f}" if mu is not None else "—")
        print(f"{label:<12}{cells[0]:>16}{cells[1]:>16}{cells[2]:>16}")
    print("-" * 66)
    for corpus, r in results["D_loco"].items():
        a = f"{r['auc']:.3f}" if r["auc"] is not None else "undefined"
        print(f"{'D ' + corpus:<12}{a:>16}{'':>16}{'(held out)':>16}")
    print("-" * 66)
    for corpus, r in results["G_within"].items():
        if "note" in r:
            print(f"{'G ' + corpus:<12}{r['note']:>48}")
        else:
            mu, sd = r["auc"]
            ba, _ = r["balanced_acc"]
            a = f"{mu:.3f} ± {sd:.3f}" if mu is not None else "—"
            b = f"{ba:.3f}" if ba is not None else "—"
            print(f"{'G ' + corpus:<12}{a:>16}{'':>16}{b:>16}")
    print("-" * 66)
    if results.get("H_corpus_id"):
        for corpus, r in results["H_corpus_id"].items():
            if "note" in r:
                print(f"{'H ' + corpus:<12}{r['note']:>48}")
            else:
                mu, sd = r["auc"]
                a = f"{mu:.3f} ± {sd:.3f}" if mu is not None else "—"
                print(f"{'H ' + corpus:<12}{a:>16}{'':>16}{'(corpus vs rest)':>16}")
    print("=" * 66)

    return results


def _collect(all_runs, path):
    """Pull a (mean, std) metric out of every seed's results and aggregate
    across seeds: mean of the per-seed means, and std of the per-seed means."""
    vals = []
    for r in all_runs:
        node = r
        for k in path:
            if node is None or k not in node:
                node = None
                break
            node = node[k]
        if isinstance(node, (list, tuple)) and node[0] is not None:
            vals.append(node[0])
        elif isinstance(node, (int, float)):
            vals.append(node)
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def main():
    print("Loading corpora...")
    df = build_table(load_corpora())
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["pd"].to_numpy(dtype=np.float32)

    all_runs = []
    for seed in SEEDS:
        print("\n" + "#" * 66)
        print(f"# SEED {seed}")
        print("#" * 66)
        all_runs.append(run_once(df, X, y, seed))

    print("\n\n" + "=" * 74)
    print(f"ACROSS {len(SEEDS)} SEEDS — mean of per-seed means ± std across seeds")
    print("=" * 74)
    print(f"{'protocol':<14}{'AUC':>18}{'PR-AUC':>18}{'bal. acc':>18}")
    print("=" * 74)
    rows = [("A_leaky", "A leaky"), ("B_grouped", "B grouped"),
            ("C_clean", "C clean"), ("E_shortcut", "E shortcut"),
            ("F_intersection", "F intersect")]
    agg = {}
    for key, label in rows:
        cells, store = [], {}
        for m in ("auc", "pr_auc", "balanced_acc"):
            mu, sd = _collect(all_runs, [key, m])
            store[m] = (mu, sd)
            cells.append(f"{mu:.3f} ± {sd:.3f}" if mu is not None else "—")
        agg[key] = store
        print(f"{label:<14}{cells[0]:>18}{cells[1]:>18}{cells[2]:>18}")

    print("-" * 74)
    agg["D_loco"] = {}
    for corpus in sorted(all_runs[0]["D_loco"]):
        mu, sd = _collect(all_runs, ["D_loco", corpus, "auc"])
        agg["D_loco"][corpus] = (mu, sd)
        a = f"{mu:.3f} ± {sd:.3f}" if mu is not None else "undefined"
        print(f"{'D ' + corpus:<14}{a:>18}{'':>18}{'(held out)':>18}")

    print("-" * 74)
    agg["G_within"] = {}
    for corpus in sorted(all_runs[0]["G_within"]):
        mu, sd = _collect(all_runs, ["G_within", corpus, "auc"])
        agg["G_within"][corpus] = (mu, sd)
        a = f"{mu:.3f} ± {sd:.3f}" if mu is not None else "undefined"
        print(f"{'G ' + corpus:<14}{a:>18}{'':>18}{'(within)':>18}")

    print("-" * 74)
    agg["H_corpus_id"] = {}
    if all_runs[0].get("H_corpus_id"):
        for corpus in sorted(all_runs[0]["H_corpus_id"]):
            mu, sd = _collect(all_runs, ["H_corpus_id", corpus, "auc"])
            agg["H_corpus_id"][corpus] = (mu, sd)
            a = f"{mu:.3f} ± {sd:.3f}" if mu is not None else "undefined"
            print(f"{'H ' + corpus:<14}{a:>18}{'':>18}{'(corpus vs rest)':>18}")
    print("=" * 74)

    out = {"seeds": SEEDS,
           "dataset": all_runs[0]["dataset"],
           "F_features": all_runs[0].get("F_features"),
           "across_seeds": agg,
           "per_seed": all_runs}
    with open("results.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nWrote results.json (per-seed detail + across-seed aggregate)")


if __name__ == "__main__":
    main()
