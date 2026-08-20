"""Regenerate the leakage-analysis figure from results.json.

Every number rendered into the image is read out of results.json at run
time -- nothing is hardcoded -- so re-running the experiment and
re-running this script keeps the figure honest.

    python make_figure.py                 # reads ./results.json
    python make_figure.py --results PATH --out PATH

Writes figures/leakage.png and prints the exact values it used, so the
figure can be checked against the source before it is published.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --------------------------------------------------------------------------
# Palette. Two categorical slots, validated for CVD separation against the
# light chart surface (worst-pair dE 24.7 protan, 33.6 normal vision).
# --------------------------------------------------------------------------
POOLED = "#2a78d6"      # pooled cross-validation
HELDOUT = "#eb6834"     # held-out corpus / single corpus
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
AXIS = "#c3c2b7"

# Rows in story order: how each protocol is drawn and labelled. The AUC
# itself is looked up from results.json by (key, corpus).
ROWS = [
    ("A_leaky", None, "Pooled CV — original grouping", POOLED),
    ("B_grouped", None, "Pooled CV — subject grouping fixed", POOLED),
    ("C_clean", None, "Pooled CV — imputation inside folds", POOLED),
    ("F_intersection", None, "Pooled CV — shared features only", POOLED),
    ("E_shortcut", None, "Missingness mask only\n(no acoustic values)", POOLED),
    ("G_within", "sakar2018", "Within Sakar 2018", HELDOUT),
    ("G_within", "little", "Within Little", HELDOUT),
    ("D_loco", "sakar2018", "Held out: Sakar 2018", HELDOUT),
    ("D_loco", "little", "Held out: Little", HELDOUT),
]


def auc(across, key, corpus):
    """Pull one across-seed mean AUC. Raises rather than guessing."""
    node = across[key]
    if corpus is not None:
        node = node[corpus]
    value = node["auc"][0] if isinstance(node, dict) else node[0]
    if value is None:
        raise ValueError(f"{key}/{corpus}: AUC is null in results.json")
    return value


def load(results_path):
    with open(results_path) as fh:
        data = json.load(fh)
    across = data["across_seeds"]

    bars = [
        {"key": key, "corpus": corpus, "label": label, "color": color,
         "auc": auc(across, key, corpus)}
        for key, corpus, label, color in ROWS
    ]
    bars.sort(key=lambda b: b["auc"], reverse=True)

    # Corpus-identity probe: a different target (which corpus, not which
    # diagnosis), so it is a footnote rather than a bar on the same axis.
    probe = [v[0] for v in across["H_corpus_id"].values() if v[0] is not None]

    return {
        "bars": bars,
        "shortcut_balanced_acc": across["E_shortcut"]["balanced_acc"][0],
        "probe_min": min(probe),
        "probe_max": max(probe),
        "n_seeds": len(data["seeds"]),
        "n_rows": data["dataset"]["n_rows"],
        "pos_rate": data["dataset"]["pos_rate"],
        "n_shared": len(data["F_features"]),
    }


def render(d, out_path):
    fig, ax = plt.subplots(figsize=(11.2, 14.0), dpi=125)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.44, right=0.97, top=0.80, bottom=0.195)

    bars = d["bars"]
    ys = range(len(bars))

    for y, b in zip(ys, bars):
        ax.barh(y, b["auc"], height=0.62, color=b["color"], zorder=3)
        # A value label sitting outside a sub-chance bar would run into the
        # chance line, so those go inside the bar instead.
        if b["auc"] < 0.5:
            ax.text(b["auc"] - 0.018, y, f"{b['auc']:.3f}",
                    va="center", ha="right", fontsize=22, fontweight="bold",
                    color="#ffffff", zorder=4)
        else:
            ax.text(b["auc"] + 0.016, y, f"{b['auc']:.3f}",
                    va="center", ha="left", fontsize=22, fontweight="bold",
                    color=INK, zorder=4)

    # Chance reference. Spans the bars only, so it stops short of its own
    # label rather than striking through it.
    ax.vlines(0.5, -0.38, len(bars) - 0.62, color=INK_SECONDARY,
              linestyle=(0, (6, 5)), linewidth=2.4, zorder=5)
    ax.text(0.5, -0.75, "chance", fontsize=18, color=INK_SECONDARY,
            fontweight="bold", va="center", ha="center", zorder=6)

    ax.set_yticks(list(ys))
    ax.set_yticklabels([b["label"] for b in bars], fontsize=18, color=INK)
    ax.set_ylim(len(bars) - 0.4, -1.05)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="x", labelsize=16, colors=INK_MUTED, length=0, pad=10)
    ax.tick_params(axis="y", length=0, pad=14)
    ax.set_xlabel("AUC", fontsize=18, color=INK_SECONDARY,
                  fontweight="bold", labelpad=12)

    ax.grid(False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(1.2)

    # Callout on the control: the AUC is high and the balanced accuracy is
    # exactly one half, which is the whole point of running it. Set inside
    # the bar so it cannot collide with the value label or the edge.
    i = next(i for i, b in enumerate(bars) if b["key"] == "E_shortcut")
    ax.text(bars[i]["auc"] - 0.018, i,
            f"balanced accuracy {d['shortcut_balanced_acc']:.3f}",
            va="center", ha="right", fontsize=15, fontweight="bold",
            color="#ffffff", zorder=6)

    fig.text(0.032, 0.977, "Same data. Same model.\nOnly the evaluation changed.",
             fontsize=38, fontweight="bold", color=INK, va="top",
             linespacing=1.15)
    fig.text(0.032, 0.873,
             "Pooling three public Parkinson's voice corpora:\n"
             "what the benchmark actually measures",
             fontsize=18, color=INK_SECONDARY, va="top", linespacing=1.4)

    handles = [
        Patch(facecolor=POOLED, edgecolor="none",
              label="Pooled cross-validation"),
        Patch(facecolor=HELDOUT, edgecolor="none",
              label="Held-out corpus / single corpus"),
    ]
    leg = fig.legend(handles=handles, loc="lower left",
                     bbox_to_anchor=(0.030, 0.083), ncol=2, frameon=False,
                     fontsize=17, handletextpad=0.7, columnspacing=2.2,
                     handlelength=1.5, handleheight=1.2)
    for text in leg.get_texts():
        text.set_color(INK)

    fig.text(
        0.032, 0.058,
        f"Corpus identity is recoverable from the same {d['n_shared']} shared "
        f"features at AUC {d['probe_min']:.3f}-{d['probe_max']:.3f}.\n"
        f"Pooled set: {d['n_rows']:,} recordings, "
        f"{d['pos_rate'] * 100:.1f}% positive. AUC is the mean across "
        f"{d['n_seeds']} seeds.",
        fontsize=15, color=INK_MUTED, va="top", linespacing=1.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=SURFACE, dpi=125)
    plt.close(fig)

    w, h = fig.get_size_inches() * 125
    return int(round(w)), int(round(h))


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=here / "results.json")
    p.add_argument("--out", type=Path, default=here / "figures" / "leakage.png")
    args = p.parse_args()

    d = load(args.results)

    print(f"Read {args.results}")
    print(f"  across_seeds aggregate, {d['n_seeds']} seeds\n")
    print(f"  {'protocol':<34}{'AUC':>10}")
    print("  " + "-" * 44)
    for b in d["bars"]:
        name = b["key"] + (f"/{b['corpus']}" if b["corpus"] else "")
        print(f"  {name:<34}{b['auc']:>10.6f}")
    print("  " + "-" * 44)
    print(f"  E_shortcut balanced_acc           {d['shortcut_balanced_acc']:>10.6f}")
    print(f"  H_corpus_id AUC range             "
          f"{d['probe_min']:.6f}-{d['probe_max']:.6f}")
    print(f"  pooled rows {d['n_rows']}, positive rate {d['pos_rate']:.6f}, "
          f"{d['n_shared']} shared features")

    w, h = render(d, args.out)
    print(f"\nWrote {args.out}  ({w}x{h})")


if __name__ == "__main__":
    main()
