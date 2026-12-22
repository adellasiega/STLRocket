#!/usr/bin/env python
"""
Plots the validation ablations of the classifier, on the 10 datasets of scripts/run_ablation.sh:
depth x number of formulae (stage 1), Until (stage 2), the cut point read off the saved lambda
paths (stage 3) and lasso vs ridge vs decision tree (stage 4, scripts/run_classifier_ablation.sh);
and of the local rules: the level alpha of the Wilson bound.

    python scripts/plot_ablation.py --depth 2 --n_formulas 10000 [--cut_until 0] [--out_dir results/figures]

--depth and --n_formulas are the best configuration (d*, M*) of stage 1. A stage whose results
directory does not exist yet is skipped. Datasets at chance (CHANCE) are dropped. Every figure
averages runs within a dataset first and datasets second. Writes, as PDF and PNG:
  ablation_depth_budget     (a) validation balanced accuracy and (b) number of selected formulae
                            against the number of sampled formulae M, one line per depth, at the
                            1-SE lambda. Bands: standard error over runs.
  ablation_depth_paired     per dataset, the paired difference in validation balanced accuracy
                            between consecutive depths at M = --n_formulas (same split and seed),
                            with its standard error over runs
  ablation_until_paired     per dataset, the paired difference with Until minus without, at
                            (d*, M*) (--until_dir)
  ablation_cut_point        validation balanced accuracy against the number of selected formulae,
                            one point per cut point and one curve per depth, at M = --n_formulas
                            and until_weight = --cut_until (read from --until_dir if 1)
  ablation_classifier       per dataset, validation balanced accuracy and number of formulae used
                            by lasso, ridge and the decision tree on the same bank (--clf_dir)
  ablation_alpha            validation (a) coverage and (b) precision of the local rules of the
                            validation series against their length, one point per alpha (--plb_dir)

With --paper_dir paper-ijcai, also writes the supplementary material of the IJCAI paper:
figures/ablation_depth_budget.pdf, figures/ablation_cut_point.pdf (best depth only),
figures/ablation_alpha.pdf (if --plb_dir exists) and the tables
tables/ablation_until.tex and tables/ablation_classifier.tex, and prints the paired tests over
the datasets (two-sided Wilcoxon signed-rank on the per-dataset means) quoted in its text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
from scipy.stats import wilcoxon

CHANCE = ["AtrialFibrillation", "StandWalkJump", "SelfRegulationSCP2"]
CUT_POINTS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]
# depth -> (color, marker, linestyle); marker and linestyle repeat the identity for print
DEPTH_STYLE = {1: ("#2a78d6", "o", "-"), 2: ("#eb6834", "s", "--"), 3: ("#1baf7a", "^", ":")}
# classifier -> (label, color, marker)
CLASSIFIER_STYLE = {"lasso": ("Lasso (STLRocket)", "#2a78d6", "o"), "ridge": ("Ridge", "#eb6834", "s"),
                    "tree": ("Decision tree", "#1baf7a", "^")}
INK, INK_2, GRID = "#000000", "#444444", "#d9d9d9"

# Computer Modern (bundled with matplotlib), so the figures match the paper's font
# without needing a LaTeX installation
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "font.size": 10, "axes.titlesize": 10, "legend.fontsize": 9,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": 0.6,
    "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.2, "lines.markersize": 4.5, "legend.frameon": True, "legend.fancybox": False,
    "legend.edgecolor": INK, "legend.framealpha": 1.0, "patch.linewidth": 0.6, "pdf.fonttype": 42,
})


def load_rows(res_dir: Path) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(f) for f in sorted(res_dir.glob("*.csv")) if f.stat().st_size > 0],
                   ignore_index=True)  # empty: a task still running
    df = df[(df.status == "ok") & ~df.dataset.isin(CHANCE)].copy()
    return df.astype({"depth_max": int, "n_formulas": int})


def load_cut_points(res_dir: Path, until_weight: float = 0.0) -> pd.DataFrame:
    """One row per (fit, cut point): validation balanced accuracy and model size at the lambda
    that cut point selects, i.e. the first one within cut_point standard errors of the best CV score.
    Only the fits with the given until_weight."""
    rows = []
    for f in sorted(res_dir.glob("*.paths.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["dataset"] in CHANCE or float(r["until_weight"]) != until_weight:
                continue
            cv, se = np.array(r["cv_mean_score"]), np.array(r["cv_standard_error"])
            best = r["index_cvmax"]
            for c in CUT_POINTS:
                i = int(np.argmax(cv >= cv[best] - c * se[best]))
                rows.append({"dataset": r["dataset"], "run": r["run"], "depth_max": int(r["depth_max"]),
                             "n_formulas": int(r["n_formulas"]), "cut_point": c,
                             "val_balanced_accuracy": r["val_balanced_accuracy_path"][i],
                             "n_selected": r["n_selected_path"][i]})
    return pd.DataFrame(rows)


def mean_and_se(df: pd.DataFrame, by: list[str], col: str) -> pd.DataFrame:
    """Mean over datasets of the per-dataset mean of col, and its standard error over runs."""
    g = df.groupby(by + ["dataset"])[col].agg(["mean", "sem"]).reset_index()
    out = g.groupby(by).agg(mean=("mean", "mean"), var=("sem", lambda s: (s.fillna(0) ** 2).sum()),
                            n=("mean", "size"))
    out["se"] = np.sqrt(out["var"]) / out["n"]
    return out[["mean", "se"]].reset_index()


def style_axis(ax):
    ax.grid(color=GRID, linewidth=0.4, linestyle=":")
    ax.set_axisbelow(True)


def plot_depth_budget(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), constrained_layout=True)
    panels = [("val_balanced_accuracy", "Validation balanced accuracy"), ("n_selected", "Selected formulae")]
    for ax, (col, label) in zip(axes, panels):
        t = mean_and_se(df, ["depth_max", "n_formulas"], col)
        for depth, (color, marker, ls) in DEPTH_STYLE.items():
            s = t[t.depth_max == depth]
            ax.fill_between(s.n_formulas, s["mean"] - s.se, s["mean"] + s.se, color=color, alpha=0.15, linewidth=0)
            ax.plot(s.n_formulas, s["mean"], color=color, marker=marker, linestyle=ls,
                    label=f"depth {depth}")
        ax.set_xscale("log")
        ax.set_xticks(sorted(df.n_formulas.unique()), [f"{m:,}" for m in sorted(df.n_formulas.unique())])
        ax.minorticks_off()
        ax.set_xlabel("Sampled formulae $M$")
        ax.set_ylabel(label)
        style_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Patch(facecolor=INK_2, alpha=0.2, linewidth=0))
    labels.append(r"$\pm 1$ s.e. over runs")
    axes[0].legend(handles, labels, loc="upper left")
    return fig


def plot_cut_point(cuts: pd.DataFrame, n_formulas: int, best_depth: int):
    """One curve per depth in cuts. Several depths: log x axis, since depth 1 selects many more
    formulae; a single depth: linear x axis, and no legend entry for the curve."""
    s = cuts[cuts.n_formulas == n_formulas]
    single = s.depth_max.nunique() == 1
    acc = s.groupby(["depth_max", "cut_point", "dataset"]).val_balanced_accuracy.mean().groupby(level=[0, 1]).mean()
    size = s.groupby(["depth_max", "cut_point", "dataset"]).n_selected.mean().groupby(level=[0, 1]).mean()
    fig, ax = plt.subplots(figsize=(4.6, 3.3), constrained_layout=True)
    for depth, (color, marker, ls) in DEPTH_STYLE.items():
        if depth not in acc.index.get_level_values(0):
            continue
        x, y = size[depth], acc[depth]
        ax.plot(x, y, color=color, marker=marker, linestyle=ls, label=None if single else f"depth {depth}")
        ax.plot(x[1], y[1], marker=marker, markersize=7, color=color, markeredgecolor=INK,
                markeredgewidth=1.0, linestyle="none")  # the 1-SE rule
    for c in CUT_POINTS:  # cut point values, once, on the curve of the best depth
        ax.annotate(f"{c:g}", (size[best_depth][c], acc[best_depth][c]), xytext=(5, -9),
                    textcoords="offset points", ha="left", fontsize=8, color=INK_2)
    ax.plot([], [], marker="o", markersize=7, color="white", markeredgecolor=INK,
            markeredgewidth=1.0, linestyle="none", label="cut point 1 (1-SE rule)")
    if single:
        ax.margins(0.07, 0.1)      # room for the labels of the outer points
    else:
        ax.set_xscale("log")
        lo, hi = ax.get_xlim()
        nice = [m * 10 ** e for e in range(0, 6) for m in (1, 1.5, 2, 3, 5, 7.5)]
        ax.set_xticks([t for t in nice if lo <= t <= hi], [f"{t:g}" for t in nice if lo <= t <= hi])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.minorticks_off()
    ax.set_xlabel("Selected formulae")
    ax.set_ylabel("Validation balanced accuracy")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=2)
    style_axis(ax)
    return fig


def plot_depth_paired(df: pd.DataFrame, n_formulas: int):
    s = df[df.n_formulas == n_formulas]
    wide = s.pivot_table(index=["dataset", "run"], columns="depth_max", values="val_balanced_accuracy")
    pairs = [(1, 2), (2, 3)]
    stats = {p: (wide[p[1]] - wide[p[0]]).dropna().groupby("dataset").agg(["mean", "sem"]) for p in pairs}
    order = stats[pairs[0]]["mean"].sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 0.2 * len(order) + 1.0), sharey=True, sharex=True,
                             constrained_layout=True)
    for ax, (a, b) in zip(axes, pairs):
        t = stats[(a, b)].reindex(order)
        color = DEPTH_STYLE[b][0]
        y = np.arange(len(order))
        ax.axvline(0, color=INK, linewidth=0.6)
        ax.errorbar(t["mean"], y, xerr=t["sem"], fmt="o", color=color, ecolor=color, elinewidth=1.0,
                    capsize=2)
        m = t["mean"]
        ax.set_title(f"Depth {b} $-$ depth {a}\nmean ${m.mean():+.3f}$, {(m > 0).sum()} up, {(m < 0).sum()} down")
        ax.set_yticks(y, order)
        ax.set_xlabel("Difference in validation balanced accuracy\n(mean $\\pm 1$ s.e. over runs)")
        style_axis(ax)
        ax.tick_params(axis="y", length=0)
    return fig


def plot_until_paired(df: pd.DataFrame, depth: int, n_formulas: int):
    s = df[(df.depth_max == depth) & (df.n_formulas == n_formulas)]
    wide = s.pivot_table(index=["dataset", "run"], columns="until_weight", values="val_balanced_accuracy")
    t = (wide[1.0] - wide[0.0]).dropna().groupby("dataset").agg(["mean", "sem"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(4.6, 0.2 * len(t) + 1.2), constrained_layout=True)
    y = np.arange(len(t))
    ax.axvline(0, color=INK, linewidth=0.6)
    ax.errorbar(t["mean"], y, xerr=t["sem"], fmt="o", color=DEPTH_STYLE[2][0], elinewidth=1.0, capsize=2)
    m = t["mean"]
    ax.set_title(f"With Until $-$ without (depth {depth}, $M$ = {n_formulas:,})\n"
                 f"mean ${m.mean():+.3f}$, {(m > 0).sum()} up, {(m < 0).sum()} down")
    ax.set_yticks(y, t.index)
    ax.set_xlabel("Difference in validation balanced accuracy\n(mean $\\pm 1$ s.e. over runs)")
    style_axis(ax)
    ax.tick_params(axis="y", length=0)
    return fig


def load_classifier_rows(clf_dir: Path) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(f) for f in sorted(clf_dir.glob("*.csv")) if f.stat().st_size > 0],
                   ignore_index=True)  # empty: a task still running
    return df[(df.status == "ok") & ~df.dataset.isin(CHANCE)].copy()


def plot_classifier(df: pd.DataFrame):
    """Per dataset (sorted by the lasso's accuracy) and on average: validation balanced accuracy and
    number of formulae used, mean +- s.e. over runs, one marker per classifier."""
    g = df.groupby(["classifier", "dataset"])[["val_balanced_accuracy", "n_selected"]].agg(["mean", "sem"])
    order = g.loc["lasso"][("val_balanced_accuracy", "mean")].sort_values().index.tolist()
    rows = order + ["Mean"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 0.22 * len(rows) + 1.3), sharey=True, constrained_layout=True)
    panels = [("val_balanced_accuracy", "Validation balanced accuracy", "linear"),
              ("n_selected", "Formulae used by the model", "log")]
    offsets = dict(zip(CLASSIFIER_STYLE, (-0.2, 0.0, 0.2)))
    for ax, (col, label, scale) in zip(axes, panels):
        for clf, (name, color, marker) in CLASSIFIER_STYLE.items():
            if clf not in g.index.get_level_values(0):
                continue
            t = g.loc[clf][col].reindex(order)
            t.loc["Mean"] = [t["mean"].mean(), np.sqrt((t["sem"].fillna(0) ** 2).sum()) / len(t)]
            y = np.arange(len(rows)) + offsets[clf]
            ax.errorbar(t["mean"], y, xerr=t["sem"], fmt=marker, color=color, elinewidth=1.0, capsize=2,
                        label=name)
        ax.axhline(len(order) - 0.5, color=INK, linewidth=0.6)
        ax.set_xscale(scale)
        ax.set_xlabel(f"{label}\n(mean $\\pm 1$ s.e. over runs)")
        style_axis(ax)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(np.arange(len(rows)), rows)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.0, 1.02), ncols=3)
    return fig


def load_alpha_rows(plb_dir: Path) -> pd.DataFrame:
    """One row per (dataset, run, alpha): the rules explaining the validation series, measured on
    the validation set. Precision is averaged over the rules that cover at least one series of it.
    Runs whose model is empty have no rules and are dropped."""
    df = pd.concat([pd.read_csv(f) for f in sorted(plb_dir.glob("*.variants.csv"))], ignore_index=True)
    df = df[(df.construction == "ordered_scan") & (df.candidates == "gxi")]
    df = df.rename(columns={"confidence": "alpha", "val_prec_val": "precision",
                            "val_coverage_val": "coverage", "val_length": "length"})
    return df[["dataset", "run", "alpha", "precision", "coverage", "length"]].dropna(subset=["length"])


def plot_alpha(df: pd.DataFrame):
    """Both y axes span the same range, so the slopes of the two panels are comparable."""
    x = mean_and_se(df, ["alpha"], "length").set_index("alpha")["mean"]
    color, marker, _ = DEPTH_STYLE[1]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharex=True, constrained_layout=True)
    stats = {c: mean_and_se(df, ["alpha"], c).set_index("alpha") for c in ("coverage", "precision")}
    span = 1.35 * max((t["mean"] + t.se).max() - (t["mean"] - t.se).min() for t in stats.values())
    for ax, (col, t) in zip(axes, stats.items()):
        ax.fill_between(x, t["mean"] - t.se, t["mean"] + t.se, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, t["mean"], color=color, marker=marker)
        ax.plot(x[0.95], t["mean"][0.95], marker=marker, markersize=7, color=color, markeredgecolor=INK,
                markeredgewidth=1.0, linestyle="none")  # the value used everywhere else
        for i, a in enumerate(x.index):  # alternate sides: the first values are close together
            ax.annotate(f"{a:g}", (x[a], t["mean"][a]), xytext=(0, 9 if i % 2 else -9),
                        textcoords="offset points", ha="center", va="bottom" if i % 2 else "top",
                        fontsize=8, color=INK_2)
        mid = ((t["mean"] + t.se).max() + (t["mean"] - t.se).min()) / 2
        ax.set_ylim(mid - span / 2, mid + span / 2)
        ax.margins(x=0.07)
        ax.set_xlabel(r"Rule length $|\mathcal{S}|$")
        ax.set_ylabel(f"Validation {col}")
        style_axis(ax)
    handles = [plt.Line2D([], [], marker=marker, markersize=7, color="white", markeredgecolor=INK,
                          markeredgewidth=1.0, linestyle="none"), Patch(facecolor=color, alpha=0.15, linewidth=0)]
    axes[0].legend(handles, [r"$\alpha = 0.95$", r"$\pm 1$ s.e. over runs"], loc="upper left")
    return fig


def print_alpha_tests(df: pd.DataFrame, ref: float = 0.95) -> None:
    """Paired comparisons of alpha = ref with the others, on the per-dataset means over runs."""
    g = df.groupby(["alpha", "dataset"])[["precision", "coverage", "length"]].mean()
    for a in [a for a in sorted(df.alpha.unique()) if a != ref]:
        for col in g.columns:
            x, y = g.loc[ref, col], g.loc[a, col]
            d = x - y
            print(f"alpha {ref:g} - {a:<6g}{col:10s} {y.mean():.3f} -> {x.mean():.3f}  diff {d.mean():+.3f}  "
                  f"{(d > 0).sum()} up {(d < 0).sum()} down  p = {wilcoxon(d).pvalue:.3f}")


def mean_se(t: pd.DataFrame) -> tuple[float, float]:
    """Mean over datasets of t['mean'], and its standard error over runs from t['sem']."""
    return t["mean"].mean(), float(np.sqrt((t["sem"].fillna(0) ** 2).sum()) / len(t))


def latex_table(caption: str, label: str, cols: str, header: list[str], rows: list[str], mean: str) -> str:
    return "\n".join([r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
                      rf"\begin{{tabular}}{{{cols}}}", r"\toprule", *header, r"\midrule", *rows,
                      r"\midrule", mean, r"\bottomrule", r"\end{tabular}",
                      rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]) + "\n"


def until_table(df: pd.DataFrame, depth: int, n_formulas: int) -> str:
    s = df[(df.depth_max == depth) & (df.n_formulas == n_formulas)]
    acc = s.groupby(["dataset", "until_weight"]).val_balanced_accuracy.mean().unstack()
    time = s.groupby(["dataset", "until_weight"]).time_feats_s.mean().unstack()
    ratio = time[1.0] / time[0.0]
    wide = s.pivot_table(index=["dataset", "run"], columns="until_weight", values="val_balanced_accuracy")
    diff = (wide[1.0] - wide[0.0]).dropna().groupby("dataset").agg(["mean", "sem"])
    rows = [f"{d} & {acc.loc[d, 0.0]:.3f} & {acc.loc[d, 1.0]:.3f} & ${diff.loc[d, 'mean']:+.3f} \\pm "
            f"{diff.loc[d, 'sem']:.3f}$ & {ratio[d]:.1f} \\\\" for d in acc.index]
    m, se = mean_se(diff)
    mean = (f"Mean & {acc[0.0].mean():.3f} & {acc[1.0].mean():.3f} & ${m:+.3f} \\pm {se:.3f}$ & "
            f"{ratio.mean():.1f} \\\\")
    return latex_table(
        r"Validation balanced accuracy without and with the operator $\mathbf{U}$ ($d_\text{max} = "
        f"{depth}$, $M = 10^{{{int(np.log10(n_formulas))}}}$), mean over $10$ paired runs; difference with its "
        r"standard error over the runs. Time: feature extraction time with the operator, relative to without.",
        "tab:ablation_until", "lrrrr", [r"Dataset & Without & With & Difference & Time \\"], rows, mean)


def classifier_table(df: pd.DataFrame) -> str:
    g = df.groupby(["dataset", "classifier"])[["val_balanced_accuracy", "n_selected"]].mean().unstack()
    clfs = list(CLASSIFIER_STYLE)

    def row(name, v):
        best = max(round(v["val_balanced_accuracy"][c], 3) for c in clfs)
        acc = [f"{v['val_balanced_accuracy'][c]:.3f}" for c in clfs]
        acc = [rf"\textbf{{{a}}}" if float(a) == best else a for a in acc]
        return " & ".join([name, *acc, *(f"{v['n_selected'][c]:.0f}" for c in clfs)]) + r" \\"
    heads = " & ".join(["Lasso", "Ridge", "Tree"] * 2)
    return latex_table(
        "Validation balanced accuracy (best in bold) and number of formulae used by the lasso of STLRocket, by a "
        "ridge classifier and by a decision tree on the same bank of formulae, mean over $10$ paired runs.",
        "tab:ablation_classifier", "lrrrrrr",
        [r" & \multicolumn{3}{c}{Balanced accuracy} & \multicolumn{3}{c}{Formulae} \\",
         r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}", rf"Dataset & {heads} \\"],
        [row(d, g.loc[d]) for d in g.index], row("Mean", g.mean()))


def print_tests(df: pd.DataFrame, until: pd.DataFrame, clf: pd.DataFrame, cuts: pd.DataFrame,
                depth: int, n_formulas: int) -> None:
    """Paired comparisons quoted in the supplementary material, on the per-dataset means over runs."""
    k = df.groupby(["depth_max", "n_formulas", "dataset"]).val_balanced_accuracy.mean()
    u = until.groupby(["until_weight", "dataset"]).val_balanced_accuracy.mean()
    c = clf.groupby(["classifier", "dataset"]).val_balanced_accuracy.mean()
    q = cuts[(cuts.n_formulas == n_formulas) & (cuts.depth_max == depth)]
    q = q.groupby(["cut_point", "dataset"])[["val_balanced_accuracy", "n_selected"]].mean()
    a = q.val_balanced_accuracy
    pairs = [(f"depth {depth} - {depth - 1}", k[depth, n_formulas], k[depth - 1, n_formulas]),
             (f"depth {depth + 1} - {depth}", k[depth + 1, n_formulas], k[depth, n_formulas]),
             *((f"M {m} - {n_formulas}", k[depth, m], k[depth, n_formulas])
               for m in sorted(df.n_formulas.unique()) if m != n_formulas),
             ("with - without until", u[1.0], u[0.0]), ("ridge - lasso", c["ridge"], c["lasso"]),
             ("tree - lasso", c["tree"], c["lasso"]), ("cut 0 - cut 1", a[0], a[1])]
    for name, x, y in pairs:
        d = x - y
        print(f"{name:24s} {y.mean():.3f} -> {x.mean():.3f}  diff {d.mean():+.3f}  {(d > 0).sum()} up "
              f"{(d < 0).sum()} down  p = {wilcoxon(d).pvalue:.3f}")
    print(q.groupby("cut_point").mean().round(3).to_string())
    t = df[df.depth_max == depth].groupby(["n_formulas", "dataset"])[["time_feats_s", "n_selected"]].mean()
    print(t.groupby("n_formulas").agg(["median", "mean"]).round(1).to_string())


def write_paper(paper_dir: Path, df, until, clf, cuts, depth: int, n_formulas: int) -> None:
    (paper_dir / "figures").mkdir(parents=True, exist_ok=True)
    (paper_dir / "tables").mkdir(parents=True, exist_ok=True)
    for name, fig in (("ablation_depth_budget", plot_depth_budget(df)),
                      ("ablation_cut_point", plot_cut_point(cuts[cuts.depth_max == depth], n_formulas, depth))):
        fig.savefig(paper_dir / "figures" / f"{name}.pdf", facecolor="white")
    (paper_dir / "tables" / "ablation_until.tex").write_text(until_table(until, depth, n_formulas))
    (paper_dir / "tables" / "ablation_classifier.tex").write_text(classifier_table(clf))
    print(f"wrote the ablation figures and tables to {paper_dir}")
    print_tests(df, until, clf, cuts, depth, n_formulas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper_dir", type=Path, help="also write the figures and tables of the IJCAI paper there")
    ap.add_argument("--res_dir", default="results/ablation/depth_budget", help="stage 1: depth x M")
    ap.add_argument("--until_dir", default="results/ablation/until", help="stage 2: Until")
    ap.add_argument("--clf_dir", default="results/ablation/classifier", help="stage 4: classifiers")
    ap.add_argument("--plb_dir", type=Path, default="results/ablation/plb", help="alpha of the local rules")
    ap.add_argument("--out_dir", default="results/figures")
    ap.add_argument("--depth", type=int, default=2, help="best depth d* of stage 1")
    ap.add_argument("--n_formulas", type=int, default=10000, help="best M* of stage 1")
    ap.add_argument("--cut_until", type=float, default=0.0,
                    help="until_weight of the cut-point figure (1: read from --until_dir)")
    args = ap.parse_args()
    res_dir, until_dir, clf_dir = Path(args.res_dir), Path(args.until_dir), Path(args.clf_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    figures = {}
    if res_dir.is_dir():
        df = load_rows(res_dir)
        figures["ablation_depth_budget"] = plot_depth_budget(df)
        figures["ablation_depth_paired"] = plot_depth_paired(df, args.n_formulas)
    if until_dir.is_dir():
        figures["ablation_until_paired"] = plot_until_paired(load_rows(until_dir), args.depth, args.n_formulas)
    cut_dir = until_dir if args.cut_until else res_dir
    if cut_dir.is_dir():
        figures["ablation_cut_point"] = plot_cut_point(load_cut_points(cut_dir, args.cut_until),
                                                       args.n_formulas, args.depth)
    if clf_dir.is_dir():
        figures["ablation_classifier"] = plot_classifier(load_classifier_rows(clf_dir))
    if args.plb_dir.is_dir():
        figures["ablation_alpha"] = plot_alpha(load_alpha_rows(args.plb_dir))
    for name, fig in figures.items():
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"{name}.{ext}", dpi=200, facecolor="white")
        print(f"wrote {out_dir / name}.{{pdf,png}}")
    if args.paper_dir:
        write_paper(args.paper_dir, load_rows(res_dir), load_rows(until_dir), load_classifier_rows(clf_dir),
                    load_cut_points(res_dir), args.depth, args.n_formulas)
        if args.plb_dir.is_dir():
            alpha = load_alpha_rows(args.plb_dir)
            plot_alpha(alpha).savefig(args.paper_dir / "figures" / "ablation_alpha.pdf", facecolor="white")
            print_alpha_tests(alpha)


if __name__ == "__main__":
    main()
