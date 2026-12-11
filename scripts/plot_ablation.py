#!/usr/bin/env python
"""
Plots the validation ablations of the classifier, on the 10 datasets of scripts/run_ablation.sh:
depth x number of formulae (stage 1), Until (stage 2), the cut point read off the saved lambda
paths (stage 3) and lasso vs ridge vs decision tree (stage 4, scripts/run_classifier_ablation.sh).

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
    s = cuts[cuts.n_formulas == n_formulas]
    acc = s.groupby(["depth_max", "cut_point", "dataset"]).val_balanced_accuracy.mean().groupby(level=[0, 1]).mean()
    size = s.groupby(["depth_max", "cut_point", "dataset"]).n_selected.mean().groupby(level=[0, 1]).mean()
    fig, ax = plt.subplots(figsize=(4.6, 3.3), constrained_layout=True)
    for depth, (color, marker, ls) in DEPTH_STYLE.items():
        if depth not in acc.index.get_level_values(0):
            continue
        x, y = size[depth], acc[depth]
        ax.plot(x, y, color=color, marker=marker, linestyle=ls, label=f"depth {depth}")
        ax.plot(x[1], y[1], marker=marker, markersize=7, color=color, markeredgecolor=INK,
                markeredgewidth=1.0, linestyle="none")  # the 1-SE rule
    for c in CUT_POINTS:  # cut point values, once, on the curve of the best depth
        ax.annotate(f"{c:g}", (size[best_depth][c], acc[best_depth][c]), xytext=(5, -9),
                    textcoords="offset points", ha="left", fontsize=8, color=INK_2)
    ax.plot([], [], marker="o", markersize=7, color="white", markeredgecolor=INK,
            markeredgewidth=1.0, linestyle="none", label="cut point 1 (1-SE rule)")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default="results/ablation/depth_budget", help="stage 1: depth x M")
    ap.add_argument("--until_dir", default="results/ablation/until", help="stage 2: Until")
    ap.add_argument("--clf_dir", default="results/ablation/classifier", help="stage 4: classifiers")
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
    for name, fig in figures.items():
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"{name}.{ext}", dpi=200, facecolor="white")
        print(f"wrote {out_dir / name}.{{pdf,png}}")


if __name__ == "__main__":
    main()
