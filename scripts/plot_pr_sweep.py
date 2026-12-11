#!/usr/bin/env python
"""
Precision-coverage trade-off of the instance explanations of STLRocket (over the confidence alpha
of its Wilson bound), the probabilistic inflated AXp (over delta) and Anchors (over its precision
threshold tau), from `PR_SWEEP=1 bash scripts/run_instance_comparison.sh` (methods stlrocket@<alpha>,
piaxp@<delta>, anchors@<tau>: same models and explained test series).

Per (dataset, method variant), over its runs: test precision is the mean over the explanations
satisfied by at least one other test series (average precision, never pooled), coverage and
length the means over the explanations found, and found the share of explained series with an
explanation. Datasets average runs first. A dataset enters the averaged figure only if every
variant found explanations for at least --min_found of its series (Anchors times out on large
models); the others are listed and appear in the per-dataset figure. Written to --out_dir:
  pr_sweep_points.csv     one row per (dataset, variant): method, parameter, precision,
                          coverage, length, found, explained series
  pr_sweep.pdf/.png       (a) precision against coverage, one curve per method over its parameter,
                          marker area proportional to the mean length; (b) coverage against mean
                          length (literals). Mean over the common datasets.
  pr_sweep_datasets.pdf/.png  panel (a) for every dataset

    python scripts/plot_pr_sweep.py [--in_dir results/pr_sweep] [--out_dir results/figures]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# method -> (label, parameter symbol, color, marker)
METHODS = {"stlrocket": ("STLRocket", r"\alpha", "#2a78d6", "o"),
           "piaxp": ("PIAXp", r"\delta", "#eb6834", "s"),
           "anchors": ("Anchors", r"\tau", "#1baf7a", "^")}
INK, INK_2, GRID = "#000000", "#444444", "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "font.size": 10, "axes.titlesize": 10, "legend.fontsize": 9,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": 0.6,
    "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "lines.linewidth": 1.2, "legend.frameon": True,
    "legend.fancybox": False, "legend.edgecolor": INK, "legend.framealpha": 1.0, "pdf.fonttype": 42,
})


def load(in_dir: Path) -> pd.DataFrame:
    files = sorted(in_dir.glob("*.instances.csv.gz"))
    if not files:
        raise SystemExit(f"no .instances.csv.gz in {in_dir}")
    d = pd.concat([pd.read_csv(f).assign(dataset=f.name.split("_run")[0],
                                         run=int(f.name.split("_run")[1].split(".")[0])) for f in files],
                  ignore_index=True)
    d = d[(d.split == "test") & (d.status != "skipped")].copy()
    d["family"] = d.method.str.split("@").str[0]
    d["param"] = pd.to_numeric(d.method.str.split("@").str[1], errors="coerce")
    d = d[d.family.isin(METHODS)]
    d["found"] = d.found.astype(bool)
    return d


def points(d: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, variant): means over runs of the per-run means."""
    def per_run(g):
        f = g[g.found]
        return pd.Series({"precision": f.precision_test.mean(), "coverage": f.coverage_test.mean(),
                          "length": f.length.mean(), "found": g.found.mean(), "n": len(g)})
    r = d.groupby(["dataset", "family", "param", "method", "run"]).apply(per_run, include_groups=False)
    p = r.groupby(level=["dataset", "family", "param", "method"]).agg(
        precision=("precision", "mean"), coverage=("coverage", "mean"), length=("length", "mean"),
        found=("found", "mean"), n=("n", "sum"))
    return p.reset_index()


def style_axis(ax):
    ax.grid(color=GRID, linewidth=0.4, linestyle=":")
    ax.set_axisbelow(True)


def draw_pr(ax, p: pd.DataFrame, size_scale: float, annotate: bool):
    for fam, (label, sym, color, marker) in METHODS.items():
        s = p[p.family == fam].sort_values("param")
        if s.empty:
            continue
        ax.plot(s.coverage, s.precision, color=color, linewidth=1.0, zorder=2)
        ax.scatter(s.coverage, s.precision, s=size_scale * s.length, color=color, marker=marker,
                   edgecolor=INK, linewidth=0.4, zorder=3, label=label)
        if annotate:
            for _, r in s.iloc[[0, -1]].iterrows():
                ax.annotate(f"${sym}={r.param:g}$", (r.coverage, r.precision), xytext=(4, 4),
                            textcoords="offset points", fontsize=7, color=color)
    style_axis(ax)


def plot_mean(p: pd.DataFrame, datasets: list[str]):
    m = (p[p.dataset.isin(datasets)].groupby(["family", "param", "method"])
         [["precision", "coverage", "length", "found"]].mean().reset_index())
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), constrained_layout=True)
    draw_pr(axes[0], m, 25, annotate=True)
    axes[0].set_xlabel("Test coverage")
    axes[0].set_ylabel("Test precision")
    axes[0].set_title("(a) Precision vs coverage (marker area: length)")
    for fam, (label, sym, color, marker) in METHODS.items():
        s = m[m.family == fam].sort_values("param")
        if not s.empty:
            axes[1].plot(s.length, s.coverage, color=color, marker=marker, markeredgecolor=INK,
                         markeredgewidth=0.4, label=label)
    axes[1].set_xlabel("Mean length (literals)")
    axes[1].set_ylabel("Test coverage")
    axes[1].set_title("(b) Coverage vs length")
    style_axis(axes[1])
    axes[1].legend(loc="upper right")
    fig.suptitle(f"Mean over {len(datasets)} datasets", fontsize=9, color=INK_2)
    return fig, m


def plot_datasets(p: pd.DataFrame):
    ds = sorted(p.dataset.unique())
    ncol = 5
    nrow = int(np.ceil(len(ds) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.1 * nrow), constrained_layout=True,
                             squeeze=False)
    for ax, name in zip(axes.flat, ds):
        draw_pr(ax, p[p.dataset == name], 8, annotate=False)
        ax.set_title(name, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(ds):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    fig.supxlabel("Test coverage", fontsize=9)
    fig.supylabel("Test precision", fontsize=9)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=Path, default=Path("results/pr_sweep"))
    ap.add_argument("--out_dir", type=Path, default=Path("results/figures"))
    ap.add_argument("--min_found", type=float, default=0.5,
                    help="share of series every variant must explain for a dataset to enter the mean")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    p = points(load(args.in_dir))
    p.to_csv(args.out_dir / "pr_sweep_points.csv", index=False)
    n_variants = p.method.nunique()
    ok = p[p.found >= args.min_found].groupby("dataset").method.nunique()
    common = sorted(ok[ok == n_variants].index)
    left_out = sorted(set(p.dataset) - set(common))
    print(f"{len(common)} datasets in the mean; left out (some variant found < {args.min_found:g}): "
          f"{', '.join(left_out) or 'none'}")
    if not common:
        raise SystemExit("no dataset where every variant explains enough series")

    fig, m = plot_mean(p, common)
    print(m.round(3).to_string(index=False))
    for name, f in (("pr_sweep", fig), ("pr_sweep_datasets", plot_datasets(p))):
        for ext in ("pdf", "png"):
            f.savefig(args.out_dir / f"{name}.{ext}", dpi=200, facecolor="white")
        print(f"wrote {args.out_dir / name}.{{pdf,png}}")


if __name__ == "__main__":
    main()
