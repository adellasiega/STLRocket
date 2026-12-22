#!/usr/bin/env python
"""
Critical difference diagrams of the resample comparison (scripts/run_resample_comparison.sh).

    python scripts/plot_cd_resamples.py [--res_dir results/comparison_resamples] \
        [--out_dir results/figures/cd_resamples] [--n_runs 30] [--complete]

Writes, as PDF and PNG:
  cd_all9        the nine methods of METHODS
  cd_no_tlinet   the same without TLINet, which has no runs on DuckDuckGeese and PEMS-SF

Each method's score on a dataset is its test balanced accuracy, averaged over the runs it has
there. A diagram uses the datasets where each of its methods has at least one run. If a
method has fewer than --n_runs runs on some of them, this is printed. With --complete, only
the datasets where every method of the diagram has all --n_runs runs are used.
The diagrams are drawn at the width of one column of the paper (COLUMN), with the short method
names of SHORT and the mean rank after each name. Ranks and cliques come from aeon: pairwise Wilcoxon signed-rank tests, Holm-corrected, at the
ALPHA of scripts/plot_comparison.py. Mean ranks and the datasets left out are printed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aeon.visualisation.results._critical_difference import (
    _compute_ranks, _find_cliques, _sort_by_average_rank)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_comparison as pc  # noqa: E402  (also sets the paper's matplotlib style)

pc.METHOD_STYLE.update({"roge": ("ROGE", "#555555", "*"), "tlinet": ("TLINet", "#8c564b", "d")})
METHODS = ["stlrocket", "multirockethydra", "catch22", "bombara", "roge", "tlinet", "rocket", "quant", "rdst"]
FIGURES = {"cd_all9": METHODS, "cd_no_tlinet": [m for m in METHODS if m != "tlinet"]}

SHORT = {"multirockethydra": "MR-Hydra", "bombara": "DT-STL"}      # defined in the paper
COLUMN = 3.375      # inches, IJCAI column


def plot_cd(a: pd.DataFrame):
    """Critical difference diagram of the scores a (dataset x method, higher is better)."""
    labels = [SHORT.get(m, pc.METHOD_STYLE[m][0]) for m in a.columns]
    scores, n = a.to_numpy(), len(labels)
    ranks = _compute_ranks(scores, False)
    names, r, ordered = _sort_by_average_rank(scores, labels, ranks)
    cliques, _ = _find_cliques(ranks, ordered, names, r, len(a), n, "wilcoxon", "holm", pc.ALPHA, False)
    bars = [b for b in map(np.flatnonzero, cliques) if len(b) > 1]

    # inches, y downwards; the best rank is on the right
    left, right, axis_y, row_h, bar_h = 0.88, 2.5, 0.2, 0.155, 0.07
    n_right = (n + 1) // 2
    rows_y = axis_y + 0.15 + bar_h * len(bars)
    height = rows_y + row_h * (n_right - 1) + 0.08
    fig = plt.figure(figsize=(COLUMN, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, COLUMN), ylim=(height, 0))
    ax.axis("off")

    def x(rank):
        return right - (rank - 1) / (n - 1) * (right - left)
    line = dict(color="black", solid_capstyle="butt")
    ax.plot([left, right], [axis_y, axis_y], lw=0.9, **line)
    for v in range(1, n + 1):
        ax.plot([x(v), x(v)], [axis_y - 0.05, axis_y], lw=0.9, **line)
        ax.text(x(v), axis_y - 0.07, str(v), ha="center", va="bottom", fontsize=7)
    for i, b in enumerate(bars):
        y = axis_y + 0.09 + bar_h * i
        ax.plot([x(r[b[-1]]) - 0.025, x(r[b[0]]) + 0.025], [y, y], lw=2, **line)
    for i in range(n):
        on_right = i < n_right
        y = rows_y + row_h * (i if on_right else n - 1 - i)
        end, side = (right + 0.06, 1) if on_right else (left - 0.08, -1)
        ax.plot([x(r[i]), x(r[i]), end], [axis_y, y, y], lw=0.6, color="black")
        ax.text(end + side * 0.03, y, f"{names[i]} ({r[i]:.2f})", va="center", fontsize=7,
                ha="left" if on_right else "right")
    return fig


def load(res_dir: Path) -> pd.DataFrame:
    rows = [json.loads(f.read_text()) for m in METHODS for f in sorted(res_dir.glob(f"*/run*/{m}.json"))]
    return pd.DataFrame(rows)[["method", "dataset", "run", "bacc_test"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res_dir", default="results/comparison_resamples")
    ap.add_argument("--out_dir", default="results/figures/cd_resamples")
    ap.add_argument("--n_runs", type=int, default=30)
    ap.add_argument("--complete", action="store_true",
                    help="only the datasets where every method has all --n_runs runs")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load(Path(args.res_dir))
    acc = df.groupby(["dataset", "method"]).bacc_test.mean().unstack()
    n_runs = df.groupby(["dataset", "method"]).run.nunique().unstack()

    for name, methods in FIGURES.items():
        keep = n_runs[methods].ge(args.n_runs).all(axis=1) if args.complete else acc[methods].notna().all(axis=1)
        a = acc.loc[keep, methods]
        print(f"\n{name}: {len(methods)} methods on {len(a)} datasets; "
              f"left out: {', '.join(sorted(set(acc.index) - set(a.index))) or 'none'}")
        partial = n_runs.loc[a.index, methods].lt(args.n_runs)
        for m in methods:
            ds = sorted(partial.index[partial[m]])
            if ds:
                runs = sorted(set(n_runs.loc[ds, m].astype(int)))
                print(f"  {m}: fewer than {args.n_runs} runs on {', '.join(ds)} ({'/'.join(map(str, runs))} runs)")
        print(a.rank(axis=1, ascending=False).mean().sort_values().round(2).to_string())

        fig = plot_cd(a)
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"{name}.{ext}", dpi=300, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
