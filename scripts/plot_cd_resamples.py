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
method has fewer than --n_runs runs on some of them, the title says so. With --complete, only
the datasets where every method of the diagram has all --n_runs runs are used.
Ranks and cliques come from aeon: pairwise Wilcoxon signed-rank tests, Holm-corrected, at the
ALPHA of scripts/plot_comparison.py. Mean ranks and the datasets left out are printed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_comparison as pc  # noqa: E402  (also sets the paper's matplotlib style)

pc.METHOD_STYLE.update({"roge": ("ROGE", "#555555", "*"), "tlinet": ("TLINet", "#8c564b", "d")})
METHODS = ["stlrocket", "multirockethydra", "catch22", "bombara", "roge", "tlinet", "rocket", "quant", "rdst"]
FIGURES = {"cd_all9": METHODS, "cd_no_tlinet": [m for m in METHODS if m != "tlinet"]}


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
        notes = []
        for m in methods:
            ds = sorted(partial.index[partial[m]])
            if ds:
                runs = sorted(set(n_runs.loc[ds, m].astype(int)))
                print(f"  {m}: fewer than {args.n_runs} runs on {', '.join(ds)} ({'/'.join(map(str, runs))} runs)")
                notes.append(f"{pc.METHOD_STYLE[m][0]} {'/'.join(map(str, runs))} on {len(ds)}")
        print(a.rank(axis=1, ascending=False).mean().sort_values().round(2).to_string())

        from aeon.visualisation import plot_critical_difference
        fig, _ = plot_critical_difference(a.to_numpy(), [pc.METHOD_STYLE[m][0] for m in methods],
                                          alpha=pc.ALPHA, test="wilcoxon", correction="holm", lower_better=False)
        title = f"Test balanced accuracy, {len(a)} UEA datasets, mean of {args.n_runs} resamples"
        if notes:
            title += f" ({'; '.join(notes)})"
        fig.suptitle(title, y=1.02, fontsize=10)
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"{name}.{ext}", dpi=200, facecolor="white", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
