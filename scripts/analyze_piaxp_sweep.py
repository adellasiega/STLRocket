#!/usr/bin/env python
"""
STLRocket against the probabilistic inflated AXp (PIAXp) along PIAXp's precision-coverage
trade-off, from the runs of `PIAXP_SWEEP=1 bash scripts/run_instance_comparison.sh`
(methods stlrocket and piaxp@<delta>, same models and explained series).

Only test series every method explained are used. Per dataset, each method's test precision
(mean over rules satisfied by at least one other test series), coverage and literals (means over
rules) are taken over all its runs. Written to IN_DIR:
  sweep_points.csv    one row per (dataset, method): delta, precision, coverage, literals, series
  sweep_matched.csv   per dataset, PIAXp's coverage and literals at STLRocket's test precision,
                      interpolated linearly in precision between adjacent deltas. "range" says
                      whether our precision lies inside PIAXp's ("inside"), below its least precise
                      delta ("below": PIAXp at that delta) or above its most precise ("above": at it)
  sweep_curves.png/.pdf  per dataset, precision against coverage: PIAXp's curve over delta, ours

    python scripts/analyze_piaxp_sweep.py [--in_dir results/piaxp_sweep]
"""
import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OURS, PIAXP = "#257de0", "#f47230"


def load(in_dir: str) -> pd.DataFrame:
    files = glob.glob(f"{in_dir}/*.instances.csv.gz")
    if not files:
        raise SystemExit(f"no .instances.csv.gz in {in_dir}")
    d = pd.concat([pd.read_csv(f).assign(dataset=Path(f).name.split("_run")[0],
                                         run=int(Path(f).name.split("_run")[1].split(".")[0]))
                   for f in files], ignore_index=True)
    d = d[(d.split == "test") & (d.method.eq("stlrocket") | d.method.str.startswith("piaxp@"))]
    d["ok"] = (d.status == "ok") & d.found.astype(bool)
    methods = d.method.unique()
    key = ["dataset", "run", "i"]
    ok = d.pivot_table(index=key, columns="method", values="ok", aggfunc="first").reindex(columns=methods)
    common = ok[ok.fillna(False).astype(bool).all(axis=1)].index
    return d.set_index(key).loc[lambda x: x.index.isin(common)].reset_index()


def points(d: pd.DataFrame) -> pd.DataFrame:
    p = d.groupby(["dataset", "method"]).agg(precision=("precision_test", "mean"),
                                             coverage=("coverage_test", "mean"),
                                             literals=("length", "mean"),
                                             series=("i", "size"), runs=("run", "nunique")).reset_index()
    p["delta"] = p.method.map(lambda m: float(m.split("@")[1]) if m.startswith("piaxp@") else np.nan)
    return p


def matched(p: pd.DataFrame) -> pd.DataFrame:
    out = []
    for ds, g in p.groupby("dataset"):
        ours = g[g.method == "stlrocket"].iloc[0]
        c = g[g.method != "stlrocket"].sort_values("precision")
        x, target = c.precision.to_numpy(), ours.precision
        where = "below" if target < x[0] else "above" if target > x[-1] else "inside"
        out.append({"dataset": ds, "runs": ours.runs, "series": ours.series,
                    "precision": target, "coverage_ours": ours.coverage, "literals_ours": ours.literals,
                    "coverage_piaxp": np.interp(target, x, c.coverage), "literals_piaxp": np.interp(target, x, c.literals),
                    "delta_piaxp": np.interp(target, x, c.delta), "range": where})
    return pd.DataFrame(out)


def plot(p: pd.DataFrame, path: Path) -> None:
    datasets = sorted(p.dataset.unique())
    n_col = min(6, len(datasets))
    n_row = int(np.ceil(len(datasets) / n_col))
    fig, axes = plt.subplots(n_row, n_col, figsize=(2.6 * n_col, 2.4 * n_row), squeeze=False)
    for ax, ds in zip(axes.flat, datasets):
        g = p[p.dataset == ds]
        c = g[g.method != "stlrocket"].sort_values("delta")
        o = g[g.method == "stlrocket"].iloc[0]
        ax.plot(c.coverage, c.precision, color=PIAXP, lw=2, marker="o", ms=4, label="PIAXp")
        for r, ha, dx in ((c.iloc[0], "right", -6), (c.iloc[-1], "left", 6)):   # loosest, strictest delta
            ax.annotate(f"δ={r.delta:g}", (r.coverage, r.precision), textcoords="offset points",
                        xytext=(dx, -3), ha=ha, va="top", fontsize=7, color="0.35")
        ax.plot(o.coverage, o.precision, color=OURS, marker="*", ms=12, ls="none", mec="white", mew=1,
                label="STLRocket", zorder=5)
        ax.set_title(f"{ds} ({o.runs} runs)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(color="0.92", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes.flat[len(datasets):]:
        ax.axis("off")
    fig.supxlabel("test coverage (mean over rules)", fontsize=9)
    fig.supylabel("test precision (mean over rules)", fontsize=9)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / (2.4 * n_row)))
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--in_dir", default="results/piaxp_sweep")
    args = a.parse_args()
    d = load(args.in_dir)
    p = points(d)
    m = matched(p)
    out = Path(args.in_dir)
    p.to_csv(out / "sweep_points.csv", index=False)
    m.to_csv(out / "sweep_matched.csv", index=False)
    plot(p, out / "sweep_curves")
    pd.set_option("display.width", 200)
    print(p.pivot_table(index="method", values=["precision", "coverage", "literals"]).round(3)
          .rename_axis("mean over datasets"))
    print("\nPIAXp at STLRocket's test precision:")
    print(m.round(3).to_string(index=False))
    print(f"\nmean over datasets: coverage {m.coverage_ours.mean():.3f} (ours) vs {m.coverage_piaxp.mean():.3f}, "
          f"literals {m.literals_ours.mean():.2f} vs {m.literals_piaxp.mean():.2f}; our precision inside "
          f"PIAXp's range on {(m.range == 'inside').sum()}/{len(m)} datasets")
    print(f"written to {out}/sweep_points.csv, sweep_matched.csv, sweep_curves.png/.pdf")


if __name__ == "__main__":
    main()
