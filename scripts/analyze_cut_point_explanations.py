#!/usr/bin/env python
"""
Does the cut point of the classifier change the quality of the explanations? Compares two runs of
scripts/run_instance_comparison.sh that differ only in CUT_POINT (same datasets, runs, seeds and
explained test series; different models), e.g. the pilot

    CUT_POINT=1 SKIP="lore lux anchors" OUT=results/local_pilot/cut1 bash scripts/run_instance_comparison.sh
    CUT_POINT=0 SKIP="lore lux anchors" OUT=results/local_pilot/cut0 bash scripts/run_instance_comparison.sh

Per (dataset, run, method): precision (mean over the rules found that another test series
satisfies; average, never pooled), coverage, length, found, and the share of rules with undefined
precision, all on test w.r.t. the predictions of that run's model (analyze_local_comparison.run_points);
then the mean over the runs. A dataset enters the paired comparison only on the runs where both
models are non-empty; runs non-empty under one cut point only are counted separately.

Printed and written to --out_dir:
  models.csv     per dataset: selected formulae, test balanced accuracy, empty runs, at each cut point
  methods.csv    per (method, dataset): the metrics at each cut point
  summary.csv    per method and metric: means over datasets at each cut point, difference,
                 datasets better / worse at --b, two-sided Wilcoxon p
  gaps.csv       per baseline and cut point: ours minus the baseline in coverage and length (does
                 our advantage survive the other model?)

    python scripts/analyze_cut_point_explanations.py [--a results/local_pilot/cut1 --b results/local_pilot/cut0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_local_comparison import pvalue, read_dir, run_points  # noqa: E402

METRICS = {"precision": 1, "coverage": 1, "length": -1, "found": 1, "undefined": -1}   # +1: higher is better


def models(d: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(d.glob("*.done.json")):
        j = json.loads(f.read_text())
        rows.append({"dataset": j["dataset"], "run": int(j["run"]), "empty": j.get("status") == "empty_model",
                     "n_selected": j.get("n_selected", 0),
                     "bacc_test": (j.get("balanced_accuracy") or {}).get("test", np.nan)})
    if not rows:
        raise SystemExit(f"no complete run in {d}")
    return pd.DataFrame(rows)


def metrics(d: Path) -> pd.DataFrame:
    """Per (dataset, run, method) metrics, the undefined-precision share included."""
    x, _ = read_dir(d)
    x = x.assign(family=x.method.str.split("@").str[0],
                 param=pd.to_numeric(x.method.str.split("@").str[1], errors="coerce"),
                 found=x.found.astype(bool))
    out = []
    for run, g in x.groupby("run"):
        p = run_points(g).assign(run=run)
        u = (g[g.found].assign(u=lambda z: z.precision_test.isna())
             .groupby(["dataset", "method"]).u.mean().rename("undefined").reset_index())
        out.append(p.merge(u, on=["dataset", "method"], how="left"))
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, default=Path("results/local_pilot/cut1"), help="reference cut point")
    ap.add_argument("--b", type=Path, default=Path("results/local_pilot/cut0"), help="other cut point")
    ap.add_argument("--out_dir", type=Path, default=Path("results/local_pilot/analysis"))
    args = ap.parse_args()
    A, B = args.a.name, args.b.name
    if A == B:   # labels of the two folders in the output
        A, B = "a", "b"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # models: paired runs, and runs non-empty under one cut point only
    ma, mb = models(args.a), models(args.b)
    m = ma.merge(mb, on=["dataset", "run"], suffixes=(f"_{A}", f"_{B}"))
    both = m[~m[f"empty_{A}"] & ~m[f"empty_{B}"]]
    only = {A: m[~m[f"empty_{A}"] & m[f"empty_{B}"]], B: m[m[f"empty_{A}"] & ~m[f"empty_{B}"]]}
    md = m.groupby("dataset").agg(**{
        f"runs": ("run", "size"), f"empty_{A}": (f"empty_{A}", "sum"), f"empty_{B}": (f"empty_{B}", "sum"),
        f"n_selected_{A}": (f"n_selected_{A}", "median"), f"n_selected_{B}": (f"n_selected_{B}", "median"),
        f"bacc_{A}": (f"bacc_test_{A}", "mean"), f"bacc_{B}": (f"bacc_test_{B}", "mean")})
    md.to_csv(args.out_dir / "models.csv")
    print(f"== models: {len(m)} runs in both folders on {m.dataset.nunique()} datasets; "
          f"non-empty in both {len(both)}; only at {A}: {len(only[A])}, only at {B}: {len(only[B])}")
    print(f"selected formulae median {both[f'n_selected_{A}'].median():.0f} -> {both[f'n_selected_{B}'].median():.0f}, "
          f"mean {both[f'n_selected_{A}'].mean():.0f} -> {both[f'n_selected_{B}'].mean():.0f}")
    if len(only[B]):
        print(f"runs explained only at {B}: " + ", ".join(f"{k} {v}" for k, v in only[B].dataset.value_counts().items()))

    # explanation metrics, on runs non-empty under both
    keep = set(zip(both.dataset, both.run))
    pa, pb = metrics(args.a), metrics(args.b)
    pa = pa[[k in keep for k in zip(pa.dataset, pa.run)]]
    pb = pb[[k in keep for k in zip(pb.dataset, pb.run)]]
    cols = list(METRICS)
    da = pa.groupby(["method", "dataset"])[cols].mean()
    db = pb.groupby(["method", "dataset"])[cols].mean()
    j = da.join(db, lsuffix=f"_{A}", rsuffix=f"_{B}", how="inner").reset_index()
    j.to_csv(args.out_dir / "methods.csv", index=False)

    rows = []
    for meth, g in j.groupby("method", sort=False):
        for k, better in METRICS.items():
            x = g[[f"{k}_{A}", f"{k}_{B}"]].dropna()
            diff = x[f"{k}_{B}"] - x[f"{k}_{A}"]
            rows.append({"method": meth, "metric": k, "datasets": len(x), A: x[f"{k}_{A}"].mean(),
                         B: x[f"{k}_{B}"].mean(), "diff": diff.mean(),
                         f"better_at_{B}": int((better * diff > 0).sum()), f"worse_at_{B}": int((better * diff < 0).sum()),
                         "p": pvalue(x[f"{k}_{B}"], x[f"{k}_{A}"])})
    s = pd.DataFrame(rows)
    s.to_csv(args.out_dir / "summary.csv", index=False)
    print(f"\n== explanations ({B} vs {A}, datasets with a non-empty model under both; "
          f"length and undefined: lower is better)")
    for meth, g in s.groupby("method", sort=False):
        print(f"-- {meth}")
        print(g.drop(columns="method").round(3).to_string(index=False))

    # does our advantage over each baseline survive the other model?
    gaps = []
    for cut, d in ((A, da), (B, db)):
        if "stlrocket" not in d.index.get_level_values(0):
            continue
        ours = d.loc["stlrocket"]
        for base in sorted(set(d.index.get_level_values(0)) - {"stlrocket"}):
            b = d.loc[base].reindex(ours.index)
            for k in ("coverage", "length"):
                diff = (ours[k] - b[k]).dropna()
                gaps.append({"baseline": base, "cut": cut, "metric": k, "datasets": len(diff),
                             "ours": ours.loc[diff.index, k].mean(), "baseline_value": b.loc[diff.index, k].mean(),
                             "ours_minus_baseline": diff.mean(), "ours_better": int(((1 if k == "coverage" else -1) * diff > 0).sum()),
                             "p": pvalue(ours.loc[diff.index, k], b.loc[diff.index, k])})
    g = pd.DataFrame(gaps)
    g.to_csv(args.out_dir / "gaps.csv", index=False)
    if len(g):
        print("\n== ours minus each baseline, at each cut point")
        print(g.round(3).to_string(index=False))
    print(f"\nwrote {args.out_dir}")


if __name__ == "__main__":
    main()
