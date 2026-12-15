#!/usr/bin/env python
"""
Local-explanation experiment: STLRocket's instance rules against the other explainers of the same
classifier, from the two arrays of scripts/run_instance_comparison.sh, on the same models and the
same test series of each run:
  --sweep_dir  (PR_SWEEP=1)  stlrocket@<alpha>, piaxp@<delta>, anchors@<tau>, lux@<depth>
  --fixed_dir  (default)     stlrocket, axp, iaxp, lore            (optional)
Further folders with the same models (e.g. a LUX-only array) can be given with --extra_dir.

Every metric is on the test set w.r.t. the model's predictions (rule_metrics: the explained series
is left out). Per (dataset, method): per run, precision = mean over the rules found that at least
one other test series satisfies (average precision, never pooled; undefined otherwise), coverage
and length = means over the rules found, found = share of attempted series with a rule; then the
mean over the runs. Datasets with an empty model in every run have no rows.

Matched precision (the headline). For each swept baseline B (PIAXp over delta, Anchors over tau,
LUX over depth), per dataset, on the test series that ours (--ref) and every variant of B attempted:
B's coverage and length at ours' test precision, interpolated linearly in precision between the
variants (sorted by precision); "range" says whether ours' precision lies inside B's range,
"below" (B at its least precise variant) or "above" (B at its most precise one). A dataset enters
the pair only if every variant of B found a rule for at least --min_found of the series.

Defaults. Every method at its default (--defaults): one point per method, each on the test series
it was run on, and ours on the same series as it (paired; a dataset enters only if the method
found a rule for at least --min_found of them), with the share of rules whose
precision is undefined; and, as a robustness check, the same on the series where both its rule
and ours have a defined precision.

Written to --out_dir:
  points.csv            per (dataset, method): precision, coverage, length, found, series, runs
  matched.csv           per (dataset, baseline): ours and B at ours' precision, range
  matched_summary.csv   per baseline: datasets, mean coverage / length of ours and B, wins, Wilcoxon p
  defaults.csv          per (dataset, method): the method and ours on its series, undefined share
  defaults_summary.csv  per method (and subset all / defined): means over datasets, wins, Wilcoxon p
  matched.tex, defaults.tex   table bodies (booktabs rows) for the paper

    python scripts/analyze_local_comparison.py [--sweep_dir results/local_v3/sweep]
        [--fixed_dir results/local_v3/fixed] [--out_dir results/local_v3/analysis]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_pr_sweep import at_precision, points as _points  # noqa: E402

SWEPT = {"piaxp": "PIAXp", "anchors": "Anchors", "lux": "LUX"}
NAMES = {"stlrocket": "STLRocket", "axp": "AXp", "iaxp": "Inflated AXp", "lore": "LORE", **SWEPT}
DEFAULTS = ["piaxp@0.95", "anchors@0.95", "lux@inf", "iaxp", "axp", "lore"]


def run_points(x: pd.DataFrame) -> pd.DataFrame:
    """plot_pr_sweep.points, keeping the methods without a parameter (its groupby drops NaN keys)."""
    p = _points(x.assign(param=x.param.fillna(-1.0)))
    p.loc[p.param == -1.0, "param"] = np.nan
    return p


def read_dir(d: Path) -> tuple[pd.DataFrame, dict]:
    """Test rows of every complete run in d (status 'skipped': not attempted, dropped) and the
    model of each run (n_selected, test balanced accuracy) from its .done.json."""
    rows, models = [], {}
    for f in sorted(d.glob("*.done.json")):
        done = json.loads(f.read_text())
        key = (done["dataset"], int(done["run"]))
        if done.get("status") == "empty_model":
            continue
        models[key] = (done["n_selected"], round(done["balanced_accuracy"]["test"], 9))
        inst = Path(str(f).replace(".done.json", ".instances.csv.gz"))
        if inst.exists():
            rows.append(pd.read_csv(inst).assign(dataset=key[0], run=key[1]))
    if not rows:
        raise SystemExit(f"no complete run in {d}")
    x = pd.concat(rows, ignore_index=True)
    return x[(x.split == "test") & (x.status != "skipped")], models


def load(dirs: list[Path]) -> pd.DataFrame:
    """Rows of all dirs, on (dataset, run) pairs complete in the first dir. A run whose model
    differs between dirs is an error (same seed, so it cannot happen unless the code changed).
    A method present in several dirs for the same run (ours runs in every array) is kept from the
    first of them."""
    data, models = zip(*(read_dir(d) for d in dirs))
    for d, m in zip(dirs[1:], models[1:]):
        bad = [k for k in m if k in models[0] and m[k] != models[0][k]]
        if bad:
            raise SystemExit(f"{d}: models differ from {dirs[0]} on {bad[:5]}")
    x = pd.concat([x.assign(_dir=k) for k, x in enumerate(data)], ignore_index=True)
    first_dir = x.groupby(["dataset", "run", "method"])._dir.transform("min")
    x = x[x._dir == first_dir].drop(columns="_dir")
    first = set(models[0])
    x = x[[k in first for k in zip(x.dataset, x.run)]].copy()
    x["family"] = x.method.str.split("@").str[0]
    x["param"] = pd.to_numeric(x.method.str.split("@").str[1], errors="coerce")
    x["found"] = x.found.astype(bool)
    return x


def common_series(x: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Rows of methods on the (dataset, run, i) that every one of them attempted."""
    x = x[x.method.isin(methods)]
    n = x.groupby(["dataset", "run", "i"]).method.transform("nunique")
    return x[n == len(methods)]


def pvalue(a, b) -> float:
    diff = (np.asarray(a, float) - np.asarray(b, float))
    diff = diff[~np.isnan(diff)]
    return float(wilcoxon(diff).pvalue) if len(diff) > 1 and np.abs(diff).sum() > 0 else np.nan


def matched(x: pd.DataFrame, ref: str, min_found: float) -> tuple[pd.DataFrame, list]:
    out, excluded = [], []
    for fam in SWEPT:
        variants = sorted(m for m in x.loc[x.family == fam, "method"].unique() if "@" in m)
        if not variants:
            continue
        p = run_points(common_series(x, [ref, *variants]))
        for ds, g in p.groupby("dataset"):
            ours, b = g[g.method == ref], g[g.method.isin(variants)]
            why = ("ours: no rule with defined precision" if ours.empty or ours.precision.isna().all()
                   else f"some variant found < {min_found:g} (min {b.found.min():.2f})" if (b.found < min_found).any()
                   else "some variant: no rule with defined precision" if b.precision.isna().any() else None)
            if why:
                excluded.append((fam, ds, why))
                continue
            o = ours.iloc[0]
            b = b.sort_values("precision")
            q = at_precision(b, o.precision)
            where = "inside" if q else "below" if o.precision < b.precision.iloc[0] else "above"
            if q is None:   # clamp: B at its nearest variant (the one closest to ours' precision)
                e = b.iloc[0] if where == "below" else b.iloc[-1]
                q = {"coverage": e.coverage, "length": e.length}
            out.append({"baseline": fam, "dataset": ds, "series": int(o.n), "precision": o.precision,
                        "coverage_ours": o.coverage, "length_ours": o.length,
                        "coverage_b": q["coverage"], "length_b": q["length"], "range": where,
                        "b_precision_min": b.precision.iloc[0], "b_precision_max": b.precision.iloc[-1]})
    return pd.DataFrame(out), excluded


def matched_summary(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fam, g in m.groupby("baseline", sort=False):
        rows.append({"baseline": fam, "datasets": len(g), "inside": int((g.range == "inside").sum()),
                     "precision": g.precision.mean(),
                     "coverage_ours": g.coverage_ours.mean(), "coverage_b": g.coverage_b.mean(),
                     "coverage_wins": int((g.coverage_ours > g.coverage_b).sum()),
                     "coverage_p": pvalue(g.coverage_ours, g.coverage_b),
                     "length_ours": g.length_ours.mean(), "length_b": g.length_b.mean(),
                     "length_wins": int((g.length_ours < g.length_b).sum()),
                     "length_p": pvalue(g.length_ours, g.length_b)})
    return pd.DataFrame(rows)


def defaults(x: pd.DataFrame, ref: str, methods: list[str], subset: str, min_found: float) -> pd.DataFrame:
    """Per (dataset, method): the method and ours on the series both attempted. subset 'defined':
    only the series where both found a rule whose test precision is defined (per pair: AXp's rules
    are mostly undefined, so a subset common to every method would be tiny)."""
    out = []
    for meth in methods:
        y = common_series(x, [ref, meth])
        if subset == "defined":
            y = y[y.assign(ok=y.found & y.precision_test.notna()).groupby(["dataset", "run", "i"]).ok.transform("all")]
        if y.empty:
            continue
        p = run_points(y)
        und = (y[y.found].assign(u=lambda z: z.precision_test.isna())
               .groupby(["dataset", "method"]).u.mean().rename("undefined").reset_index())
        p = p.merge(und, on=["dataset", "method"], how="left")
        for ds, g in p.groupby("dataset"):
            o, b = g[g.method == ref], g[g.method == meth]
            if o.empty or b.empty:
                continue
            o, b = o.iloc[0], b.iloc[0]
            if b.found < min_found:   # e.g. Anchors timing out on a large model
                continue
            out.append({"subset": subset, "method": meth, "dataset": ds, "series": int(b.n),
                        **{f"{k}_ours": o[k] for k in ("precision", "coverage", "length", "found", "undefined")},
                        **{f"{k}_b": b[k] for k in ("precision", "coverage", "length", "found", "undefined")}})
    return pd.DataFrame(out)


def defaults_summary(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (subset, meth), g in d.groupby(["subset", "method"], sort=False):
        r = {"subset": subset, "method": meth, "datasets": len(g)}
        for k, better in (("precision", 1), ("coverage", 1), ("length", -1), ("found", 1), ("undefined", -1)):
            r[f"{k}_ours"], r[f"{k}_b"] = g[f"{k}_ours"].mean(), g[f"{k}_b"].mean()
            if k in ("precision", "coverage", "length"):
                both = g[[f"{k}_ours", f"{k}_b"]].dropna()
                r[f"{k}_n"] = len(both)
                r[f"{k}_wins"] = int((better * (both[f"{k}_ours"] - both[f"{k}_b"]) > 0).sum())
                r[f"{k}_p"] = pvalue(both[f"{k}_ours"], both[f"{k}_b"])
        rows.append(r)
    return pd.DataFrame(rows)


def name(meth: str) -> str:
    fam, _, par = meth.partition("@")
    sym = {"piaxp": r"\delta", "anchors": r"\tau", "lux": "d", "stlrocket": r"\alpha"}.get(fam)
    par = r"\infty" if par == "inf" else par
    return NAMES.get(fam, fam) + (f" (${sym}={par}$)" if par else "")


def write_tex(ms: pd.DataFrame, ds: pd.DataFrame, out: Path) -> None:
    def p(v):
        return "--" if pd.isna(v) else ("$<10^{-3}$" if v < 1e-3 else f"{v:.3f}")
    lines = [f"{NAMES[r.baseline]} & {r.datasets} & {r.precision:.3f} & {r.coverage_ours:.2f} & "
             f"{r.coverage_b:.2f} & {r.coverage_wins}/{r.datasets} & {p(r.coverage_p)} & {r.length_ours:.1f} & "
             f"{r.length_b:.1f} & {r.length_wins}/{r.datasets} & {p(r.length_p)} \\\\" for r in ms.itertuples()]
    (out / "matched.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for subset, g in ds.groupby("subset", sort=False):
        lines.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{{'every test series' if subset == 'all' else 'defined precision'}}}}} \\\\")
        for r in g.itertuples():
            lines.append(f"{name(r.method)} & {r.datasets} & {r.precision_ours:.3f} / {r.precision_b:.3f} & "
                         f"{r.coverage_ours:.2f} / {r.coverage_b:.2f} & {r.length_ours:.1f} / {r.length_b:.1f} & "
                         f"{r.found_b:.2f} & {r.undefined_ours:.2f} / {r.undefined_b:.2f} & "
                         f"{p(r.coverage_p)} & {p(r.length_p)} \\\\")
    (out / "defaults.tex").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep_dir", type=Path, default=Path("results/local_v3/sweep"))
    ap.add_argument("--fixed_dir", type=Path, default=Path("results/local_v3/fixed"))
    ap.add_argument("--extra_dir", type=Path, nargs="*", default=[])
    ap.add_argument("--out_dir", type=Path, default=Path("results/local_v3/analysis"))
    ap.add_argument("--ref", default="stlrocket@0.95", help="ours' variant whose precision is matched")
    ap.add_argument("--defaults", nargs="+", default=DEFAULTS)
    ap.add_argument("--min_found", type=float, default=0.5)
    args = ap.parse_args()

    dirs = [args.sweep_dir] + [d for d in (args.fixed_dir, *args.extra_dir) if d.exists()]
    if not args.fixed_dir.exists():
        print(f"{args.fixed_dir} not found: no AXp, IAXp, LORE")
    x = load(dirs)
    if args.ref not in set(x.method):
        raise SystemExit(f"{args.ref} not in the results ({sorted(x.method.unique())})")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_points(x).to_csv(args.out_dir / "points.csv", index=False)

    m, excluded = matched(x, args.ref, args.min_found)
    ms = matched_summary(m)
    m.to_csv(args.out_dir / "matched.csv", index=False)
    ms.to_csv(args.out_dir / "matched_summary.csv", index=False)
    print(f"== matched precision ({args.ref}; min found {args.min_found:g})")
    print(ms.round(3).to_string(index=False))
    for fam, ds, why in excluded:
        print(f"  excluded {fam}: {ds} ({why})")

    present = [d for d in args.defaults if d in set(x.method)]
    missing = sorted(set(args.defaults) - set(present))
    if missing:
        print(f"defaults not in the results: {', '.join(missing)}")
    d = pd.concat([defaults(x, args.ref, present, s, args.min_found) for s in ("all", "defined")],
                  ignore_index=True)
    dsum = defaults_summary(d)
    d.to_csv(args.out_dir / "defaults.csv", index=False)
    dsum.to_csv(args.out_dir / "defaults_summary.csv", index=False)
    cols = ["subset", "method", "datasets", "precision_ours", "precision_b", "coverage_ours", "coverage_b",
            "coverage_p", "length_ours", "length_b", "length_p", "found_b", "undefined_ours", "undefined_b"]
    print("== defaults (each method vs ours on the series it was run on)")
    print(dsum[cols].round(3).to_string(index=False))
    write_tex(ms, dsum, args.out_dir)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
