#!/usr/bin/env python
"""
Are explanations that satisfy semantic fidelity more precise on the test set?

Semantic fidelity (paper, Problem Statement): every series that satisfies the rule agrees with the
explained series on each of the rule's formulae. A rule bounds each of its formulae to an interval
of the scaled feature x_j (whose sign is the satisfaction of phi_j), and it is faithful iff no
interval contains 0 in its interior (lo < 0 < hi). Ours is faithful by construction; the baselines
(PIAXp, Anchors, LUX, LORE) are not, and all of them threshold the same features x_j.

Data: the explanations found on the test series in results/local_v3 (sweep, sweep_lux, fixed), on the
runs and series of scripts/plot_pr_sweep.py, by default only on the datasets of its averaged figure
(--min_found). Rules without a formula (an empty rule) and explanations with no defined test
precision (satisfied by no other test series) are left out.

The comparison is within (dataset, method setting), so that datasets and parameters cannot explain
a difference:
  paired     mean test precision of faithful minus unfaithful rules per group with at least
             --min_rules of each; per method: median difference, wins of the faithful rules, and a
             two-sided Wilcoxon signed-rank test over the groups; the same within rule length
             1, 2 and 3+ literals.
  regression precision on the unfaithful indicator, length and log test coverage, with a fixed
             effect per group (OLS on group-demeaned variables); 95% interval of the indicator's
             coefficient by bootstrap over datasets.
  dose       mean precision by share of unfaithful formulae in the rule (0, <= 0.5, > 0.5), as
             deviations from the group mean.
Writes the per-group differences to --out (CSV). Read-only otherwise.

    python scripts/analyze_semantic_fidelity.py [--min_found 0.5] [--min_rules 5]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_ijcai_tables as tabs  # noqa: E402

FAMILIES = ["stlrocket", "piaxp", "anchors", "lux", "lore"]
LABEL = {"stlrocket": "STLRocket", "piaxp": "PIAXp", "anchors": "Anchors", "lux": "LUX", "lore": "LORE"}
ANCHOR_TERM = re.compile(r"^\s*x(\d+)\s*(<=|>=|<|>)\s*(-?[\d.]+(?:e-?\d+)?)\s*$")


def intervals(rule: str) -> dict | None:
    """Formula index -> (lo, hi), the interval of x_j the rule allows; None if not parseable.
    JSON literals (j, e, s): e = 1 is x_j > s, e = -1 is -x_j > s, i.e. x_j < -s. Anchors:
    'x<j> > a & x<k> <= b'."""
    lo, hi = {}, {}
    if rule.startswith("["):
        for j, e, s in json.loads(rule):
            if e == 1:
                lo[j] = max(lo.get(j, -np.inf), s)
            else:
                hi[j] = min(hi.get(j, np.inf), -s)
    else:
        for term in rule.split("&"):
            m = ANCHOR_TERM.match(term)
            if m is None:
                return None
            j, op, v = int(m.group(1)), m.group(2), float(m.group(3))
            if op in (">", ">="):
                lo[j] = max(lo.get(j, -np.inf), v)
            else:
                hi[j] = min(hi.get(j, np.inf), v)
    return {j: (lo.get(j, -np.inf), hi.get(j, np.inf)) for j in set(lo) | set(hi)}


def fidelity(rules: pd.Series) -> pd.DataFrame:
    """Per rule: number of formulae, share of them whose interval contains 0, unfaithful flag."""
    out = []
    for r in rules:
        iv = intervals(r)
        if iv is None:
            out.append((np.nan, np.nan, np.nan))
        elif not iv:
            out.append((0, np.nan, np.nan))
        else:
            bad = [lo < 0 < hi for lo, hi in iv.values()]
            out.append((len(iv), float(np.mean(bad)), float(any(bad))))
    return pd.DataFrame(out, columns=["n_formulae", "bad_share", "unfaithful"], index=rules.index)


def paired(x: pd.DataFrame, min_rules: int) -> pd.DataFrame:
    """Per (dataset, method) with at least min_rules faithful and unfaithful rules: their mean
    precisions and the difference faithful - unfaithful."""
    g = x.groupby(["family", "dataset", "method", "unfaithful"]).precision_test.agg(["mean", "size"]).unstack()
    g = g.reindex(columns=pd.MultiIndex.from_product([["mean", "size"], [0.0, 1.0]]))
    g[[("size", 0.0), ("size", 1.0)]] = g[[("size", 0.0), ("size", 1.0)]].fillna(0)
    g = g[(g[("size", 0.0)] >= min_rules) & (g[("size", 1.0)] >= min_rules)]
    return pd.DataFrame({"prec_faithful": g[("mean", 0.0)], "prec_unfaithful": g[("mean", 1.0)],
                         "n_faithful": g[("size", 0.0)], "n_unfaithful": g[("size", 1.0)],
                         "diff": g[("mean", 0.0)] - g[("mean", 1.0)]}).reset_index()


def summarize(p: pd.DataFrame) -> dict:
    if p.empty:
        return dict(groups=0, median_diff=np.nan, wins=np.nan, p=np.nan)
    pv = wilcoxon(p["diff"]).pvalue if len(p) >= 6 and (p["diff"] != 0).any() else np.nan
    return dict(groups=len(p), median_diff=p["diff"].median(), wins=int((p["diff"] > 0).sum()), p=pv)


def fe_ols(x: pd.DataFrame) -> float:
    """Coefficient of 'unfaithful' in precision ~ unfaithful + length + log coverage, with a fixed
    effect per (dataset, method): OLS on variables demeaned within groups."""
    cols = ["precision_test", "unfaithful", "length", "logcov"]
    x = x.dropna(subset=cols)
    z = x[cols] - x.groupby(["dataset", "method"])[cols].transform("mean")
    X = z[["unfaithful", "length", "logcov"]].to_numpy()
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return np.nan
    return float(np.linalg.lstsq(X, z.precision_test.to_numpy(), rcond=None)[0][0])


def regression(x: pd.DataFrame, n_boot: int, seed: int) -> tuple[float, float, float]:
    coef = fe_ols(x)
    rng = np.random.default_rng(seed)
    ds = x.dataset.unique()
    by = {d: g for d, g in x.groupby("dataset")}
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(ds, len(ds))
        b = pd.concat([by[d].assign(dataset=f"{d}#{k}") for k, d in enumerate(pick)])
        boot.append(fe_ols(b))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return coef, lo, hi


def holm_adjust(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj, running = np.empty_like(p), 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(running, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep_dirs", type=Path, nargs="+",
                    default=[Path("results/local_v3/sweep"), Path("results/local_v3/sweep_lux")])
    ap.add_argument("--fixed_dir", type=Path, default=Path("results/local_v3/fixed"))
    ap.add_argument("--override", type=Path, nargs="*", default=[],
                    help="reruns replacing runs of --sweep_dirs (e.g. results/local_v3/sweep_t900)")
    ap.add_argument("--fixed_override", type=Path, nargs="*", default=[],
                    help="reruns replacing runs of --fixed_dir (e.g. results/local_v3/fixed_t900)")
    ap.add_argument("--min_found", type=float, default=0.5,
                    help="datasets of the averaged sweep figure (0: every dataset)")
    ap.add_argument("--min_rules", type=int, default=5, help="faithful and unfaithful rules per group")
    ap.add_argument("--n_boot", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("results/local_v3/analysis/semantic_fidelity.csv"))
    args = ap.parse_args()

    d, datasets = tabs.load_explanations(args.sweep_dirs, args.fixed_dir, args.min_found,
                                         args.override, args.fixed_override)
    if args.min_found <= 0:     # load_explanations keeps datasets with found >= 0: all of them
        print(f"all {len(datasets)} datasets")
    x = d[d.found & d.rule.notna() & d.family.isin(FAMILIES)].copy()
    x = x.join(fidelity(x.rule))
    n_all = x.groupby("family").size()
    unparsed = x.n_formulae.isna().groupby(x.family).mean()
    empty = (x.n_formulae == 0).groupby(x.family).mean()
    rate = x[x.n_formulae > 0].groupby(["family", "dataset", "method"]).unfaithful.mean() \
        .groupby("family").mean()
    x = x[(x.n_formulae > 0) & x.precision_test.notna()]
    x["logcov"] = np.log(x.coverage_test.clip(lower=1e-3))
    x["lenbin"] = np.where(x.length >= 3, "3+", x.length.astype(int).astype(str))

    print("\nRules: share unparsed, empty (no formula), and unfaithful (mean over dataset x setting)")
    print(pd.DataFrame({"rules": n_all, "unparsed": unparsed, "empty": empty, "unfaithful": rate})
          .reindex(FAMILIES).round(3).to_string())

    rows, groups = [], []
    for fam in FAMILIES[1:]:
        xf = x[x.family == fam]
        pooled = xf.groupby("unfaithful").precision_test.mean()
        p = paired(xf, args.min_rules)
        groups.append(p)
        s = summarize(p)
        coef, lo, hi = regression(xf, args.n_boot, 0)
        by_len = {b: summarize(paired(xf[xf.lenbin == b], args.min_rules)) for b in ("1", "2", "3+")}
        rows.append(dict(method=LABEL[fam], pooled_faithful=pooled.get(0.0), pooled_unfaithful=pooled.get(1.0),
                         **s, coef=coef, ci_lo=lo, ci_hi=hi,
                         **{f"len{b}": f"{v['median_diff']:+.3f} ({v['wins']}/{v['groups']})"
                            if v["groups"] else "--" for b, v in by_len.items()}))
    res = pd.DataFrame(rows).set_index("method")
    print("\nTest precision, faithful vs unfaithful rules (diff = faithful - unfaithful, within dataset x setting)")
    print(res[["pooled_faithful", "pooled_unfaithful", "groups", "median_diff", "wins", "p"]].round(4).to_string())
    print("\nFixed-effects regression, coefficient of unfaithful (controls: length, log coverage), 95% bootstrap CI")
    print(res[["coef", "ci_lo", "ci_hi"]].round(4).to_string())
    print("\nWithin rule length (median diff, faithful wins / groups)")
    print(res[["len1", "len2", "len3+"]].to_string())

    # across methods: one difference per (family, dataset), mean over settings; one-sided, Holm
    g = pd.concat(groups)
    per_ds = g.groupby(["family", "dataset"])["diff"].mean().reset_index()
    ps = []
    for fam in FAMILIES[1:]:
        v = per_ds[per_ds.family == fam]["diff"]
        ps.append(wilcoxon(v, alternative="greater").pvalue if len(v) >= 6 else np.nan)
    ps = np.array(ps)
    ok = ~np.isnan(ps)
    holm = np.full_like(ps, np.nan)
    holm[ok] = holm_adjust(ps[ok])
    print("\nPer dataset (mean over settings), one-sided Wilcoxon faithful > unfaithful, Holm-adjusted")
    print(pd.DataFrame({"datasets": per_ds.groupby("family").size().reindex(FAMILIES[1:]).values,
                        "mean_diff": per_ds.groupby("family")["diff"].mean().reindex(FAMILIES[1:]).values,
                        "p": ps, "p_holm": holm}, index=[LABEL[f] for f in FAMILIES[1:]]).round(4).to_string())

    # dose-response: deviation from the group mean by share of unfaithful formulae
    x["dose"] = pd.cut(x.bad_share, [-0.01, 0, 0.5, 1], labels=["0", "<=0.5", ">0.5"])
    x["dev"] = x.precision_test - x.groupby(["dataset", "method"]).precision_test.transform("mean")
    dose = x[x.family != "stlrocket"].groupby(["family", "dose"], observed=True).dev.agg(["mean", "size"]).unstack()
    print("\nPrecision minus group mean, by share of unfaithful formulae in the rule")
    print(dose.rename(index=LABEL).round(3).to_string())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    g.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
