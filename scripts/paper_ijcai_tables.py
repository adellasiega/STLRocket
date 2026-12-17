#!/usr/bin/env python
"""
Tables of the IJCAI paper (paper-ijcai/tables):

  time_accuracy.tex       accuracy experiment (scripts/run_resample_comparison.sh, ROGE from
                          scripts/run_roge_comparison.sh): time of each pipeline from the series to
                          the test predictions (STLRocket: features of both splits, training with
                          model selection, prediction; aeon methods and the STL learners: fit and
                          predict), mean over the resamples of a dataset, then median over
                          datasets, and the median ratio to STLRocket. Datasets: those
                          where every method has at least one run (the critical difference diagram
                          of scripts/plot_cd_resamples.py).
  time_explanations.tex   explanation experiment (results/local_v3): wall-clock seconds per
                          explained test series on the run's 4-core node, i.e. the time to explain
                          the run's test series divided by their number, mean over runs, then
                          median over datasets. Ours, LORE, LUX and Anchors use the
                          node's 4 processes; PIAXp runs in one (sum of its times per series; its
                          samples are drawn once per run, outside this time).
  beta_share.tex          share (%) of the explanations found with margin share beta > 0
                          (rule_analysis.margin_share; nan, for an empty rule or a tied top logit,
                          left out), mean over runs then datasets.

Times are in scientific notation. The explanation tables use the datasets and series of
scripts/plot_pr_sweep.py (every variant of the sweep explains at least --min_found of the series);
a swept method (ours over alpha, PIAXp over delta, Anchors over tau, LUX over d) gets one row:
each statistic is computed for every value of its parameter, then the median over the values.
LORE runs once with its defaults.

    python scripts/paper_ijcai_tables.py [--out_dir paper-ijcai/tables]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_pr_sweep as pr  # noqa: E402

ACC_METHODS = {"stlrocket": "STLRocket", "multirockethydra": "MultiRocket-Hydra", "rocket": "ROCKET",
               "quant": "QUANT", "rdst": "RDST", "catch22": "catch22", "bombara": "Bombara and Belta",
               "roge": "ROGE", "tlinet": "TLINet"}
# explanation methods: family -> (label, parameter in math); fixed-array methods have none
EXPL = {"stlrocket": ("STLRocket", r"\alpha"), "piaxp": ("PIAXp", r"\delta"), "anchors": ("Anchors", r"\tau"),
        "lux": ("LUX", "d"), "lore": ("LORE", None)}
FIXED = ("lore",)
SEQUENTIAL = ("piaxp",)       # explains in one process: run time = sum over series


def fmt_s(x: float) -> str:
    """Seconds in scientific notation, two significant digits: $3.6 \\times 10^{1}$."""
    if pd.isna(x):
        return "--"
    mant, exp = f"{x:.1e}".split("e")
    return f"${mant} \\times 10^{{{int(exp)}}}$"


def table(caption: str, label: str, cols: str, header: str, rows: list[str]) -> str:
    return "\n".join([r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
                      rf"\begin{{tabular}}{{{cols}}}",
                      r"\toprule", header, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
                      rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]) + "\n"


# --------------------------------------------------------------------------- accuracy

def time_accuracy(res_dir: Path) -> str:
    rows = [json.loads(f.read_text()) for m in ACC_METHODS for f in sorted(res_dir.glob(f"*/run*/{m}.json"))]
    df = pd.DataFrame(rows)
    df["total_s"] = df.get("features_s", 0).fillna(0) + df.fit_s + df.predict_s.fillna(0)
    t = df.groupby(["dataset", "method"]).total_s.mean().unstack()[list(ACC_METHODS)].dropna()
    ratio = t.div(t["stlrocket"], axis=0)
    print(f"time_accuracy: {len(t)} datasets")
    print(pd.DataFrame({"median": t.median(), "mean": t.mean(), "max": t.max(),
                        "ratio": ratio.median()}).round(1).to_string())
    lines = [f"{ACC_METHODS[m]} & {fmt_s(t[m].median())} & "
             f"{ratio[m].median():.2g} \\\\" for m in sorted(ACC_METHODS, key=lambda m: t[m].median())]
    cap = (r"Time in seconds of each classifier, from the series to the predictions on the test set "
           r"(for STLRocket: formula features of both splits, training with the choice of $\lambda$, and "
           r"prediction): mean over the resamples of a dataset, then median over the "
           f"{len(t)} datasets of Figure~\\ref{{fig:critical_diagram}}, and median over the datasets of the "
           r"ratio to the time of STLRocket. Every method runs on $4$ CPU cores, except ROGE on "
           r"PhonemeSpectra ($16$ cores) and TLINet on FaceDetection, MotorImagery and PhonemeSpectra (one GPU).")
    return table(cap, "tab:time_accuracy", "lrr", r"Method & Time (s) & Ratio \\", lines)


# --------------------------------------------------------------------------- explanations

def load_explanations(sweep_dirs: list[Path], fixed_dir: Path, min_found: float,
                      override: list[Path] = (), fixed_override: list[Path] = ()):
    """Sweep rows (plot_pr_sweep.load) plus the fixed-array methods on the same series, and the
    datasets of the averaged figure. override, fixed_override: reruns replacing the runs of the
    sweep and fixed arrays (plot_pr_sweep.merge_sources)."""
    d = pr.load(sweep_dirs, list(pr.METHODS), override)
    f = pr.load_points(fixed_dir, d, fixed_override, methods=FIXED)
    d = pd.concat([d, f], ignore_index=True)
    p = pr.points(d[d.family.isin(pr.METHODS)])
    n_variants = p.method.nunique()
    ok = p[p.found >= min_found].groupby("dataset").method.nunique()
    datasets = sorted(ok[ok == n_variants].index)
    print(f"explanations: {len(datasets)} datasets")
    return d[d.dataset.isin(datasets)], datasets


def run_times(dirs: list[Path]) -> pd.DataFrame:
    """Batch wall-clock seconds of the test split per (dataset, run, method) from the .done.json of
    the explainers run in parallel (LORE, LUX, Anchors); the last directory listed wins on ties."""
    rows = []
    for dd in dirs:
        for f in sorted(dd.glob("*.done.json")):
            ds, run = f.name.split("_run")[0], int(f.name.split("_run")[1].split(".")[0])
            for k, v in json.loads(f.read_text()).get("times_s", {}).items():
                if k.endswith("_test_s"):
                    rows.append(dict(dataset=ds, run=run, method=k[: -len("_test_s")], wall=v))
    return pd.DataFrame(rows).drop_duplicates(["dataset", "run", "method"], keep="last")


def per_series_time(d: pd.DataFrame, walls: pd.DataFrame) -> pd.DataFrame:
    """Wall-clock seconds per explained test series, per (dataset, family, param, method, run)."""
    g = d.groupby(["dataset", "family", "param", "method", "run"])
    t = g.time_s.sum().rename("sum").to_frame().join(g.size().rename("n")).reset_index()
    t = t.merge(walls, on=["dataset", "run", "method"], how="left")
    # ours: every row holds the batch time / n, so the sum is the batch time; sequential methods: the
    # sum; LORE, LUX, Anchors: their batch time
    batch = ~t.family.isin(("stlrocket",) + SEQUENTIAL)
    missing = batch & t.wall.isna()
    if missing.any():
        print(f"  {missing.sum()} runs without a batch time, left out:",
              t[missing].groupby("method").size().to_dict())
    t["wall"] = np.where(batch, t.wall, t["sum"])
    t = t[t.wall.notna()]
    t["per_series"] = t.wall / t.n
    return t.groupby(["dataset", "family", "param", "method"]).per_series.mean().reset_index()


def label(fam: str, param: float | None = None) -> str:
    name, sym = EXPL[fam]
    return name if sym is None or param is None else f"{name}, ${sym} = {pr.fmt(param)}$"


def ends(fam: str, values: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """(row label, rows) for the lowest and highest parameter of fam, or its single setting."""
    v = values[values.family == fam]
    if EXPL[fam][1] is None:
        return [(label(fam), v)]
    ps = sorted(v.param.unique())
    return [(label(fam, p), v[v.param == p]) for p in (ps[0], ps[-1])]


def sweep_median(v: pd.DataFrame, col: str, stats: dict) -> pd.DataFrame:
    """Per family: each statistic of stats over the datasets, computed for every parameter value of
    the family, then the median over its parameter values (a single value for LORE)."""
    per = v.groupby(["family", "param"])[col].agg(**stats)
    return per.groupby(level="family").median()


def time_explanations(d: pd.DataFrame, datasets: list[str], walls: pd.DataFrame) -> str:
    t = per_series_time(d, walls)
    s = sweep_median(t, "per_series", {"median": "median"})
    print(s.to_string())
    lines = [f"{EXPL[fam][0]} & {fmt_s(s.loc[fam, 'median'])} \\\\" for fam in EXPL if fam in s.index]
    cap = (r"Wall-clock seconds per explained test series: time to explain the test series of a run on "
           r"its $4$-core node, divided by their number, mean over the runs, then median "
           f"over the {len(datasets)} datasets of Figure~\\ref{{fig:pr_sweep}}; for the swept methods, the "
           r"median over the values of their parameter ($\alpha$, $\delta$, $\tau$, $d$). STLRocket, LORE, "
           r"LUX and Anchors use $4$ processes, PIAXp one.")
    return table(cap, "tab:time_explanations", "lr", r"Method & Time (s) \\", lines)


def beta_share(d: pd.DataFrame, datasets: list[str]) -> str:
    def per_run(g):
        b = g[g.found].beta.dropna()
        return (b > 0).mean() if len(b) else np.nan
    r = d.groupby(["dataset", "family", "param", "method", "run"]).apply(per_run, include_groups=False)
    v = r.rename("beta_pos").groupby(level=[0, 1, 2, 3]).mean().reset_index()
    s = sweep_median(v, "beta_pos", {"mean": "mean"})
    print((100 * s).round(1).to_string())
    lines = [f"{EXPL[fam][0]} & {100 * s.loc[fam, 'mean']:.1f} \\\\" for fam in EXPL if fam in s.index]
    cap = (r"Share (\%) of the explanations with a positive margin share, $\beta > 0$: the formulae of "
           r"the rule alone, the others at their mean, give the predicted class. Explanations found on the "
           f"test series of the {len(datasets)} datasets of Figure~\\ref{{fig:pr_sweep}} (an empty rule, or a "
           r"tie for the top logit, has no $\beta$), mean over runs then datasets; for the swept methods, "
           r"the median over the values of their parameter.")
    return table(cap, "tab:beta_share", "lr", r"Method & $\beta > 0$ (\%) \\", lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res_dir", type=Path, default=Path("results/comparison_resamples"))
    ap.add_argument("--sweep_dirs", type=Path, nargs="+",
                    default=[Path("results/local_v3/sweep"), Path("results/local_v3/sweep_lux")])
    ap.add_argument("--fixed_dir", type=Path, default=Path("results/local_v3/fixed"))
    ap.add_argument("--override", type=Path, nargs="*", default=[],
                    help="reruns replacing runs of --sweep_dirs (e.g. results/local_v3/sweep_t900)")
    ap.add_argument("--fixed_override", type=Path, nargs="*", default=[],
                    help="reruns replacing runs of --fixed_dir (e.g. results/local_v3/fixed_t900)")
    ap.add_argument("--min_found", type=float, default=0.5)
    ap.add_argument("--out_dir", type=Path, default=Path("paper-ijcai/tables"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    out = {"time_accuracy.tex": time_accuracy(args.res_dir)}
    d, datasets = load_explanations(args.sweep_dirs, args.fixed_dir, args.min_found,
                                    args.override, args.fixed_override)
    # batch times: the reruns last, so that theirs replace the old runs'
    walls = run_times([args.fixed_dir, *args.fixed_override, *args.sweep_dirs, *args.override])
    out["time_explanations.tex"] = time_explanations(d, datasets, walls)
    out["beta_share.tex"] = beta_share(d, datasets)
    for name, text in out.items():
        (args.out_dir / name).write_text(text)
        print(f"wrote {args.out_dir / name}")


if __name__ == "__main__":
    main()
