#!/usr/bin/env python
"""
Tables of the IJCAI paper (paper-ijcai/tables):

  time_accuracy.tex       accuracy experiment (scripts/run_resample_comparison.sh, ROGE from
                          scripts/run_roge_comparison.sh): time of each pipeline from the series to
                          the test predictions (STLRocket: features of both splits, training with
                          model selection, prediction; aeon methods and the STL learners: fit and
                          predict), mean over the resamples of a dataset, then median,
                          quartiles and maximum over datasets, and the median ratio to STLRocket. Datasets: those
                          where every method has at least one run (the critical difference diagram
                          of scripts/plot_cd_resamples.py).
  time_explanations.tex   explanation experiment (results/local_v3): wall-clock seconds per
                          explained test series on the run's 4-core node, i.e. the time to explain
                          the run's test series divided by their number, mean over runs, then
                          median, quartiles and maximum over datasets, and the median ratio to
                          STLRocket. Ours, LORE, LUX and Anchors use the
                          node's 4 processes; PIAXp runs in one (sum of its times per series; its
                          samples are drawn once per run, outside this time).
  beta_share.tex          share (%) of the explanations found with margin share beta > 0
                          (rule_analysis.margin_share; nan, for an empty rule or a tied top logit,
                          left out), and share satisfied by at least one test series other than
                          the explained one (support_test > 0, i.e. a defined test precision),
                          both with their range over the parameter; mean over runs then datasets.

  accuracy_datasets.tex   supplementary: test balanced accuracy (%) of every classifier on every
                          dataset, mean and standard deviation over the resamples, and the mean
                          rank of the critical difference diagram.
  explanations_datasets.tex  supplementary: test precision, coverage and length of each explainer
                          at one parameter value (EXPL_DEFAULTS) on every dataset
                          (plot_pr_sweep.points); "--" where it explains under --min_found of the series.

and the figure (--fig_dir, paper-ijcai/figures):

  time_distribution.pdf   the same times per dataset, one box and one point per dataset for
                          each method, log scale (a swept method: at EXPL_DEFAULTS)

Times have two significant digits. The explanation tables use the datasets and series of
scripts/plot_pr_sweep.py (every variant of the sweep explains at least --min_found of the series);
a swept method (ours over alpha, PIAXp over delta, Anchors over tau, LUX over d) gets one row: its
times are those at one parameter value (EXPL_DEFAULTS); its shares in beta_share.tex are the median
over the values of its parameter, with their range.
LORE runs once with its defaults.

    python scripts/paper_ijcai_tables.py [--out_dir paper-ijcai/tables]
                                         [--fig_dir paper-ijcai/figures]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_pr_sweep as pr  # noqa: E402  (also sets the paper's matplotlib style)

ACC_METHODS = {"stlrocket": "STLRocket", "multirockethydra": "MultiRocket-Hydra", "rocket": "ROCKET",
               "quant": "QUANT", "rdst": "RDST", "catch22": "catch22", "bombara": "DT-STL",
               "roge": "ROGE", "tlinet": "TLINet"}
# explanation methods: family -> (label, parameter in math); fixed-array methods have none
EXPL = {"stlrocket": ("STLRocket", r"\alpha"), "piaxp": ("PIAXp", r"\delta"), "anchors": ("Anchors", r"\tau"),
        "lux": ("LUX", "d"), "lore": ("LORE", None)}
FIXED = ("lore",)
# the variant of each explainer in the per-dataset table and in the times
EXPL_DEFAULTS = {"stlrocket": "stlrocket@0.95", "piaxp": "piaxp@0.95", "anchors": "anchors@0.95",
                 "lux": "lux@inf", "lore": "lore"}
SEQUENTIAL = ("piaxp",)       # explains in one process: run time = sum over series


def fmt_s(x: float) -> str:
    """Seconds with two significant digits, without exponent: 0.0028, 5.9, 36, 8800."""
    if pd.isna(x):
        return "--"
    r = float(f"{x:.1e}")
    decimals = max(0, 1 - int(np.floor(np.log10(r)))) if r > 0 else 0
    return f"{r:.{decimals}f}"


# over the datasets
STATS = {"median": "median", "q1": lambda v: v.quantile(0.25), "q3": lambda v: v.quantile(0.75), "max": "max"}
TIME_HEADER = r"Method & Median & IQR & Max & Ratio \\"


def time_row(name: str, s: pd.Series, ratio: float) -> str:
    """Table row: median, quartiles and maximum of the times (s: STATS), and ratio to ours."""
    return (f"{name} & {fmt_s(s['median'])} & {fmt_s(s['q1'])}--{fmt_s(s['q3'])} & {fmt_s(s['max'])} & "
            f"{fmt_s(ratio) if ratio != 1 else '1'} \\\\")


def table(caption: str, label: str, cols: str, header: str, rows: list[str]) -> str:
    return "\n".join([r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
                      rf"\begin{{tabular}}{{{cols}}}",
                      r"\toprule", header, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
                      rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]) + "\n"


def wide(tex: str, colsep: int = 3) -> str:
    """A table over both columns, in a smaller font, with colsep pt on each side of a column."""
    return (tex.replace("{table}", "{table*}").replace(r"\small", r"\scriptsize")
            .replace(r"\tabcolsep}{4pt}", rf"\tabcolsep}}{{{colsep}pt}}"))


# --------------------------------------------------------------------------- accuracy

def accuracy_times(res_dir: Path) -> pd.DataFrame:
    """Mean seconds over the resamples, dataset x method, on the datasets where every method ran."""
    rows = [json.loads(f.read_text()) for m in ACC_METHODS for f in sorted(res_dir.glob(f"*/run*/{m}.json"))]
    df = pd.DataFrame(rows)
    df["total_s"] = df.get("features_s", 0).fillna(0) + df.fit_s + df.predict_s.fillna(0)
    return df.groupby(["dataset", "method"]).total_s.mean().unstack()[list(ACC_METHODS)].dropna()


def accuracy_datasets(res_dir: Path) -> str:
    rows = [(f.parts[-3], m, json.loads(f.read_text())["bacc_test"])
            for m in ACC_METHODS for f in sorted(res_dir.glob(f"*/run*/{m}.json"))]
    g = 100 * pd.DataFrame(rows, columns=["dataset", "method", "acc"]).groupby(["dataset", "method"]).acc.agg(["mean", "std"])
    mean, std = (g[c].unstack()[list(ACC_METHODS)] for c in ("mean", "std"))
    common = mean.dropna()
    rank = common.rank(axis=1, ascending=False).mean()
    print(f"accuracy_datasets: mean rank on {len(common)} datasets\n{rank.round(4).to_string()}")

    def cell(d, m):
        if pd.isna(mean.loc[d, m]):
            return "--"
        v = f"{mean.loc[d, m]:.1f}"
        v = rf"\textbf{{{v}}}" if v == f"{mean.loc[d].max():.1f}" else v
        return f"{v} $\\pm$ {std.loc[d, m]:.1f}"
    order = sorted(mean.index, key=str.lower)
    lines = [" & ".join([d, *(cell(d, m) for m in ACC_METHODS)]) + r" \\" for d in order]
    lines += [r"\midrule", " & ".join(["Mean rank", *(f"{rank[m]:.2f}" for m in ACC_METHODS)]) + r" \\"]
    short = {**ACC_METHODS, "multirockethydra": "MR-Hydra"}
    cap = (r"Test balanced accuracy (\%) of each classifier on each dataset: mean $\pm$ standard deviation over the "
           r"$30$ resamples, best mean in bold (--: no results). MR-Hydra: MultiRocket-Hydra. "
           f"Mean rank: over the {len(common)} datasets with results for every classifier, as in "
           r"Figure~\ref{fig:critical_diagram}.")
    return wide(table(cap, "tab:accuracy_datasets", "l" + "r" * len(short),
                      " & ".join(["Dataset", *short.values()]) + r" \\", lines))


def time_accuracy(t: pd.DataFrame) -> str:
    ratio = t.div(t["stlrocket"], axis=0).median()
    s = t.agg(list(STATS.values())).set_axis(list(STATS))
    print(f"time_accuracy: {len(t)} datasets")
    print(s.T.assign(ratio=ratio).round(2).to_string())
    lines = [time_row(ACC_METHODS[m], s[m], ratio[m]) for m in s.loc["median"].sort_values().index]
    cap = (r"Time in seconds of each classifier, from the series to the predictions on the test set "
           r"(for STLRocket: formula features of both splits, training with the choice of $\lambda$, and "
           r"prediction): mean over the resamples of a dataset, then median, interquartile range (IQR) and "
           f"maximum over the {len(t)} datasets of Figure~\\ref{{fig:critical_diagram}}. Ratio: median over "
           r"the datasets of the ratio to the time of STLRocket. Every method runs on $4$ CPU cores, except ROGE on "
           r"PhonemeSpectra ($16$ cores) and TLINet on FaceDetection, MotorImagery and PhonemeSpectra (one GPU). "
           r"Figure~\ref{fig:time_distribution} shows every dataset.")
    return table(cap, "tab:time_accuracy", "lrrrr", TIME_HEADER, lines)


# --------------------------------------------------------------------------- explanations

def load_explanations(sweep_dirs: list[Path], fixed_dir: Path, min_found: float,
                      override: list[Path] = (), fixed_override: list[Path] = ()):
    """Sweep rows (plot_pr_sweep.load) plus the fixed-array methods on the same series, the
    datasets of the averaged figure, and the points (plot_pr_sweep.points) of every dataset. override, fixed_override: reruns replacing the runs of the
    sweep and fixed arrays (plot_pr_sweep.merge_sources)."""
    d = pr.load(sweep_dirs, list(pr.METHODS), override)
    f = pr.load_points(fixed_dir, d, fixed_override, methods=FIXED)
    d = pd.concat([d, f], ignore_index=True)
    p = pr.points(d[d.family.isin(pr.METHODS)])
    n_variants = p.method.nunique()
    ok = p[p.found >= min_found].groupby("dataset").method.nunique()
    datasets = sorted(ok[ok == n_variants].index)
    print(f"explanations: {len(datasets)} datasets")
    return d[d.dataset.isin(datasets)], datasets, p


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


def time_explanations(t: pd.DataFrame, datasets: list[str]) -> str:
    """t: per_series_time, one variant per family (EXPL_DEFAULTS)."""
    s = t.groupby("family").per_series.agg(**STATS)
    ours = t[t.family == "stlrocket"].set_index("dataset").per_series
    ratio = (t.per_series / t.dataset.map(ours)).groupby(t.family).median()
    print(s.assign(ratio=ratio).to_string())
    lines = [time_row(EXPL[fam][0], s.loc[fam], 1 if fam == "stlrocket" else ratio[fam])
             for fam in EXPL if fam in s.index]
    cap = (r"Wall-clock seconds per explained test series: time to explain the test series of a run on "
           r"its $4$-core node, divided by their number, mean over the runs, then median, interquartile range "
           f"(IQR) and maximum over the {len(datasets)} datasets of Figure~\\ref{{fig:pr_sweep}}. Ratio: median "
           r"over the datasets of the ratio to the time of STLRocket. STLRocket, PIAXp and Anchors use "
           r"$\alpha = \delta = \tau = 0.95$, and LUX has no depth limit. "
           r"STLRocket, LORE, LUX and Anchors use $4$ processes, PIAXp one. The times of Anchors include "
           r"the series stopped at its time limit, so its upper tail is underestimated. "
           r"Figure~\ref{fig:time_distribution} shows every dataset.")
    return table(cap, "tab:time_explanations", "lrrrr", TIME_HEADER, lines)


def plot_times(acc: pd.DataFrame, expl: pd.DataFrame):
    """Box (quartiles, median; whiskers: minimum and maximum) and one point per dataset of the times
    of time_accuracy (a) and time_explanations (b), log scale, methods by median. The rows name
    the methods, so colour only marks ours."""
    per = expl.set_index(["dataset", "family"]).per_series.unstack()
    panels = [(acc.rename(columns=ACC_METHODS), "(a) Classification", "seconds per dataset"),
              (per.rename(columns={k: v[0] for k, v in EXPL.items()}), "(b) Local explanations",
               "seconds per explained series")]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (t, title, xlabel) in zip(axes, panels):
        order = t.median().sort_values(ascending=False).index      # fastest at the top
        for y, m in enumerate(order):
            color = pr.METHODS["stlrocket"][2] if m == "STLRocket" else "#7a7a7a"
            ax.boxplot(t[m], positions=[y], orientation="horizontal", widths=0.6, whis=(0, 100),
                       patch_artist=True, showcaps=False, manage_ticks=False,
                       boxprops=dict(facecolor=color, alpha=0.25, edgecolor="none"),
                       whiskerprops=dict(color=color, linewidth=0.8),
                       medianprops=dict(color=color, linewidth=1.8))
            ax.scatter(t[m], y + rng.uniform(-0.2, 0.2, len(t)), s=8, color=color, linewidth=0.3,
                       edgecolor="white", zorder=3)
        ax.set_xscale("log")
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", which="both", top=False)
        ax.grid(axis="x", color=pr.GRID, linewidth=0.4)
        ax.set_axisbelow(True)
        ax.set(title=title, xlabel=xlabel)
    return fig


def explanations_datasets(p: pd.DataFrame, datasets: list[str], min_found: float) -> str:
    v = p[p.method.isin(EXPL_DEFAULTS.values())].set_index(["dataset", "method"])
    cols = (("precision", ".2f"), ("coverage", ".2f"), ("length", ".1f"))

    def cells(d, m):
        if (d, m) not in v.index or v.loc[(d, m), "found"] < min_found:
            return ["--"] * len(cols)
        return [format(v.loc[(d, m), c], f) for c, f in cols]
    order = sorted(p.dataset.unique(), key=str.lower)
    lines = [" & ".join([d + ("" if d in datasets else r"$^\dagger$"),
                         *(x for m in EXPL_DEFAULTS.values() for x in cells(d, m))]) + r" \\" for d in order]
    avg = v.loc[datasets].groupby("method")[[c for c, _ in cols]].mean()
    print(avg.round(3).to_string())
    lines += [r"\midrule", " & ".join(["Mean", *(format(avg.loc[m, c], f) for m in EXPL_DEFAULTS.values()
                                               for c, f in cols)]) + r" \\"]

    def head(fam, m):
        par = m.partition("@")[2]
        return label(fam, float(par)) if par else label(fam)
    n = len(cols)
    header = (" & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{head(f, m)}}}" for f, m in EXPL_DEFAULTS.items()) + r" \\"
              + "\n" + " ".join(rf"\cmidrule(lr){{{2 + n * i}-{1 + n * (i + 1)}}}" for i in range(len(EXPL_DEFAULTS)))
              + "\n" + "Dataset" + r" & Prec & Cov & $|\mathcal{S}|$" * len(EXPL_DEFAULTS) + r" \\")
    cap = (r"Precision and coverage on $\mathcal{I}_\text{test}$ and rule length $|\mathcal{S}|$ (number of literals) of "
           r"the local explanations on each dataset, mean over the runs (--: the method explains less than half of "
           r"the series). StandWalkJump is missing because no run selects any formula. Mean: over the "
           f"{len(datasets)} datasets of Figure~\\ref{{fig:pr_sweep}}; $^\\dagger$: the other datasets.")
    return wide(table(cap, "tab:explanations_datasets", "l" + "r" * (n * len(EXPL_DEFAULTS)), header, lines), colsep=5)


def beta_share(d: pd.DataFrame, datasets: list[str]) -> str:
    def per_run(g):
        f = g[g.found]
        b = f.beta.dropna()
        return pd.Series({"beta_pos": (b > 0).mean() if len(b) else np.nan,
                          "covers": (f.support_test > 0).mean() if len(f) else np.nan})
    r = d.groupby(["dataset", "family", "param", "method", "run"]).apply(per_run, include_groups=False)
    v = 100 * r.groupby(level=[0, 1, 2, 3]).mean()
    s = v.groupby(level=["family", "param"]).mean().groupby(level="family").agg(["median", "min", "max"])
    print(s.round(1).to_string())

    def cells(fam, col):
        c = s.loc[fam, col]
        return f"{c['median']:.1f} & " + (f"{c['min']:.1f}--{c['max']:.1f}" if EXPL[fam][1] else "--")

    def row(fam):
        return f"{EXPL[fam][0]} & {cells(fam, 'beta_pos')} & {cells(fam, 'covers')} \\\\"
    lines = [row(fam) for fam in EXPL if fam in s.index]
    cap = (r"Share (\%) of the explanations with a positive margin share, $\beta > 0$ (the formulae of "
           r"the rule alone, the others at their mean, give the predicted class), and with "
           r"$|\mathcal{C}(\psi, \mathcal{I}_\text{test})| > 0$, i.e. whose test precision is defined. "
           f"Explanations found on the test series of the {len(datasets)} datasets of "
           r"Figure~\ref{fig:pr_sweep} (an empty rule, or a "
           r"tie for the top logit, has no $\beta$), mean over runs then datasets; for the swept methods, "
           r"the median and the range over the values of their parameter.")
    header = (r" & \multicolumn{2}{c}{$\beta > 0$} & "
              r"\multicolumn{2}{c}{$|\mathcal{C}(\psi, \mathcal{I}_\text{test})| > 0$} \\" "\n"
              r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}" "\n" r"Method & Median & Range & Median & Range \\")
    return table(cap, "tab:beta_share", "lrrrr", header, lines)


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
    ap.add_argument("--fig_dir", type=Path, default=Path("paper-ijcai/figures"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    acc = accuracy_times(args.res_dir)
    out = {"time_accuracy.tex": time_accuracy(acc)}
    d, datasets, points = load_explanations(args.sweep_dirs, args.fixed_dir, args.min_found,
                                    args.override, args.fixed_override)
    # batch times: the reruns last, so that theirs replace the old runs'
    walls = run_times([args.fixed_dir, *args.fixed_override, *args.sweep_dirs, *args.override])
    expl = per_series_time(d[d.method.isin(EXPL_DEFAULTS.values())], walls)
    out["time_explanations.tex"] = time_explanations(expl, datasets)
    out["beta_share.tex"] = beta_share(d, datasets)
    out["accuracy_datasets.tex"] = accuracy_datasets(args.res_dir)
    out["explanations_datasets.tex"] = explanations_datasets(points, datasets, args.min_found)
    for name, text in out.items():
        (args.out_dir / name).write_text(text)
        print(f"wrote {args.out_dir / name}")
    fig = plot_times(acc, expl)
    fig.savefig(args.fig_dir / "time_distribution.pdf", facecolor="white")
    print(f"wrote {args.fig_dir / 'time_distribution.pdf'}")


if __name__ == "__main__":
    main()
