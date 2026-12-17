#!/usr/bin/env python
"""
Precision-coverage trade-off of the instance explanations of STLRocket (over the confidence alpha
of its Wilson bound), the probabilistic inflated AXp (over delta), Anchors (over its precision
threshold tau) and LUX (over the depth d of its tree, inf: no limit), from
`PR_SWEEP=1 bash scripts/run_instance_comparison.sh` (methods stlrocket@<alpha>, piaxp@<delta>,
anchors@<tau>, lux@<d>: same models and explained test series). --families limits the methods
(e.g. without LUX, which times out on large models and so narrows the common datasets).
LORE, which has no precision threshold, runs once with its defaults in the fixed array
(`run_instance_comparison.sh`, --fixed_dir): it is a single point, on the runs and series of the
sweep (both arrays explain the same series with the same models).

Per (dataset, method variant), over its runs: test precision is the mean over the explanations
satisfied by at least one other test series (average precision, never pooled), coverage and
length the means over the explanations found, and found the share of explained series with an
explanation. Datasets average runs first. A dataset enters the averaged figure only if every
variant found explanations for at least --min_found of its series (Anchors times out on large
models); the others are listed and appear in the per-dataset figure. Written to --out_dir:
  pr_sweep_points.csv     one row per (dataset, variant): method, parameter, precision,
                          coverage, length, found, explained series
  pr_sweep.pdf/.png       (a) precision against coverage, one curve per method over its parameter;
                          (b) precision against mean length (literals), same curves. Mean over the common datasets.
  pr_sweep_datasets.pdf/.png  panel (a) for every dataset
  pr_sweep_beta.pdf/.png  precision against the share of explanations with margin share beta > 0
                          (rule_analysis.margin_share: the rule's formulae alone, the others at
                          their mean, give the predicted class), over the explanations found with
                          a defined beta (nan: empty rule or tied top logit). Same curves and means.

    python scripts/plot_pr_sweep.py [--in_dir results/local_v3/sweep [results/local_v3/sweep_lux]]
                                    [--override results/local_v3/sweep_t900]
                                    [--fixed_override results/local_v3/fixed_t900] [--out_dir results/figures]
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
           "anchors": ("Anchors", r"\tau", "#1baf7a", "^"),
           "lux": ("LUX", "d", "#9c27b0", "D"),
           "lore": ("LORE", "", "#8c564b", "P")}
OTHERS = ("piaxp", "anchors", "lux")     # the methods compared with ours at its precision
POINTS = ("lore",)                       # single points, run with their defaults (--fixed_dir)
INK, INK_2, GRID = "#000000", "#444444", "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "font.size": 10, "axes.titlesize": 10, "legend.fontsize": 9,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": 0.6,
    "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "lines.linewidth": 1.2, "legend.frameon": True,
    "legend.fancybox": False, "legend.edgecolor": INK, "legend.framealpha": 1.0, "pdf.fonttype": 42,
})


def fmt(v: float) -> str:
    """A parameter value in math text: inf (LUX without a depth limit) as the infinity sign."""
    return r"\infty" if np.isinf(v) else f"{v:g}"


def read_dir(in_dir: Path) -> pd.DataFrame:
    """Every row of the .instances.csv.gz files of in_dir, with their dataset and run."""
    files = sorted(in_dir.glob("*.instances.csv.gz"))
    if not files:
        raise SystemExit(f"no .instances.csv.gz in {in_dir}")
    return pd.concat([pd.read_csv(f).assign(dataset=f.name.split("_run")[0],
                                            run=int(f.name.split("_run")[1].split(".")[0]))
                      for f in files], ignore_index=True)


def merge_sources(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Rows of several directories (each with _src, its position, and _prio, 1 for an override
    directory, else 0), one source per (dataset, run, method): an override directory if it has
    the run, else the one with the most test rows (the first listed on ties), so a run that crashed
    or timed out in one array does not mix with the complete one of another. Warns if ours
    (stlrocket@<alpha>, deterministic given the seed) has different rules in two sources: the
    arrays would not share models and series."""
    d = pd.concat(parts, ignore_index=True)
    if d._src.nunique() > 1:
        ours = d[d.method.str.split("@").str[0] == "stlrocket"]
        r = ours.groupby(["dataset", "run", "method", "i"]).rule.nunique()
        if (r > 1).any():
            bad = r[r > 1].reset_index()
            print(f"WARNING: ours differs between directories on {len(bad)} series "
                  f"({bad.groupby(['dataset', 'run']).ngroups} runs, e.g. {bad.iloc[0, :2].tolist()})")
        size = d.groupby(["dataset", "run", "method", "_src", "_prio"]).size().rename("_n").reset_index()
        best = size.sort_values(["_prio", "_n", "_src"], ascending=[False, False, True]).drop_duplicates(
            ["dataset", "run", "method"])
        d = d.merge(best[["dataset", "run", "method", "_src"]], on=["dataset", "run", "method", "_src"])
    return d.drop(columns=["_src", "_prio"])


def load(in_dirs: list[Path], families: list[str], override: list[Path] = ()) -> pd.DataFrame:
    """Test-series rows of the variants of families, restricted to the series every one of them
    attempted (LUX and Anchors explain only the first --sampled_max_explained series of a run, and
    may stop after repeated timeouts), so that all curves are over the same series, and to the runs
    that have every variant of their dataset.

    Several in_dirs (e.g. the Anchors/PIAXp sweep and a separate LUX array) are merged on dataset,
    run and series: their runs share models and explained series, and each array also runs ours.
    override: reruns (e.g. with a longer time limit) whose (dataset, run, variant) replace those of
    in_dirs; see merge_sources."""
    parts = []
    for k, in_dir in enumerate([*in_dirs, *override]):
        d = read_dir(in_dir)
        d = d[(d.split == "test") & (d.status != "skipped")]
        d = d[d.method.str.split("@").str[0].isin(families)]
        parts.append(d.assign(_src=k, _prio=int(k >= len(in_dirs))))
    d = merge_sources(parts).copy()
    d["family"] = d.method.str.split("@").str[0]
    d["param"] = pd.to_numeric(d.method.str.split("@").str[1], errors="coerce")
    d["found"] = d.found.astype(bool)
    # runs missing a variant of their dataset (one array's run not done or crashed) are dropped,
    # so that every curve of a dataset averages the same runs
    n_methods = d.groupby(["dataset", "run"]).method.transform("nunique")
    d = d[n_methods == d.groupby("dataset").method.transform("nunique")]
    n_rows = d.groupby(["dataset", "run", "i"]).method.transform("nunique")
    return d[n_rows == d.groupby(["dataset", "run"]).method.transform("nunique")]


def load_points(fixed_dir: Path, d: pd.DataFrame, override: list[Path] = (),
                methods: tuple = None) -> pd.DataFrame:
    """Test-series rows of the POINTS methods (or methods) in fixed_dir, with the runs of the
    override directories replacing its own (merge_sources), restricted to the (dataset, run,
    series) of the sweep rows d, with param 0 (they have none)."""
    methods = POINTS if methods is None else methods
    parts = []
    for k, dd in enumerate([fixed_dir, *override]):
        f = read_dir(dd)
        f = f[(f.split == "test") & (f.status != "skipped") & f.method.isin(("stlrocket", *methods))]
        parts.append(f.assign(_src=k, _prio=int(k > 0)))
    f = merge_sources(parts)
    f = f[f.method.isin(methods)]
    f = f.merge(d[["dataset", "run", "i"]].drop_duplicates(), on=["dataset", "run", "i"])
    return f.assign(family=f.method, param=0.0, found=f.found.astype(bool))


def points(d: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, variant): means over runs of the per-run means."""
    def per_run(g):
        f = g[g.found]
        b = f.beta.dropna()
        return pd.Series({"precision": f.precision_test.mean(), "coverage": f.coverage_test.mean(),
                          "length": f.length.mean(), "beta_pos": (b > 0).mean() if len(b) else np.nan,
                          "found": g.found.mean(), "n": len(g)})
    r = d.groupby(["dataset", "family", "param", "method", "run"]).apply(per_run, include_groups=False)
    p = r.groupby(level=["dataset", "family", "param", "method"]).agg(
        precision=("precision", "mean"), coverage=("coverage", "mean"), length=("length", "mean"),
        beta_pos=("beta_pos", "mean"), found=("found", "mean"), n=("n", "sum"))
    return p.reset_index()


def style_axis(ax):
    ax.grid(color=GRID, linewidth=0.4, linestyle=":")
    ax.set_axisbelow(True)


def draw_pr(ax, p: pd.DataFrame, size: float, annotate: bool):
    for fam, (label, sym, color, marker) in METHODS.items():
        s = p[p.family == fam].sort_values("param")
        if s.empty:
            continue
        ax.plot(s.coverage, s.precision, color=color, linewidth=1.0, zorder=2)
        ax.scatter(s.coverage, s.precision, s=size, color=color, marker=marker,
                   edgecolor=INK, linewidth=0.4, zorder=3, label=label)
        if annotate:
            for _, r in s.iloc[[0, -1]].iterrows():
                ax.annotate(f"${sym}={fmt(r.param)}$", (r.coverage, r.precision), xytext=(4, 4),
                            textcoords="offset points", fontsize=7, color=color)
    style_axis(ax)


def at_precision(s: pd.DataFrame, prec: float) -> dict | None:
    """Coverage and length of a method's curve at precision prec, linear in precision between
    adjacent parameter values; None if prec lies outside the curve's precision range."""
    s = s.sort_values("precision")
    if not s.precision.min() <= prec <= s.precision.max():
        return None
    return {"coverage": float(np.interp(prec, s.precision, s.coverage)),
            "length": float(np.interp(prec, s.precision, s.length))}


def plot_mean(p: pd.DataFrame, datasets: list[str]):
    """Precision against coverage, mean over datasets. Anchors and PIAXp are curves over tau and
    delta; ours, whose test precision barely moves with alpha, is a segment with an arrow towards
    increasing alpha. The dashed line is our mean precision over alpha; open markers are the other
    methods at that precision, so the horizontal gaps are the coverage gained at equal precision.
    Panel (b), sharing the precision axis, puts the same curves and matched points against the
    mean length (literals)."""
    m = mean_points(p, datasets)
    fig, (ax, axl) = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True, constrained_layout=True,
                                  gridspec_kw={"width_ratios": [1.15, 1]})
    size = lsize = 40     # marker size of panels (a) and (b)
    for fam in OTHERS:
        label, sym, color, marker = METHODS[fam]
        s = m[m.family == fam].sort_values("param")
        if s.empty:
            continue
        ax.plot(s.coverage, s.precision, color=color, linewidth=1.0, zorder=2)
        ax.scatter(s.coverage, s.precision, s=size, color=color, marker=marker,
                   edgecolor=INK, linewidth=0.4, zorder=3,
                   label=f"{label}, ${sym} \\in [{fmt(s.param.min())}, {fmt(s.param.max())}]$")
        # low threshold: right of and below its marker; high threshold: PIAXp's (top left) to the
        # right, Anchors' (next to our segment) to the left and above
        high = ("left", "center", (9, 0)) if fam == "piaxp" else ("right", "bottom", (-7, 2))
        for r, (ha, va, xy) in ((s.iloc[0], ("left", "top", (6, -2))), (s.iloc[-1], high)):
            ax.annotate(f"${sym}={fmt(r.param)}$", (r.coverage, r.precision), xytext=xy,
                        textcoords="offset points", fontsize=7, color=color, ha=ha, va=va)
        axl.plot(s.length, s.precision, color=color, linewidth=1.0, zorder=2)
        axl.scatter(s.length, s.precision, s=lsize, color=color, marker=marker, edgecolor=INK,
                    linewidth=0.4, zorder=3)
        # labels right of and below the points, except Anchors' high threshold, which is next to
        # the matched markers and our segment: above
        high_l = ("center", "bottom", (0, 6)) if fam == "anchors" else ("left", "top", (5, -2))
        for r, (ha, va, xy) in ((s.iloc[0], ("left", "top", (5, -2))), (s.iloc[-1], high_l)):
            axl.annotate(f"${sym}={fmt(r.param)}$", (r.length, r.precision), xytext=xy,
                         textcoords="offset points", fontsize=7, color=color, ha=ha, va=va)

    for fam in POINTS:
        label, _, color, marker = METHODS[fam]
        r = m[m.family == fam]
        if r.empty:
            continue
        r = r.iloc[0]
        # label below the point in (a), where PIAXp's curve passes just above it; right of it in (b)
        for a, x, (ha, va, xy) in ((ax, r.coverage, ("center", "top", (0, -7))),
                                   (axl, r.length, ("left", "center", (7, 0)))):
            a.scatter([x], [r.precision], s=size * 1.4, color=color, marker=marker, edgecolor=INK,
                      linewidth=0.4, zorder=3, label=f"{label} (defaults)" if a is ax else None)
            a.annotate(label, (x, r.precision), xytext=xy, textcoords="offset points",
                       fontsize=7, color=color, ha=ha, va=va)
        print(f"{label} (defaults): precision {r.precision:.3f}, coverage {r.coverage:.2f}, "
              f"{r.length:.1f} literals")

    ours = m[m.family == "stlrocket"].sort_values("param")
    if not ours.empty:
        label, sym, color, marker = METHODS["stlrocket"]
        prec = float(ours.precision.mean())
        ax.axhline(prec, color=INK_2, linewidth=0.6, linestyle="--", zorder=1)
        first, last = ours.iloc[0], ours.iloc[-1]
        ax.annotate("", xy=(last.coverage, prec), xytext=(first.coverage, prec), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.6, shrinkA=0, shrinkB=0))
        ax.scatter([first.coverage, last.coverage], [prec, prec], s=size,
                   color=color, marker=marker, edgecolor=INK, linewidth=0.4, zorder=5,
                   label=f"{label}, ${sym} \\in [{fmt(first.param)}, {fmt(last.param)}]$")
        ax.annotate(f"${sym}={fmt(first.param)}$", (first.coverage, prec), xytext=(0, -9),
                    textcoords="offset points", fontsize=7, color=color, ha="center", va="top")
        ax.annotate(f"${sym}={fmt(last.param)}$", (last.coverage, prec), xytext=(8, 3),
                    textcoords="offset points", fontsize=7, color=color, ha="left", va="bottom")
        axl.axhline(prec, color=INK_2, linewidth=0.6, linestyle="--", zorder=1)
        axl.annotate("", xy=(last.length, prec), xytext=(first.length, prec), zorder=4,
                     arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.6, shrinkA=0, shrinkB=0))
        axl.scatter([first.length, last.length], [prec, prec], s=lsize, color=color, marker=marker,
                    edgecolor=INK, linewidth=0.4, zorder=5)
        axl.annotate(f"${sym}={fmt(first.param)}$", (first.length, prec), xytext=(0, -7),
                     textcoords="offset points", fontsize=7, color=color, ha="center", va="top")
        axl.annotate(f"${sym}={fmt(last.param)}$", (last.length, prec), xytext=(0, 5),
                     textcoords="offset points", fontsize=7, color=color, ha="center", va="bottom")
        lines = [f"At precision {prec:.3f}:",
                 f"{label}: coverage {first.coverage:.2f}$\\to${last.coverage:.2f}, "
                 f"{first.length:.1f}$\\to${last.length:.1f} literals"]
        for fam in OTHERS:
            if not (m.family == fam).any():
                continue
            name, _, c, mk = METHODS[fam]
            q = at_precision(m[m.family == fam], prec)
            if q is None:
                lines.append(f"{name}: outside its precision range")
                continue
            ax.scatter([q["coverage"]], [prec], s=size * 1.6, facecolor="white", edgecolor=c,
                       marker=mk, linewidth=1.2, zorder=4)
            axl.scatter([q["length"]], [prec], s=lsize * 1.6, facecolor="white", edgecolor=c,
                        marker=mk, linewidth=1.2, zorder=4)
            lines.append(f"{name}: coverage {q['coverage']:.2f}, {q['length']:.1f} literals")
        print("\n".join(lines).replace("$\\to$", " -> "))
        ax.plot([], [], marker="o", markersize=6, markerfacecolor="white", markeredgecolor=INK_2, linestyle="--",
                color=INK_2, linewidth=0.6, label="at our precision")
    ax.set_xlabel("Test coverage")
    ax.set_ylabel("Test precision")
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + 0.06 * (hi - lo))     # room for the labels of the rightmost points
    style_axis(ax)
    ax.legend(loc="lower left", fontsize=7.5)
    ax.set_title("(a) Precision and coverage", fontsize=9)
    axl.set_xlabel("Mean length (literals)")
    axl.tick_params(labelleft=True)
    lo, hi = axl.get_xlim()
    axl.set_xlim(lo, hi + 0.12 * (hi - lo))
    style_axis(axl)
    axl.set_title("(b) Precision and rule length", fontsize=9)
    fig.suptitle(f"Mean over {len(datasets)} datasets", fontsize=10)
    return fig, m


def mean_points(p: pd.DataFrame, datasets: list[str]) -> pd.DataFrame:
    return (p[p.dataset.isin(datasets)].groupby(["family", "param", "method"])
            [["precision", "coverage", "length", "beta_pos", "found"]].mean().reset_index())


def plot_beta(p: pd.DataFrame, datasets: list[str]):
    """Precision against the share (%) of explanations with beta > 0, mean over datasets: the
    curves of the swept methods, our segment over alpha at our mean precision (dashed line),
    open markers for the swept methods at that precision, LORE as a point."""
    m = mean_points(p, datasets)
    fig, ax = plt.subplots(figsize=(4.8, 3.8), constrained_layout=True)
    size = 40
    for fam in OTHERS:
        label, sym, color, marker = METHODS[fam]
        s = m[m.family == fam].sort_values("param")
        if s.empty:
            continue
        ax.plot(100 * s.beta_pos, s.precision, color=color, linewidth=1.0, zorder=2)
        ax.scatter(100 * s.beta_pos, s.precision, s=size, color=color, marker=marker, edgecolor=INK,
                   linewidth=0.4, zorder=3,
                   label=f"{label}, ${sym} \\in [{fmt(s.param.min())}, {fmt(s.param.max())}]$")
        # lowest parameter below and to the right of its point, highest above it
        for r, (ha, va, xy) in ((s.iloc[0], ("left", "top", (5, -4))), (s.iloc[-1], ("center", "bottom", (0, 6)))):
            ax.annotate(f"${sym}={fmt(r.param)}$", (100 * r.beta_pos, r.precision), xytext=xy,
                        textcoords="offset points", fontsize=7, color=color, ha=ha, va=va)
    for fam in POINTS:
        label, _, color, marker = METHODS[fam]
        r = m[m.family == fam]
        if r.empty:
            continue
        r = r.iloc[0]
        ax.scatter([100 * r.beta_pos], [r.precision], s=size * 1.4, color=color, marker=marker,
                   edgecolor=INK, linewidth=0.4, zorder=3, label=f"{label} (defaults)")
        ax.annotate(label, (100 * r.beta_pos, r.precision), xytext=(-7, 0), textcoords="offset points",
                    fontsize=7, color=color, ha="right", va="center")
    ours = m[m.family == "stlrocket"].sort_values("param")
    if not ours.empty:
        label, sym, color, marker = METHODS["stlrocket"]
        prec = float(ours.precision.mean())
        first, last = ours.iloc[0], ours.iloc[-1]
        ax.axhline(prec, color=INK_2, linewidth=0.6, linestyle="--", zorder=1)
        ax.scatter(100 * ours.beta_pos, [prec] * len(ours), s=size, color=color, marker=marker,
                   edgecolor=INK, linewidth=0.4, zorder=5,
                   label=f"{label}, ${sym} \\in [{fmt(first.param)}, {fmt(last.param)}]$")
        lines = [f"Share beta > 0 at precision {prec:.3f}:",
                 f"{label}: {100 * ours.beta_pos.min():.1f}-{100 * ours.beta_pos.max():.1f}%"]
        for fam in OTHERS:
            s = m[m.family == fam].sort_values("precision")
            if s.empty:
                continue
            name, _, c, mk = METHODS[fam]
            if not s.precision.min() <= prec <= s.precision.max():
                lines.append(f"{name}: outside its precision range")
                continue
            b = float(np.interp(prec, s.precision, s.beta_pos))
            ax.scatter([100 * b], [prec], s=size * 1.6, facecolor="white", edgecolor=c, marker=mk,
                       linewidth=1.2, zorder=4)
            lines.append(f"{name}: {100 * b:.1f}%")
        for fam in POINTS:
            r = m[m.family == fam]
            if not r.empty:
                lines.append(f"{METHODS[fam][0]} (defaults, precision {r.precision.iloc[0]:.3f}): "
                             f"{100 * r.beta_pos.iloc[0]:.1f}%")
        print("\n".join(lines))
        ax.plot([], [], marker="o", markersize=6, markerfacecolor="white", markeredgecolor=INK_2, linestyle="--",
                color=INK_2, linewidth=0.6, label="at our precision")
    ax.set_xlabel(r"Explanations with $\beta > 0$ (%)")
    ax.set_ylabel("Test precision")
    style_axis(ax)
    ax.legend(loc="upper left", fontsize=7.5)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.25 * (hi - lo))     # room for the legend above the curves
    ax.set_title(f"Mean over {len(datasets)} datasets", fontsize=9)
    return fig


def plot_datasets(p: pd.DataFrame):
    ds = sorted(p.dataset.unique())
    ncol = 5
    nrow = int(np.ceil(len(ds) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.1 * nrow), constrained_layout=True,
                             squeeze=False)
    for ax, name in zip(axes.flat, ds):
        draw_pr(ax, p[p.dataset == name], 14, annotate=False)
        ax.set_title(name, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(ds):]:
        ax.axis("off")
    # one entry per method present in any panel (the first panel may lack one, e.g. Anchors)
    present = [fam for fam in METHODS if (p.family == fam).any()]
    handles = [plt.Line2D([], [], color=METHODS[f][2], marker=METHODS[f][3], markersize=6,
                          markeredgecolor=INK, markeredgewidth=0.4, linewidth=1.0) for f in present]
    fig.legend(handles, [METHODS[f][0] for f in present], loc="outside upper center", ncols=len(present))
    fig.supxlabel("Test coverage", fontsize=9)
    fig.supylabel("Test precision", fontsize=9)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=Path, nargs="+", default=[Path("results/local_v3/sweep")],
                    help="one or more sweep directories, merged on dataset, run and series "
                         "(e.g. results/local_v3/sweep results/local_v3/sweep_lux)")
    ap.add_argument("--out_dir", type=Path, default=Path("results/figures"))
    ap.add_argument("--families", nargs="+", choices=list(METHODS), default=list(METHODS),
                    help="methods to plot (default: all present)")
    ap.add_argument("--fixed_dir", type=Path, default=Path("results/local_v3/fixed"),
                    help="fixed array with the single-point methods (LORE); skipped if missing")
    ap.add_argument("--override", type=Path, nargs="*", default=[],
                    help="reruns whose (dataset, run, variant) replace those of --in_dir "
                         "(e.g. results/local_v3/sweep_t900)")
    ap.add_argument("--fixed_override", type=Path, nargs="*", default=[],
                    help="reruns whose runs replace those of --fixed_dir (e.g. results/local_v3/fixed_t900)")
    ap.add_argument("--min_found", type=float, default=0.5,
                    help="share of series every variant must explain for a dataset to enter the mean")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    d = load(args.in_dir, args.families, args.override)
    if "lore" in args.families and args.fixed_dir.is_dir():
        d = pd.concat([d, load_points(args.fixed_dir, d, args.fixed_override)], ignore_index=True)
    p = points(d)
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
    for name, f in (("pr_sweep", fig), ("pr_sweep_datasets", plot_datasets(p)),
                    ("pr_sweep_beta", plot_beta(p, common))):
        for ext in ("pdf", "png"):
            f.savefig(args.out_dir / f"{name}.{ext}", dpi=200, facecolor="white")
        print(f"wrote {args.out_dir / name}.{{pdf,png}}")


if __name__ == "__main__":
    main()
