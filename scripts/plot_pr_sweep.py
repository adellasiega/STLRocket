#!/usr/bin/env python
"""
Precision-coverage trade-off of the instance explanations of STLRocket (over the confidence alpha
of its Wilson bound), the probabilistic inflated AXp (over delta), Anchors (over its precision
threshold tau) and LUX (over the depth d of its tree, inf: no limit), from
`PR_SWEEP=1 bash scripts/run_instance_comparison.sh` (methods stlrocket@<alpha>, piaxp@<delta>,
anchors@<tau>, lux@<d>: same models and explained test series). --families limits the methods
(e.g. without LUX, which times out on large models and so narrows the common datasets).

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

    python scripts/plot_pr_sweep.py [--in_dir results/local_v3/sweep] [--out_dir results/figures]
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
           "lux": ("LUX", "d", "#9c27b0", "D")}
OTHERS = ("piaxp", "anchors", "lux")     # the methods compared with ours at its precision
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


def load(in_dir: Path, families: list[str]) -> pd.DataFrame:
    """Test-series rows of the variants of families, restricted to the series every one of them
    attempted (LUX and Anchors explain only the first --sampled_max_explained series of a run, and
    may stop after repeated timeouts), so that all curves are over the same series."""
    files = sorted(in_dir.glob("*.instances.csv.gz"))
    if not files:
        raise SystemExit(f"no .instances.csv.gz in {in_dir}")
    d = pd.concat([pd.read_csv(f).assign(dataset=f.name.split("_run")[0],
                                         run=int(f.name.split("_run")[1].split(".")[0])) for f in files],
                  ignore_index=True)
    d = d[(d.split == "test") & (d.status != "skipped")].copy()
    d["family"] = d.method.str.split("@").str[0]
    d["param"] = pd.to_numeric(d.method.str.split("@").str[1], errors="coerce")
    d = d[d.family.isin(families)]
    d["found"] = d.found.astype(bool)
    n_methods = d.groupby(["dataset", "run"]).method.transform("nunique")
    n_rows = d.groupby(["dataset", "run", "i"]).method.transform("nunique")
    return d[n_rows == n_methods]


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
    Marker area is proportional to the mean length; numbers next to markers are lengths."""
    m = (p[p.dataset.isin(datasets)].groupby(["family", "param", "method"])
         [["precision", "coverage", "length", "found"]].mean().reset_index())
    fig, ax = plt.subplots(figsize=(4.8, 3.8), constrained_layout=True)
    size = 25
    for fam in OTHERS:
        label, sym, color, marker = METHODS[fam]
        s = m[m.family == fam].sort_values("param")
        if s.empty:
            continue
        ax.plot(s.coverage, s.precision, color=color, linewidth=1.0, zorder=2)
        ax.scatter(s.coverage, s.precision, s=size * s.length, color=color, marker=marker,
                   edgecolor=INK, linewidth=0.4, zorder=3,
                   label=f"{label}, ${sym} \\in [{fmt(s.param.min())}, {fmt(s.param.max())}]$")
        # low threshold: right of and below its marker; high threshold: PIAXp's (top left) to the
        # right, Anchors' (next to our segment) to the left and above
        high = ("left", "center", (9, 0)) if fam == "piaxp" else ("right", "bottom", (-7, 2))
        for r, (ha, va, xy) in ((s.iloc[0], ("left", "top", (6, -2))), (s.iloc[-1], high)):
            ax.annotate(f"${sym}={fmt(r.param)}$", (r.coverage, r.precision), xytext=xy,
                        textcoords="offset points", fontsize=7, color=color, ha=ha, va=va)

    ours = m[m.family == "stlrocket"].sort_values("param")
    if not ours.empty:
        label, sym, color, marker = METHODS["stlrocket"]
        prec = float(ours.precision.mean())
        ax.axhline(prec, color=INK_2, linewidth=0.6, linestyle="--", zorder=1)
        first, last = ours.iloc[0], ours.iloc[-1]
        ax.annotate("", xy=(last.coverage, prec), xytext=(first.coverage, prec), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.6, shrinkA=0, shrinkB=0))
        ax.scatter([first.coverage, last.coverage], [prec, prec], s=size * np.array([first.length, last.length]),
                   color=color, marker=marker, edgecolor=INK, linewidth=0.4, zorder=5,
                   label=f"{label}, ${sym} \\in [{fmt(first.param)}, {fmt(last.param)}]$")
        ax.annotate(f"${sym}={fmt(first.param)}$", (first.coverage, prec), xytext=(0, -9),
                    textcoords="offset points", fontsize=7, color=color, ha="center", va="top")
        ax.annotate(f"${sym}={fmt(last.param)}$", (last.coverage, prec), xytext=(8, 3),
                    textcoords="offset points", fontsize=7, color=color, ha="left", va="bottom")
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
            ax.scatter([q["coverage"]], [prec], s=size * q["length"], facecolor="white", edgecolor=c,
                       marker=mk, linewidth=1.2, zorder=4)
            lines.append(f"{name}: coverage {q['coverage']:.2f}, {q['length']:.1f} literals")
        ax.text(0.98, 0.98, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=7,
                color=INK, bbox=dict(boxstyle="square,pad=0.4", facecolor="white", edgecolor=INK, linewidth=0.6))
        ax.plot([], [], marker="o", markersize=6, markerfacecolor="white", markeredgecolor=INK_2, linestyle="--",
                color=INK_2, linewidth=0.6, label="at our precision")
    ax.set_xlabel("Test coverage")
    ax.set_ylabel("Test precision")
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + 0.06 * (hi - lo))     # room for the labels of the rightmost points
    style_axis(ax)
    ax.legend(loc="lower left", fontsize=7.5)
    ax.set_title(f"Mean over {len(datasets)} datasets (marker area: length)", fontsize=9)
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
    # one entry per method present in any panel (the first panel may lack one, e.g. Anchors)
    present = [fam for fam in METHODS if (p.family == fam).any()]
    handles = [plt.Line2D([], [], color=METHODS[f][2], marker=METHODS[f][3], markersize=6,
                          markeredgecolor=INK, markeredgewidth=0.4, linewidth=1.0) for f in present]
    fig.legend(handles, [METHODS[f][0] for f in present], loc="outside lower center", ncols=len(present))
    fig.supxlabel("Test coverage", fontsize=9)
    fig.supylabel("Test precision", fontsize=9)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=Path, default=Path("results/local_v3/sweep"))
    ap.add_argument("--out_dir", type=Path, default=Path("results/figures"))
    ap.add_argument("--families", nargs="+", choices=list(METHODS), default=list(METHODS),
                    help="methods to plot (default: all present)")
    ap.add_argument("--min_found", type=float, default=0.5,
                    help="share of series every variant must explain for a dataset to enter the mean")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    p = points(load(args.in_dir, args.families))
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
