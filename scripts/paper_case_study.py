#!/usr/bin/env python
"""
Figures of the case study (paper, experiments): the STLRocket rule of chosen series, in the
paper's style and sized for the full text width (7 in).

    python scripts/paper_case_study.py --dataset Epilepsy --indices 40 8 30

Uses the model of scripts/explain_series.py (same cache, seed and --n_formulas) and explains each
series exactly as it does (no length cap, the rule as the method returns it). For each series
writes to --out_dir:
  <dataset>_<split><i>.pdf/.png  one row per variable the rule reads, three columns:
                                 (a) the explained series;
                                 (b) the test series satisfying the rule, predicted as the class
                                     of the explained series (blue) or not (red);
                                 (c) the test series predicted as another class, satisfying the
                                     rule (red) or not (grey).
                                 Each atom is its threshold (dashed) over the span it reads
                                 (shaded), tagged with its literal (l1, or l1a, l1b, ... when a
                                 literal has more than one atom); time in seconds, values in the
                                 units of the original series.
  <dataset>_<split><i>.txt       the rule in LaTeX (windows in seconds, thresholds in original
                                 units) and its metrics, for the caption and the text.
Metrics as in explain_series.py: precision and coverage on the test series w.r.t. the predicted
classes, leaving out the explained series; beta = rule_analysis.margin_share.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_comparison import INK, GRID, style_axis  # also sets the paper's rcParams
from case_study import label
from explain_series import NO_CAP, get_model
from experiment_lib.rule_analysis import margin_share
from stlrocket import instance_rules as ir
from stlrocket.data import load_dataset
from stlrocket.pretty import DATASET_INFO, atom_spans, atom_threshold, nnf, window
from torcheck.stl import And, Atom, Eventually, Globally, Not, Until

WIDTH = 7.0          # in, \textwidth of the paper (article, margin=0.7in)
ROW_HEIGHT = 1.75    # in, per variable
CLASS_COLOR, WRONG_COLOR, OTHER_COLOR = "#2a78d6", "#d62728", "#bdbdbd"
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def latex_literal(phi, mean, std, var_name, hz: float) -> str:
    """nnf(phi) as LaTeX math: G/F/U with their windows in seconds, thresholds in the units of
    the original series, atoms tagged a, b, ... (as in the figure) when there is more than one."""
    n_atoms = len(atom_spans(phi))
    count = iter(LETTERS)

    def op(node, name):
        if node.unbound:
            return name
        a, b = window(node)
        end = r"\mathrm{end}" if b is None else f"{b / hz:.3g}"
        return f"{name}_{{[{a / hz:.3g},{end}]}}"

    def rec(node, top=False):
        if isinstance(node, Atom):
            text = (f"{var_name(node.var_index)} {'<' if node.lte else '>'} "
                    f"{atom_threshold(node, mean, std):.3g}")
            return f"\\overset{{{next(count)}}}{{({text})}}" if n_atoms > 1 else f"({text})"
        if isinstance(node, Not):       # only Not(Until) is left by nnf
            return f"\\neg({rec(node.child, top=True)})"
        if isinstance(node, (Globally, Eventually)):
            name = r"\mathbf{G}" if isinstance(node, Globally) else r"\mathbf{F}"
            return f"{op(node, name)}\\,{rec(node.child)}" if isinstance(node.child, Atom) \
                else f"{op(node, name)}\\,({rec(node.child, top=True)})"
        if isinstance(node, Until):
            until = op(node, r"\mathbf{U}")
            return f"({rec(node.left_child, top=True)})\\,{until}\\,({rec(node.right_child, top=True)})"
        conn = r"\wedge" if isinstance(node, And) else r"\vee"
        text = f"{rec(node.left_child)} {conn} {rec(node.right_child)}"
        return text if top else f"({text})"

    return rec(nnf(phi), top=True)


def _lines(ax, t, X, color, max_lines, rng, alpha, z):
    if len(X) > max_lines:
        X = X[rng.choice(len(X), max_lines, replace=False)]
    for x in X:
        ax.plot(t, x, color=color, linewidth=0.5, alpha=alpha, zorder=z)


def figure(literals, m, X_raw, own, i, k, pred, mean, std, dataset, max_lines, seed, row_height=ROW_HEIGHT):
    """The rule of series i of split own (predicted class k): see the module docstring."""
    info = DATASET_INFO[dataset]
    var_name = lambda v: label(info.var_names[v])
    spans = []
    for n, lit in enumerate(literals):
        phi = ir.to_stl([lit], m["formulas"], m["sigma"])
        atoms = atom_spans(phi)
        tags = LETTERS if len(atoms) > 1 else [""] * len(atoms)
        spans += [(f"{n + 1}{c}", atom, a, b) for (atom, a, b, _), c in zip(atoms, tags)]
    variables = sorted({atom.var_index for _, atom, _, _ in spans})
    T = X_raw["test"].shape[2]
    t = np.arange(T) / info.hz

    sat = ir.covered(literals, m["F_te"])
    keep = np.ones(len(sat), dtype=bool)
    if own == "test":
        keep[i] = False
    is_k = pred["test"] == k
    cls = m["classes"][k]
    groups = [[], [(sat & is_k & keep, CLASS_COLOR, 0.6, 1), (sat & ~is_k & keep, WRONG_COLOR, 0.9, 3)],
              [(~sat & ~is_k & keep, OTHER_COLOR, 0.6, 1), (sat & ~is_k & keep, WRONG_COLOR, 0.9, 3)]]
    n_wrong = int((sat & ~is_k & keep).sum())
    titles = [f"(a) {own} series {i}, predicted {cls}",
              f"(b) satisfy the rule: {int((sat & is_k & keep).sum())} {cls}, {n_wrong} other",
              f"(c) other classes: {n_wrong} {'satisfies' if n_wrong == 1 else 'satisfy'}, "
              f"{int((~sat & ~is_k & keep).sum())} not"]

    fig, axes = plt.subplots(len(variables), 3, figsize=(WIDTH, row_height * len(variables) + 0.45),
                             squeeze=False, sharex=True, sharey="row", constrained_layout=True)
    for r, (row, v) in enumerate(zip(axes, variables)):
        for col, ax in enumerate(row):
            rng = np.random.default_rng(seed + col)
            for mask, color, alpha, z in groups[col]:
                _lines(ax, t, X_raw["test"][mask, v], color, max_lines, rng, alpha, z)
            ax.plot(t, X_raw[own][i, v], color=INK, linewidth=1.3 if col == 0 else 0.9, zorder=4)
            for tag, atom, a, b in spans:
                if atom.var_index != v:
                    continue
                end = T - 1 if b is None else min(b, T - 1)
                thr = atom_threshold(atom, mean, std)
                ax.axvspan(a / info.hz, end / info.hz, color=INK, alpha=0.07, linewidth=0, zorder=0)
                ax.hlines(thr, a / info.hz, end / info.hz, color=INK, linestyle="--", linewidth=1.0, zorder=6)
                ax.annotate(f"$\\ell_{{{tag}}}$", (a / info.hz, thr), textcoords="offset points",
                            xytext=(2, -10 if atom.lte else 2), fontsize=8, zorder=7,
                            bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.85))
            ax.set_xlim(0, (T - 1) / info.hz)
            style_axis(ax)
            if r == 0:
                ax.set_title(titles[col], fontsize=8)
        row[0].set_ylabel(var_name(v))
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    handles = [Line2D([], [], color=INK, linewidth=1.3, label=f"{own} series {i}"),
               Line2D([], [], color=CLASS_COLOR, linewidth=1.0, label=f"predicted {cls}"),
               Line2D([], [], color=WRONG_COLOR, linewidth=1.0, label="predicted other, satisfies the rule"),
               Line2D([], [], color=OTHER_COLOR, linewidth=1.0, label="predicted other, does not"),
               Line2D([], [], color=INK, linestyle="--", linewidth=1.0, label="threshold over its span")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=7.5, handlelength=1.6,
               columnspacing=1.0)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="Epilepsy")
    p.add_argument("--indices", type=int, nargs="+", required=True, help="series to explain")
    p.add_argument("--split", choices=("train", "test"), default="test")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_formulas", type=int, default=10000)
    p.add_argument("--cache_dir", type=Path, default=Path("results/explain_series/models"))
    p.add_argument("--out_dir", type=Path, default=Path("results/case_study_paper"))
    p.add_argument("--max_lines", type=int, default=25, help="series drawn per group, at random")
    p.add_argument("--row_height", type=float, default=ROW_HEIGHT, help="inches per variable (row)")
    args = p.parse_args()
    if args.dataset not in DATASET_INFO:
        p.error(f"no variable names / sampling rate for {args.dataset} in pretty.DATASET_INFO")
    info = DATASET_INFO[args.dataset]

    X_tr, y_tr, X_te, y_te, mean, std = load_dataset(args.dataset, return_stats=True)
    m = get_model(args.dataset, args.seed, args.n_formulas, X_tr, y_tr, X_te, args.cache_dir, False)
    F = {"train": m["F_tr"], "test": m["F_te"]}
    y = {"train": y_tr, "test": y_te}
    pred = {s: ir.predict_indices(F[s], m["W"]) for s in F}
    X_raw = {s: X * std[None, :, None] + mean[None, :, None] for s, X in (("train", X_tr), ("test", X_te))}
    rcfg = ir.RuleConfig(n_max=NO_CAP)
    own = args.split
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for i in args.indices:
        if not 0 <= i < len(F[own]):
            p.error(f"index {i} not in 0..{len(F[own]) - 1} for the {own} split")
        x, k = F[own][i], int(pred[own][i])
        r = ir.explain_instance(x, m["W"], m["F_tr"], pred["train"], rcfg, exclude=i if own == "train" else None)
        lits = r["literals"] if r is not None else []
        head = f"{args.dataset} {own} series {i}: predicted {m['classes'][k]}, true {y[own][i]}"
        if not lits:
            print(f"\n{head}: empty rule, no figure")
            continue
        mt = ir.rule_metrics(ir.covered(lits, m["F_te"]), k, pred["test"], exclude=i if own == "test" else None)
        beta = margin_share(x, m["W"], sorted({j for j, _, _ in lits}))
        rule = [latex_literal(ir.to_stl([l], m["formulas"], m["sigma"]), mean, std,
                              lambda v: f"\\mathrm{{{info.var_names[v].replace('_', '}_{')}}}", info.hz)
                for l in lits]
        text = "\n".join([head,
                          f"literals {len(lits)}, precision {mt['precision']:.3f}, coverage {mt['coverage']:.3f}, "
                          f"beta {beta:.3f}",
                          "rule (LaTeX):",
                          "$" + r" \;\wedge\; ".join(rule) + "$",
                          "literals (LaTeX):",
                          *[f"$\\ell_{{{n + 1}}} = {s}$" for n, s in enumerate(rule)]])
        print("\n" + text)
        out = args.out_dir / f"{args.dataset}_{own}{i}"
        Path(f"{out}.txt").write_text(text + "\n")
        fig = figure(lits, m, X_raw, own, i, k, pred, mean, std, args.dataset, args.max_lines, args.seed,
                     args.row_height)
        for ext in ("pdf", "png"):
            fig.savefig(f"{out}.{ext}", dpi=200, facecolor="white")
        plt.close(fig)
        print(f"wrote {out}.{{pdf,png,txt}}")


if __name__ == "__main__":
    main()
