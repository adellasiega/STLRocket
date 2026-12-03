#!/usr/bin/env python
"""
Explains one series of a dataset with every instance method of scripts/run_instance_comparison.py
(same model, settings and explainers), to run locally:

  1. trains the model (formula bank and lasso, seed = --seed), or loads it from --cache_dir if it
     was trained before with the same dataset, seed and --n_formulas (--retrain: train again)
  2. prints how many weights are nonzero and how many formulae they select
  3. explains the series --index of --split with every method; by default no method has a length cap
  4. prints each explanation, as the STL formula of each of its literals (their conjunction is
     the rule) and as the simplified formula (same train series, can differ on others), both with
     the negations pushed down to the atoms (pretty.nnf, same robustness), and its
     metrics, which are those of the rule itself:
       precision  share of the test series satisfying the rule that the model predicts as k
       coverage   share of the test series predicted as k that satisfy the rule
                  (both leave out the explained series itself; precision is nan if no other
                  test series satisfies the rule)
       literals   number of literals (conjuncts) of the rule
       beta       share of the margin due to the rule's formulae (rule_analysis.margin_share)
       time       seconds to build the explanation
  5. if STLRocket explains the series, draws its rule in the units of the original series, one
     row per variable the rule reads (plot_rule): the explained series, the test series that
     satisfy the rule and the test series the model predicts as another class

    python scripts/explain_series.py --dataset BasicMotions --index 0

The cache keeps the selected formulae only (their features, scales and weights): the others have
zero weight and enter no explanation. Formula indices printed by the script are those of the bank.
"""
from __future__ import annotations

import argparse
import gzip
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_instance_comparison import METHODS, Anchors, Lore, Lux
from baselines.explanation.abductive import MarginalSampler, axp, inflated_axp, probabilistic_inflated_axp
from experiment_lib.rule_analysis import margin_share
from stlrocket import instance_rules as ir
from stlrocket.classifier import train_classifier
from stlrocket.config import ExperimentConfig
from stlrocket.data import load_dataset
from stlrocket.features import build_formula_bank
from stlrocket.features import _children
from stlrocket.pretty import DATASET_INFO, atom_spans, atom_threshold, nnf, window
from torcheck.stl import And, Atom, Eventually, Globally, Not, Until

NO_CAP = 1_000_000
CLASS_COLOR, OTHER_COLOR, WRONG_COLOR, INK = "#2a78d6", "#bdbdbd", "#d62728", "#000000"


def anchor_literals(explainer: Anchors, literals: list) -> list:
    """Anchors' predicates on quartile bins as literals (j, e, s) of instance_rules."""
    out = []
    for f, op, v in literals:
        j, t = int(explainer.S[f]), explainer.border(f, v)
        out.append((j, 1, t) if op == "geq" else (j, -1, float(np.nextafter(-t, -np.inf))))
    return out


def get_model(dataset: str, seed: int, n_formulas: int, X_tr, y_tr, X_te, cache_dir: Path, retrain: bool) -> dict:
    """The model restricted to its selected formulae: formulas, F_tr, F_te, sigma, W (columns of
    the selected formulae S, in bank order), classes, S, n_nonzero, coef_size, n_bank. Loaded from
    cache_dir if present (and not retrain), else trained and saved there."""
    path = cache_dir / f"{dataset}_seed{seed}_M{n_formulas}.pkl.gz"
    if path.exists() and not retrain:
        with gzip.open(path, "rb") as f:
            m = pickle.load(f)
        print(f"model loaded from {path}")
        return m
    t = time.perf_counter()
    cfg = ExperimentConfig(dataset=dataset, n_formulas=n_formulas, depth_max=2, until_weight=0.0,
                           cv=3, cut_point=1.0, fit_intercept=False, base_seed=seed, device="cpu")
    formulas, F_tr, F_te, sigma = build_formula_bank(X_tr, X_te, y_tr, cfg, seed)
    model = train_classifier(F_tr, y_tr, cfg, seed=seed)
    W = ir.model_logits_matrix(model)
    S = np.flatnonzero(np.any(W != 0, axis=0))
    coef = np.atleast_2d(model.coef_)
    m = {"formulas": [formulas[j] for j in S], "F_tr": F_tr[:, S], "F_te": F_te[:, S], "sigma": sigma[S],
         "W": W[:, S], "classes": model.classes_, "S": S, "n_nonzero": int(np.count_nonzero(coef)),
         "coef_size": int(coef.size), "n_bank": len(formulas)}
    print(f"model trained in {time.perf_counter() - t:.1f} s")
    cache_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        pickle.dump(m, f)
    print(f"model saved to {path}")
    return m


def atom_operators(phi) -> list[str]:
    """For every atom of nnf(phi), in the order of atom_spans, the temporal operators above it
    from the outermost (G always, F eventually, U until; '' if none)."""
    out = []

    def rec(node, ops):
        if isinstance(node, Atom):
            out.append(ops)
            return
        if isinstance(node, (Globally, Eventually, Until)):
            ops += "G" if isinstance(node, Globally) else "F" if isinstance(node, Eventually) else "U"
        for c in _children(node):
            rec(c, ops)

    rec(nnf(phi), "")
    return out


def literal_caption(phi, mean, std, var_name) -> str:
    """nnf(phi) in the units of the original series: G always, F eventually, U until, with their
    windows in time steps ('end': to the end of the series), and/or as ∧/∨. Atoms are named
    a, b, ... in the order of atom_spans when there is more than one, as in the figure."""
    n_atoms = len(atom_spans(phi))
    count = iter("abcdefghijklmnopqrstuvwxyz")

    def op(node, name):
        a, b = window(node)
        return name if node.unbound else f"{name}[{a},{'end' if b is None else b}]"

    def rec(node, top=False):
        if isinstance(node, Atom):
            tag = f"{next(count)}: " if n_atoms > 1 else ""
            return f"{tag}{var_name(node.var_index)} {'<' if node.lte else '>'} {atom_threshold(node, mean, std):.3g}"
        if isinstance(node, Not):       # only Not(Until) is left by nnf
            return f"¬({rec(node.child, top=True)})"
        if isinstance(node, (Globally, Eventually)):
            return f"{op(node, 'G' if isinstance(node, Globally) else 'F')} ({rec(node.child, top=True)})"
        if isinstance(node, Until):
            return f"({rec(node.left_child, top=True)}) {op(node, 'U')} ({rec(node.right_child, top=True)})"
        text = f"{rec(node.left_child)} {'∧' if isinstance(node, And) else '∨'} {rec(node.right_child)}"
        return text if top else f"({text})"

    return rec(nnf(phi), top=True)


def _lines(ax, X, color, max_lines, rng, lw=0.6, alpha=0.6, z=1):
    """At most max_lines rows of X (drawn at random), as lines."""
    if len(X) > max_lines:
        X = X[rng.choice(len(X), max_lines, replace=False)]
    for x in X:
        ax.plot(x, color=color, linewidth=lw, alpha=alpha, zorder=z)


def plot_rule(path: Path, literals, m: dict, X: dict, mean, std, pred: dict, own: str, i: int, k: int,
              dataset: str, max_lines: int, seed: int, show: bool):
    """STLRocket's rule in the units of the original series, one row per variable it reads, three
    columns: (a) the explained series; (b) the test series satisfying the rule, predicted as k
    (blue) or not (red); (c) the test series predicted as another class, satisfying the rule
    (red) or not (grey). The explained series is in black in every panel; with more than
    max_lines series a group shows max_lines of them, drawn at random.
    Each atom of a literal (formula in negation normal form) is the dashed line of its threshold
    over the time steps it can be read on (shaded), marked with the literal it belongs to and the
    temporal operators above it (G: beyond the line at every step of the span, F: at some step):
    a reading aid, since and/or between atoms decide which of them must hold. When a literal has
    more than one atom they are named a, b, ... (l1a, l1b), and the caption under the figure gives
    every literal with its and/or (literal_caption), in the units of the original series."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = DATASET_INFO[dataset].var_names if dataset in DATASET_INFO else None
    var_name = (lambda v: names[v]) if names else (lambda v: f"x{v}")
    spans, captions = [], []
    for n, lit in enumerate(literals):
        phi = ir.to_stl([lit], m["formulas"], m["sigma"])
        atoms = list(zip(atom_spans(phi), atom_operators(phi)))
        letters = "abcdefghijklmnopqrstuvwxyz" if len(atoms) > 1 else [""] * len(atoms)
        spans += [(f"{n + 1}{c}", atom, a, b, ops) for ((atom, a, b, _), ops), c in zip(atoms, letters)]
        captions.append(f"$\\ell_{{{n + 1}}}$ = {literal_caption(phi, mean, std, var_name)}")
    variables = sorted({atom.var_index for _, atom, _, _, _ in spans})
    raw = {s: X[s] * std[None, :, None] + mean[None, :, None] for s in X}
    T = raw["test"].shape[2]
    sat = ir.covered(literals, m["F_te"])
    keep = np.ones(len(sat), dtype=bool)
    if own == "test":
        keep[i] = False                     # the explained series is drawn on its own
    is_k = pred["test"] == k
    groups = [(sat & is_k & keep, CLASS_COLOR), (sat & ~is_k & keep, WRONG_COLOR)]
    others = [(~sat & ~is_k & keep, OTHER_COLOR), (sat & ~is_k & keep, WRONG_COLOR)]
    classes = m["classes"]
    titles = [f"{own} series {i}, predicted {classes[k]}",
              f"test series satisfying the rule: {int((sat & keep).sum())}\n"
              f"predicted {classes[k]} (blue) {int((sat & is_k & keep).sum())}, "
              f"other (red) {int((sat & ~is_k & keep).sum())}",
              f"test series predicted as another class: {int((~is_k & keep).sum())}\n"
              f"satisfying the rule (red) {int((sat & ~is_k & keep).sum())}, "
              f"not (grey) {int((~sat & ~is_k & keep).sum())}"]

    fig, axes = plt.subplots(len(variables), 3, figsize=(15, 2.6 * len(variables) + 0.8),
                             squeeze=False, sharex=True, sharey="row", constrained_layout=True)
    for r, (row, v) in enumerate(zip(axes, variables)):
        for col, ax in enumerate(row):
            rng = np.random.default_rng(seed + col)
            for mask, color in ([] if col == 0 else groups if col == 1 else others):
                _lines(ax, raw["test"][mask, v], color, max_lines, rng, alpha=0.9 if color == WRONG_COLOR else 0.6,
                       z=3 if color == WRONG_COLOR else 1)
            ax.plot(raw[own][i, v], color=INK, linewidth=1.6 if col == 0 else 1.0, zorder=4)
            for tag, atom, a, b, ops in spans:
                if atom.var_index != v:
                    continue
                end = T - 1 if b is None else min(b, T - 1)
                thr = atom_threshold(atom, mean, std)
                ax.axvspan(a, end, color=INK, alpha=0.06, linewidth=0, zorder=0)
                ax.hlines(thr, a, end, color=INK, linestyle="--", linewidth=1.1, zorder=7)
                ax.annotate(f"$\\ell_{{{tag}}}$: {ops} {'<' if atom.lte else '>'} {thr:.3g}", (a, thr),
                            textcoords="offset points", xytext=(2, 3), fontsize=8, zorder=6,
                            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
            ax.grid(linewidth=0.3, alpha=0.5)
            if r == 0:
                ax.set_title(titles[col], fontsize=9)
        row[0].set_ylabel(var_name(v))
    for ax in axes[-1]:
        ax.set_xlabel("time step")
    fig.supxlabel("rule = " + " ∧ ".join(f"$\\ell_{{{n + 1}}}$" for n in range(len(literals))) + "\n"
                  + "\n".join(captions), x=0.01, ha="left", fontsize=9)
    fig.suptitle(f"{dataset}: STLRocket rule of {own} series {i} ({len(literals)} literals, "
                 f"thresholds in original units)", fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"\nfigure saved to {path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--index", type=int, default=0, help="series to explain")
    p.add_argument("--split", choices=("train", "test"), default="test", help="split of the series")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_formulas", type=int, default=10000)
    p.add_argument("--n_max", type=int, default=NO_CAP,
                   help="max literals (ours), predicates (Anchors), tree depth (LUX); default: no cap")
    p.add_argument("--anchor_timeout", type=float, default=300.0)
    p.add_argument("--lore_timeout", type=float, default=600.0)
    p.add_argument("--lux_timeout", type=float, default=900.0)
    p.add_argument("--cache_dir", type=Path, default=Path("results/explain_series/models"))
    p.add_argument("--retrain", action="store_true", help="train the model even if it is in --cache_dir")
    p.add_argument("--plot", type=Path, default=None,
                   help="figure of STLRocket's rule (default results/explain_series/<dataset>_<split><index>.png)")
    p.add_argument("--max_lines", type=int, default=40, help="series drawn per group in the figure")
    p.add_argument("--show", action="store_true", help="also open the figure in a window")
    args = p.parse_args()

    # 1. model
    X_tr, y_tr, X_te, y_te, mean, std = load_dataset(args.dataset, return_stats=True)
    m = get_model(args.dataset, args.seed, args.n_formulas, X_tr, y_tr, X_te, args.cache_dir, args.retrain)
    formulas, F_tr, F_te, sigma, W, classes = (m[key] for key in ("formulas", "F_tr", "F_te", "sigma", "W", "classes"))
    X, F, y = {"train": X_tr, "test": X_te}, {"train": F_tr, "test": F_te}, {"train": y_tr, "test": y_te}
    pred = {s: ir.predict_indices(F[s], W) for s in F}
    print(f"{args.dataset}: {len(X_tr)} train and {len(X_te)} test series, {len(classes)} classes")
    print("balanced accuracy: " + ", ".join(
        f"{s} {balanced_accuracy_score(y[s], classes[pred[s]]):.3f}" for s in F))

    # 2. nonzero weights
    print(f"nonzero weights: {m['n_nonzero']} of {m['coef_size']} "
          f"({len(m['S'])} of {m['n_bank']} formulae selected)")
    if len(m["S"]) == 0:
        print("empty model: nothing to explain")
        return
    S = np.arange(len(m["S"]))      # every cached formula is selected

    # 3. explanations
    own, i = args.split, args.index
    if not 0 <= i < len(F[own]):
        p.error(f"--index must be in 0..{len(F[own]) - 1} for the {own} split")
    x, k = F[own][i], int(pred[own][i])
    print(f"\n{own} series {i}: predicted {classes[k]}, true {y[own][i]}")
    rcfg = ir.RuleConfig(n_max=args.n_max)
    seed = args.seed * 1_000_003 + i + (0 if own == "train" else 500_009)
    lo, hi = F_tr.min(axis=0), F_tr.max(axis=0)
    acfg = {"threshold": 0.95, "delta": 0.1, "tau": 0.15, "batch_size": 100, "beam_size": 4,
            "n_max": args.n_max, "timeout": args.anchor_timeout}
    explainers = {}   # built before timing: shared by all series in the experiments
    if "anchors" in args.methods:
        explainers["anchors"] = Anchors(F_tr, W, S, classes, acfg)
    if "lore" in args.methods:
        explainers["lore"] = Lore(F_tr, W, S, pred["train"], {"timeout": args.lore_timeout})
    if "lux" in args.methods:
        explainers["lux"] = Lux(F_tr, W, S, pred["train"], {
            "timeout": args.lux_timeout, "neighborhood_size": 0.1, "max_depth": args.n_max})
    sampler = MarginalSampler(F_tr, W, 2000) if "piaxp" in args.methods else None

    def explain(method: str):
        if method == "stlrocket":
            return ir.explain_instance(x, W, F_tr, pred["train"], rcfg, exclude=i if own == "train" else None)
        if method == "axp":
            return axp(x, W, lo, hi)
        if method == "iaxp":
            return inflated_axp(x, W, lo, hi)
        if method == "piaxp":
            return probabilistic_inflated_axp(x, W, lo, hi, sampler, delta=0.95, seed=seed)
        return explainers[method].explain(x, seed)

    # 4. explanations and metrics
    rows, ours = [], None
    for method in args.methods:
        t = time.perf_counter()
        r = explain(method)
        secs = time.perf_counter() - t
        print(f"\n== {method}")
        if r is None or r.get("sufficient") is False:
            print("no explanation" + (" (timeout)" if r is None else ""))
            rows.append({"method": method, "time_s": secs})
            continue
        literals = anchor_literals(explainers[method], r["literals"]) if method == "anchors" else r["literals"]
        if method == "stlrocket":
            ours = literals
        if r.get("smote_failed"):
            print("(LUX's SMOTE step failed)")
        if method not in ("lore", "lux") or r["k"] == k:
            print(f"rule for class {classes[k]}:" + ("" if literals else " true (empty rule)"))
        else:   # a surrogate tree may disagree with the model on the series: not a valid explanation
            print(f"rule for class {classes[r['k']]} (its tree); the model predicts {classes[k]}, "
                  f"and the rule is scored for {classes[k]}:" + ("" if literals else " true (empty rule)"))
        for lit in literals:
            print(f"  and [phi_{m['S'][lit[0]]}] {nnf(ir.to_stl([lit], formulas, sigma))}")
        if literals:
            print(f"simplified: {nnf(ir.rule_formula(literals, formulas, sigma, X_tr))}")
        mt = ir.rule_metrics(ir.covered(literals, F_te), k, pred["test"], exclude=i if own == "test" else None)
        js = sorted({j for j, _, _ in literals})
        rows.append({"method": method, "precision": mt["precision"], "coverage": mt["coverage"],
                     "literals": len(literals), "beta": margin_share(x, W, js) if js else np.nan, "time_s": secs})
    table = pd.DataFrame(rows, columns=["method", "precision", "coverage", "literals", "beta", "time_s"])
    print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 5. figure of STLRocket's rule
    if ours:
        path = args.plot or Path(f"results/explain_series/{args.dataset}_{own}{i}.png")
        plot_rule(path, ours, m, X, mean, std, pred, own, i, k, args.dataset, args.max_lines, args.seed, args.show)


if __name__ == "__main__":
    main()
