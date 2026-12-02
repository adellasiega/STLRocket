#!/usr/bin/env python
"""
Explains one series of a dataset with every instance method of scripts/run_instance_comparison.py
(same model, settings and explainers), to run locally:

  1. trains the model (formula bank and lasso, seed = --seed)
  2. prints how many weights are nonzero and how many formulae they select
  3. explains the series --index of --split with every method; by default no method has a length cap
  4. prints each explanation, as the STL formula of each of its literals (their conjunction is
     the rule) and as the simplified formula (same train series, can differ on others), and its
     metrics, which are those of the rule itself:
       precision  share of the test series satisfying the rule that the model predicts as k
       coverage   share of the test series predicted as k that satisfy the rule
                  (both leave out the explained series itself; precision is nan if no other
                  test series satisfies the rule)
       literals   number of literals (conjuncts) of the rule
       beta       share of the margin due to the rule's formulae (rule_analysis.margin_share)
       time       seconds to build the explanation

    python scripts/explain_series.py --dataset BasicMotions --index 0
"""
from __future__ import annotations

import argparse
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

NO_CAP = 1_000_000


def anchor_literals(explainer: Anchors, literals: list) -> list:
    """Anchors' predicates on quartile bins as literals (j, e, s) of instance_rules."""
    out = []
    for f, op, v in literals:
        j, t = int(explainer.S[f]), explainer.border(f, v)
        out.append((j, 1, t) if op == "geq" else (j, -1, float(np.nextafter(-t, -np.inf))))
    return out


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
    args = p.parse_args()

    # 1. model
    t = time.perf_counter()
    X_tr, y_tr, X_te, y_te = load_dataset(args.dataset)
    cfg = ExperimentConfig(dataset=args.dataset, n_formulas=args.n_formulas, depth_max=2, until_weight=0.0,
                           cv=3, cut_point=1.0, fit_intercept=False, base_seed=args.seed, device="cpu")
    formulas, F_tr, F_te, sigma = build_formula_bank(X_tr, X_te, y_tr, cfg, args.seed)
    model = train_classifier(F_tr, y_tr, cfg, seed=args.seed)
    W = ir.model_logits_matrix(model)
    classes = model.classes_
    F, y = {"train": F_tr, "test": F_te}, {"train": y_tr, "test": y_te}
    pred = {s: ir.predict_indices(F[s], W) for s in F}
    S = np.flatnonzero(np.any(W != 0, axis=0))
    print(f"{args.dataset}: {len(X_tr)} train and {len(X_te)} test series, {len(classes)} classes "
          f"(model trained in {time.perf_counter() - t:.1f} s)")
    print("balanced accuracy: " + ", ".join(
        f"{s} {balanced_accuracy_score(y[s], classes[pred[s]]):.3f}" for s in F))

    # 2. nonzero weights
    coef = np.atleast_2d(model.coef_)
    print(f"nonzero weights: {np.count_nonzero(coef)} of {coef.size} "
          f"({len(S)} of {coef.shape[1]} formulae selected)")
    if len(S) == 0:
        print("empty model: nothing to explain")
        return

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
    rows = []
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
        if r.get("smote_failed"):
            print("(LUX's SMOTE step failed)")
        if method not in ("lore", "lux") or r["k"] == k:
            print(f"rule for class {classes[k]}:" + ("" if literals else " true (empty rule)"))
        else:   # a surrogate tree may disagree with the model on the series: not a valid explanation
            print(f"rule for class {classes[r['k']]} (its tree); the model predicts {classes[k]}, "
                  f"and the rule is scored for {classes[k]}:" + ("" if literals else " true (empty rule)"))
        for lit in literals:
            print(f"  and {ir.to_stl([lit], formulas, sigma)}")
        if literals:
            print(f"simplified: {ir.rule_formula(literals, formulas, sigma, X_tr)}")
        m = ir.rule_metrics(ir.covered(literals, F_te), k, pred["test"], exclude=i if own == "test" else None)
        js = sorted({j for j, _, _ in literals})
        rows.append({"method": method, "precision": m["precision"], "coverage": m["coverage"],
                     "literals": len(literals), "beta": margin_share(x, W, js) if js else np.nan, "time_s": secs})
    table = pd.DataFrame(rows, columns=["method", "precision", "coverage", "literals", "beta", "time_s"])
    print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
