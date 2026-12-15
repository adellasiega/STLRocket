#!/usr/bin/env python
"""
Case study of the explanations on datasets with intuitive classes (paper, case study): what the
rules say, whether they are readable, and whether what they say is true of the data.

    python scripts/case_study.py [--datasets BasicMotions Epilepsy] [--run 0]

Reads the runs of scripts/run_explanations.py (results/explanations_v4/<dataset>/run<r>/), rebuilds
the model and the rules from what they saved, and writes to results/case_study/:
  <dataset>_instances.pdf/.png one correctly classified test series per class and one
                               misclassified: per literal of its rule, the robustness of the
                               formula on the train series by predicted class, the explained
                               series and the cut
  <dataset>_readability.csv    size, depth, atoms, variables and temporal operators of the test
                               instance rules
  <dataset>_variables.pdf/.png share of the test instance rules of each predicted class that
                               read each variable
All metrics are w.r.t. the classes predicted by the model.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aeon.datasets import load_classification

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_comparison import INK, INK_2, style_axis  # also sets the paper's rcParams
from stlrocket.data import load_dataset
from stlrocket.features import extract_features
from stlrocket import instance_rules as ir
from experiment_lib.rule_variants import VariantConfig
from stlrocket.pretty import DATASET_INFO, atom_spans, formula_stats

CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def label(name: str) -> str:
    """Variable name as math text (the paper font has no '_' in text mode): acc_x -> acc$_x$."""
    base, _, sub = name.partition("_")
    return f"$\\mathrm{{{base}}}_{{{sub}}}$" if sub else name


# ---------------------------------------------------------------- loading
def load_run(res_dir: Path, dataset: str, run: int) -> dict:
    """Everything of one run of run_explanations.py, with the model and the rules rebuilt."""
    d = res_dir / dataset / f"run{run}"
    cfg = json.loads((d / "config.json").read_text())
    model = json.loads((d / "model.json").read_text())
    with gzip.open(d / "formulas.pkl.gz", "rb") as f:
        formulas = pickle.load(f)
    sigma = np.load(d / "bank_stats.npz")["sigma"]
    X_tr, y_tr, X_te, y_te, mean, std = load_dataset(dataset, return_stats=True)
    classes = np.array(model["classes"])
    S = np.array(model["selected"], dtype=int)
    W = np.zeros((len(classes), len(formulas)))
    W[:, S] = np.array(model["weights"])
    # Features of the selected formulae only (the others have zero weight and never enter a rule).
    # The stored formulae are already centred: x_j = rho(phi_j) / sigma_j.
    F = {}
    for s, X in (("train", X_tr), ("test", X_te)):
        F[s] = np.zeros((len(X), len(formulas)), dtype=np.float32)
        if len(S):
            F[s][:, S] = extract_features(X, [formulas[j] for j in S]) / sigma[S]
    pred = {s: ir.predict_indices(F[s], W) for s in F}
    index = {c: i for i, c in enumerate(classes)}
    true = {"train": np.array([index[str(c)] for c in y_tr]), "test": np.array([index[str(c)] for c in y_te])}
    rules = {s: pd.read_csv(d / f"rules_{s}.csv") for s in ("train", "test")}
    for s in rules:
        rules[s]["literals"] = rules[s]["literals"].map(lambda x: [tuple(l) for l in json.loads(x)])
    # configs of older runs also hold settings since removed (n_max, min_new_share): drop them
    fields = {f.name for f in dataclasses.fields(VariantConfig)}
    rcfg = VariantConfig(**{key: v for key, v in cfg["rules"].items() if key in fields})
    # The saved accuracy must be reproduced, or the rebuilt model is not the one explained
    acc = float((pred["test"] == true["test"]).mean())
    assert abs(acc - model["accuracy"]["test"]) < 1e-9, (acc, model["accuracy"]["test"])
    X_raw = {s: load_classification(dataset, split=s.upper())[0] for s in ("train", "test")}
    return dict(dataset=dataset, run=run, dir=d, classes=classes, formulas=formulas, sigma=sigma, W=W, S=S,
                X={"train": X_tr, "test": X_te}, X_raw=X_raw, mean=mean, std=std, F=F, pred=pred, true=true,
                rules=rules, info=DATASET_INFO[dataset], rcfg=rcfg)


# ---------------------------------------------------------------- 1. instance figure
def pick_instances(r: dict) -> list[int]:
    """First correctly classified test series of each predicted class, then the first
    misclassified one, among those with a rule."""
    rt = r["rules"]["test"]
    has = rt.n_literals.values > 0
    ok = r["pred"]["test"] == r["true"]["test"]
    picks = [int(np.flatnonzero(has & ok & (r["pred"]["test"] == k))[0])
             for k in np.unique(r["pred"]["test"]) if (has & ok & (r["pred"]["test"] == k)).any()]
    wrong = np.flatnonzero(has & ~ok)
    return picks + ([int(wrong[0])] if len(wrong) else [])


def instance_figure(r: dict, out: Path):
    picks = pick_instances(r)
    rt = r["rules"]["test"]
    ncols = int(rt.n_literals.iloc[picks].max())
    fig, axes = plt.subplots(len(picks), ncols, figsize=(2.6 * ncols, 1.9 * len(picks)), squeeze=False,
                             constrained_layout=True)
    lines = []
    for row, i in zip(axes, picks):
        lits, k = rt.literals.iloc[i], int(rt.k.iloc[i])
        phi = ir.to_stl(lits, r["formulas"], r["sigma"])
        tag = "" if r["pred"]["test"][i] == r["true"]["test"][i] else f", true {r['classes'][r['true']['test'][i]]}"
        lines.append(f"test series {i} (predicted {r['classes'][k]}{tag}): {phi}")
        for ax, (j, e, s) in zip(row, lits):
            rho_tr = r["F"]["train"][:, j] * r["sigma"][j]
            for c in np.unique(r["pred"]["train"]):
                y = rho_tr[r["pred"]["train"] == c]
                ax.scatter(y, np.full(len(y), c) + np.random.default_rng(c).uniform(-0.2, 0.2, len(y)), s=8,
                           color=CLASS_COLORS[c % len(CLASS_COLORS)], linewidths=0, alpha=0.8)
            cut = e * s * r["sigma"][j]
            ax.axvline(cut, color=INK, linestyle="--", linewidth=0.9)
            ax.axvline(0, color=INK_2, linewidth=0.5)
            ax.plot(r["F"]["test"][i, j] * r["sigma"][j], k, marker="*", markersize=11, color=INK,
                    markeredgecolor="white", linestyle="none", zorder=5)
            ax.set_yticks(range(len(r["classes"])), r["classes"], fontsize=8)
            ax.set_title(f"series {i}: $\\rho(\\varphi_{{{j}}}) {'>' if e > 0 else '<'} {cut:.2f}$", fontsize=9)
            style_axis(ax)
        for ax in row[len(lits):]:
            ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(r"robustness $\rho(\varphi_j, \tau)$")
    Path(f"{out}_instances.txt").write_text("\n".join(lines) + "\n")
    return fig


# ---------------------------------------------------------------- 2-3. readability and variables
def readability(r: dict, out: Path) -> pd.DataFrame:
    rt = r["rules"]["test"]
    rows = []
    for row in rt[rt.n_literals > 0].itertuples():
        phi = ir.to_stl(row.literals, r["formulas"], r["sigma"])
        rows.append({"kind": "instance", "class": r["classes"][row.k], "literals": row.n_literals,
                     "vars": sorted({a.var_index for a, *_ in atom_spans(phi)}),
                     **formula_stats(phi)})
    df = pd.DataFrame(rows)
    df.drop(columns="vars").to_csv(f"{out}_readability.csv", index=False)
    return df


def variables_figure(r: dict, read: pd.DataFrame):
    inst = read[read.kind == "instance"]
    names = r["info"].var_names
    share = np.array([[np.mean([v in vs for vs in inst[inst["class"] == c].vars]) for v in range(len(names))]
                      for c in r["classes"]])
    fig, ax = plt.subplots(figsize=(0.8 * len(names) + 1.8, 0.45 * len(r["classes"]) + 1.0), constrained_layout=True)
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (a, b), v in np.ndenumerate(share):
        ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(names)), [label(n) for n in names])
    ax.set_yticks(range(len(r["classes"])), r["classes"])
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, label="share of test rules")
    return fig


def save(fig, path: str):
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}.{{pdf,png}}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["BasicMotions", "Epilepsy"])
    ap.add_argument("--run", type=int, default=0, help="run shown in the tables and figures")
    ap.add_argument("--res_dir", default="results/explanations_v4")
    ap.add_argument("--out_dir", default="results/case_study")
    args = ap.parse_args()
    res_dir, out_dir = Path(args.res_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 120)

    for dataset in args.datasets:
        out = out_dir / dataset
        r = load_run(res_dir, dataset, args.run)
        print(f"\n===== {dataset} run {args.run}: {len(r['S'])} formulae selected")
        save(instance_figure(r, out), f"{out}_instances")
        print(Path(f"{out}_instances.txt").read_text())
        read = readability(r, out)
        print(read.groupby("kind")[["literals", "size", "depth", "atoms", "variables"]]
              .describe().T.round(2).to_string())
        save(variables_figure(r, read), f"{out}_variables")


if __name__ == "__main__":
    main()
