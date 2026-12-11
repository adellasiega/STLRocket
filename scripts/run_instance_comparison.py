#!/usr/bin/env python
"""
Instance and global explanations of STLRocket (stlrocket/instance_rules.py, paper Section
"Explanations") against other explainers of the same classifier, on the official train/test split.

The formula bank and the lasso are built on train as in scripts/run_explanations.py (same
settings and seed = base_seed + run, hence the same model). Every explainer works on the same
features, the formulae selected by the classifier (the only ones it reads), and every
explanation is a conjunction of thresholds on their robustness, i.e. an STL formula.

Instance explanations (one per explained series):
  stlrocket  ours: counts train series and maximises the Wilson lower bound, at most --n_max literals
  axp        the exact subset-minimal abductive explanation on the box of the train values of
             the selected formulae, as literals (abductive.axp): sufficient for the prediction on
             the whole box, whatever its length
  iaxp       the inflated AXp (abductive.inflated_axp): the bounds of axp widened as far as possible
  piaxp      the probabilistic inflated AXp (abductive.probabilistic_inflated_axp): literals that keep
             the prediction with probability >= --piaxp_delta, estimated with --piaxp_samples draws
             from the product of the train marginals of the selected formulae; with several
             --piaxp_delta values, one method piaxp@<delta> per value (same draws for all)
  lore       LORE (Guidotti et al. 2018; package lore_sa, TabularGeneticGeneratorLore with its
             defaults): the root-to-leaf path of the series in a decision tree fitted to a
             genetic neighbourhood of 1000 synthetic samples
  lux        LUX (Bobek and Nalepa 2025; package lux-explainer, LUX with its defaults but at most
             --n_max levels and axis-parallel splits): the path of the series in an uncertain
             decision tree fitted to itself and its nearest train series of each class, oversampled
             with SMOTE (when LUX can) and with SHAP-based samples
  anchors   Anchors (Ribeiro et al. 2018; package anchor-exp, AnchorTabularExplainer with its
             default quartile discretizer), at most --n_max predicates and threshold
             --anchor_threshold on its estimated precision
Parameter sweeps: several values of --confidence (ours' alpha), --piaxp_delta or --anchor_threshold
(Anchors' tau) give one method per value, stlrocket@<alpha>, piaxp@<delta>, anchors@<tau>, on the
same model and explained series (scripts/plot_pr_sweep.py). --splits test explains only the test
series (no global explanations).
Global explanations, per class predicted on train:
  <instance method>  the greedy cover (instance_rules.select_disjuncts, --min_new_share) of the
                     method's explanations of the train series, made distinct by covered set
                     (shorter, then more TP)
  tree, ripper       global surrogates trained on the model's predictions (baselines.explanation.surrogates)

    python scripts/run_instance_comparison.py --datasets ERing --runs 0 1

Every method explains the same series: all those of each split, or a random --max_explained of
them, in a random order drawn once per run (LORE, LUX and Anchors the first ones). LORE, LUX and Anchors run in --n_jobs processes; a series
one of them has not explained within its timeout (--lore_timeout, --lux_timeout, --anchor_timeout) is recorded
with status "timeout", and after --max_timeouts consecutive timeouts the method stops for the run
(status "skipped" for the remaining series). Every rule is evaluated exactly on train and test as
the mask of the series satisfying it, and scored w.r.t. the classes predicted by the model
(rule_metrics; the explained series is left out of its own split). Global explanations are
scored on test per class predicted on train (a class without rules has F1 0); those from
instance explanations from every explained train series (subset "all") and, for comparison on
the same series, from those LORE, LUX and Anchors attempted (subsets "lore", "lux", "anchors"). On the
largest models LORE, LUX and Anchors explain only the first --sampled_max_explained series per split.

Written to OUT_DIR, one set of files per dataset and run (prefix <dataset>_run<r>):
  .instances.csv.gz  one row per (method, split, explained series): status, rule, length,
                     counts, precision and coverage on train and test, time; Anchors also its own
                     precision and coverage estimates, LORE its fidelity on its neighbourhood
                     and the class of its rule (rule_class, that of its surrogate tree: every rule
                     is scored for the model's class), LUX the confidence of its leaf (est_precision)
                     and the class of its rule and whether its SMOTE step failed (smote_failed), all three the number of classifier calls; AXp its
                     size in features (n_features); beta, the margin share of the rule's formulae
                     (rule_analysis.margin_share; nan for an empty rule or a tied top logit)
  .global.csv        one row per (method, subset, class): rules, literals, precision, coverage
                     and F1 on test
  .summary.csv       one row per method: headline means
  .done.json         settings, model, surrogates and status; written last, so it marks the run
                     as complete

Runs whose .done.json exists are skipped, so a resubmitted job only redoes unfinished runs.
With --add METHOD ..., complete runs are instead extended with those methods only: the model is
rebuilt (same seed; checked against .done.json), the series of .done.json are explained by the
added methods, and their rows are merged into the run's files (global explanations of subsets
"lore" and "anchors" from the train series those methods attempted, read from .instances.csv.gz);
surrogates are not refitted. Runs that are not complete, or already have the methods, are skipped.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_explanation_ablation import f1
from stlrocket.config import ExperimentConfig
from stlrocket.data import load_dataset
from stlrocket.features import build_formula_bank
from stlrocket.classifier import train_classifier
from stlrocket import instance_rules as ir
from baselines.explanation.abductive import MarginalSampler, axp, inflated_axp, probabilistic_inflated_axp
from baselines.explanation.surrogates import ripper_surrogate, tree_surrogate
from experiment_lib.rule_analysis import margin_share

SPLITS = ("train", "test")
METHODS = ("stlrocket", "axp", "iaxp", "piaxp", "lore", "lux", "anchors")
SAMPLED = ("lore", "lux", "anchors")   # run in worker processes, with a timeout
SURROGATES = ("tree", "ripper")


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout


def with_timeout(seconds: float, fn, *args):
    """fn(*args), or None after `seconds`. SIGALRM interrupts it between two Python bytecodes,
    so at most one numpy call late, and again every second, as LUX's bare excepts swallow it."""
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds, 1.0)
    try:
        return fn(*args)
    except Timeout:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Anchors:
    """Anchors on the selected features S of the classifier W, run as
    AnchorTabularExplainer.explain_instance does, but keeping the predicates: each is
    (f, op, v) on the quartile bin of feature S[f], 'leq' bin <= v or 'geq' bin > v
    (bin = number of quartile borders below the value, lime's np.searchsorted)."""

    def __init__(self, F_tr, W, S, classes, cfg: dict):
        from anchor.anchor_tabular import AnchorTabularExplainer
        self.S, self.WS, self.cfg = S, W[:, S], cfg
        self.explainer = AnchorTabularExplainer([str(c) for c in classes], [f"phi_{j}" for j in S], F_tr[:, S])
        self.n_calls = 0

    def predict(self, Z) -> np.ndarray:
        Z = np.asarray(Z)
        self.n_calls += len(Z)
        return np.argmax(Z @ self.WS.T, axis=1)

    def bins(self, F: np.ndarray) -> np.ndarray:
        return self.explainer.disc.discretize(F[:, self.S])

    def border(self, f: int, v: int) -> float:
        """Upper border of quartile bin v of feature S[f], in feature units."""
        return float(self.explainer.disc.lambdas[f].__defaults__[0][v])

    def explain(self, x: np.ndarray, seed: int) -> dict | None:
        from anchor.anchor_base import AnchorBaseBeam
        np.random.seed(seed)    # anchor-exp samples with the global numpy stream
        sample_fn, mapping = self.explainer.get_sample_fn(x[self.S], self.predict)

        def sample_int8(present, n, compute_labels=True):
            # anchor_beam preallocates batch_size * 10^4 rows of samples: the 0/1 indicators as
            # int8, and no raw samples (float64, only used for the examples it returns)
            raw, data, labels = sample_fn(present, n, compute_labels)
            return raw[:, :0], data.astype(np.int8), labels

        self.n_calls = 0
        exp = with_timeout(self.cfg["timeout"], lambda: AnchorBaseBeam.anchor_beam(
            sample_int8, delta=self.cfg["delta"], epsilon=self.cfg["tau"], batch_size=self.cfg["batch_size"],
            desired_confidence=self.cfg["threshold"], beam_size=self.cfg["beam_size"],
            max_anchor_size=self.cfg["n_max"]))
        if exp is None:
            return None
        preds = [mapping[i] for i in exp["feature"]]
        # tightest bound per (feature, side): these are the literals of the anchor
        lo, hi = {}, {}
        for f, op, v in preds:
            if op == "geq":
                lo[f] = max(lo.get(f, -1), v)
            else:
                hi[f] = min(hi.get(f, 10 ** 9), v)
        literals = ([(f, "geq", v) for f, v in lo.items()] + [(f, "leq", v) for f, v in hi.items()])
        rule = " & ".join([f"x{self.S[f]} > {self.border(f, v):.4g}" for f, v in lo.items()]
                          + [f"x{self.S[f]} <= {self.border(f, v):.4g}" for f, v in hi.items()])
        est = exp["precision"][-1] if preds else exp["all_precision"]
        cov = exp["coverage"][-1] if preds else 1.0
        return dict(literals=literals, n_features=len({f for f, _, _ in literals}), rule=rule,
                    est_precision=float(est), est_coverage=float(cov), n_calls=self.n_calls)

    def mask(self, literals: list, D: np.ndarray) -> np.ndarray:
        m = np.ones(len(D), dtype=bool)
        for f, op, v in literals:
            m &= D[:, f] > v if op == "geq" else D[:, f] <= v
        return m


class Lore:
    """LORE (lore_sa.TabularGeneticGeneratorLore, defaults) on the selected features S of the
    classifier W. Its training data are the train series with the classes predicted by the
    model, as class labels 'c<k>' (lore_sa needs a categorical target). The rule's conditions
    (feature > t or feature <= t, from the surrogate tree) are reduced to the tightest bound per
    feature and side, as literals (j, e, s) of instance_rules; x <= t becomes -x > -t - ulp."""

    def __init__(self, F_tr, W, S, pred_tr, cfg: dict):
        from lore_sa.bbox import AbstractBBox
        from lore_sa.dataset import TabularDataset
        from lore_sa.lore import TabularGeneticGeneratorLore
        WS, outer = W[:, S], self

        class BBox(AbstractBBox):
            def predict(self, X):
                X = np.asarray(X, dtype=float)
                outer.n_calls += len(X)
                return np.array([f"c{k}" for k in np.argmax(X @ WS.T, axis=1)])

            def predict_proba(self, X):
                z = np.asarray(X, dtype=float) @ WS.T
                p = np.exp(z - z.max(axis=1, keepdims=True))
                return p / p.sum(axis=1, keepdims=True)

        df = pd.DataFrame(F_tr[:, S], columns=[f"x{j}" for j in S])
        df["y"] = [f"c{k}" for k in pred_tr]
        self.S, self.cfg, self.n_calls = S, cfg, 0
        self.explainer = TabularGeneticGeneratorLore(BBox(None), TabularDataset(df, class_name="y"))

    def explain(self, x: np.ndarray, seed: int) -> dict | None:
        random.seed(seed)       # deap and lore_sa sample with the global random and numpy streams
        np.random.seed(seed)
        self.n_calls = 0
        e = with_timeout(self.cfg["timeout"], self.explainer.explain, x[self.S])
        if e is None:
            return None
        lo, hi = {}, {}
        for p in e["rule"]["premises"]:
            j, t = int(p["attr"][1:]), float(p["val"])
            if p["op"] == ">":
                lo[j] = max(lo.get(j, -np.inf), t)
            elif p["op"] == "<=":
                hi[j] = min(hi.get(j, np.inf), t)
            else:
                raise ValueError(f"unexpected LORE condition {p}")
        literals = ([(j, 1, t) for j, t in lo.items()]
                    + [(j, -1, float(np.nextafter(-t, -np.inf))) for j, t in hi.items()])
        return dict(literals=literals, k=int(str(e["rule"]["consequence"]["val"])[1:]),
                    fidelity=float(e["fidelity"]), n_calls=self.n_calls)


class _LinearClassifier:
    """The classifier W restricted to the selected features, as the sklearn-style object LUX asks
    for (SHAP-based oversampling and splits). Not callable: shap falls back to predict_proba."""

    def __init__(self, WS: np.ndarray):
        self.WS, self.n_calls = WS, 0

    def predict_proba(self, X) -> np.ndarray:
        z = np.asarray(X, dtype=float) @ self.WS.T
        self.n_calls += len(z)
        p = np.exp(z - z.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


def _fix_lux_smote() -> None:
    """lux-explainer passes n_jobs to imbalanced-learn's BaseSMOTE, which no longer takes it:
    UncertainSMOTE then cannot be built, and LUX swallows the error."""
    import inspect
    import lux.lux as lux_module
    from lux.samplers import BaseSMOTE, UncertainSMOTE
    if "n_jobs" in inspect.signature(BaseSMOTE.__init__).parameters:
        return

    class FixedUncertainSMOTE(UncertainSMOTE):
        def __init__(self, *, predict_proba, process_input=None, sampling_strategy="all", random_state=None,
                     k_neighbors=5, n_jobs=None, sigma=1, m_neighbors=10, min_samples=0.1,
                     instance_to_explain=None, kind="borderline-1"):
            BaseSMOTE.__init__(self, sampling_strategy=sampling_strategy, random_state=random_state,
                               k_neighbors=k_neighbors)
            self.n_jobs, self.sigma, self.m_neighbors, self.kind = n_jobs, sigma, m_neighbors, kind
            self.min_samples, self.instance_to_explain = min_samples, instance_to_explain
            self.process_input = process_input if process_input is not None else lambda x: x
            self.predict_proba = predict_proba

    lux_module.UncertainSMOTE = FixedUncertainSMOTE


def _fix_lux_shap() -> None:
    """LUX explains predict_proba with shap's permutation explainer at its default 500
    evaluations, an error with 250 or more features: raised to the minimum, 2 n_features + 1."""
    import types
    import shap
    import lux.pyuid3.uid3 as uid3
    import lux.samplers as samplers

    def make_explainer(model, data, **kwargs):
        explainer = shap.Explainer(model, data, **kwargs)
        n = data.shape[1]
        return lambda X: explainer(X, max_evals=max(500, 2 * n + 1))

    for module in (samplers, uid3):
        if module.shap is shap:
            module.shap = types.SimpleNamespace(Explainer=make_explainer)


class Lux:
    """LUX (Bobek and Nalepa 2025; package lux-explainer, lux.lux.LUX with its defaults but
    max_depth = n_max and axis-parallel splits) on the selected features S of the classifier W.
    Its neighbourhood is drawn from the train series and the explained one, labelled by the
    model: the nearest neighbourhood_size share of each class, oversampled with SMOTE near the
    decision boundary (smote_failed if LUX could not, which it ignores) and with SHAP-based
    samples. The rule is the path of the series in the uncertain decision tree fitted to it; its
    conditions (feature < t or feature >= t, reduced by LUX to the tightest bound per feature
    and side) become literals (j, e, s) of instance_rules: x < t is -x > -t, x >= t is x > t - ulp."""

    def __init__(self, F_tr, W, S, pred_tr, cfg: dict):
        from lux.lux import LUX
        _fix_lux_smote()
        _fix_lux_shap()
        self.S, self.cfg, self.pred_tr = S, cfg, np.asarray(pred_tr)
        self.classifier = _LinearClassifier(W[:, S])
        self.X = F_tr[:, S]
        self.columns = [f"x{j}" for j in S]
        self.explainer = LUX(predict_proba=self.classifier.predict_proba, classifier=self.classifier,
                             neighborhood_size=cfg["neighborhood_size"], max_depth=cfg["max_depth"])

    def explain(self, x: np.ndarray, seed: int) -> dict | None:
        import warnings
        random.seed(seed)       # LUX samples with the global numpy stream
        np.random.seed(seed)
        self.classifier.n_calls = 0
        xs = x[self.S][None, :]
        X, y = self.X, self.pred_tr
        if not np.any(np.all(X == xs, axis=1)):     # a test series: LUX must see the one it explains
            X, y = np.vstack([X, xs]), np.append(y, self.classifier.predict(xs))
        caught = []

        def fit_justify():
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                self.explainer.fit(pd.DataFrame(X, columns=self.columns), y, instance_to_explain=xs,
                                   class_names=list(np.unique(y)), oblique=False)
                caught.extend(str(m.message) for m in w)
                return self.explainer.justify(xs, to_dict=True)[0][0]

        e = with_timeout(self.cfg["timeout"], fit_justify)
        if e is None:
            return None
        lo, hi = {}, {}
        for name, conds in e["rule"].items():
            j = int(name[1:])
            for c in conds:
                c = c.replace(" ", "")
                if c.startswith(">="):
                    lo[j] = max(lo.get(j, -np.inf), float(c[2:]))
                elif c.startswith("<"):
                    hi[j] = min(hi.get(j, np.inf), float(c[1:]))
                else:
                    raise ValueError(f"unexpected LUX condition {name} {c}")
        literals = ([(j, 1, float(np.nextafter(t, -np.inf))) for j, t in lo.items()]
                    + [(j, -1, -t) for j, t in hi.items()])
        return dict(literals=literals, k=int(e["prediction"]), confidence=float(e["confidence"]),
                    n_calls=self.classifier.n_calls,
                    smote_failed=any("borderline points" in m for m in caught))


# the explainer of the worker processes, set before they are forked
_WORKER: dict = {}


def _work(task):
    from threadpoolctl import threadpool_limits
    pos, x, seed = task
    with threadpool_limits(1):      # one BLAS thread per process: n_jobs processes fill the allocation
        t = time.perf_counter()
        out = _WORKER["explainer"].explain(x, seed)
        return pos, out, time.perf_counter() - t


def explain_sampled(explainer, X: np.ndarray, seeds: list, n_jobs: int, max_timeouts: int, name: str):
    """explainer.explain on every row of X in order, in n_jobs forked processes, in batches;
    stops after max_timeouts consecutive timeouts. Returns [(status, result, seconds)]."""
    _WORKER["explainer"] = explainer
    out = [("skipped", None, np.nan)] * len(X)
    batch = max(1, 4 * n_jobs)
    ctx = mp.get_context("fork")
    with ctx.Pool(n_jobs) if n_jobs > 1 else _Serial() as pool:
        run = 0
        for start in range(0, len(X), batch):
            tasks = [(p, X[p], seeds[p]) for p in range(start, min(start + batch, len(X)))]
            for p, res, secs in pool.imap(_work, tasks):
                out[p] = ("ok" if res is not None else "timeout", res, secs)
            for p in range(start, start + len(tasks)):
                run = run + 1 if out[p][0] == "timeout" else 0
            if run >= max_timeouts:
                log(f"{name}: {run} consecutive timeouts, stopped for this run after {start + len(tasks)} series")
                break
    return out


class _Serial:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap(self, fn, tasks):
        return map(fn, tasks)


def global_scores(rules: list[dict], pred_tr: np.ndarray, pred_te: np.ndarray, min_new_share: float) -> list[dict]:
    """Greedy-cover global explanation per class from instance rules {k, length, tp_train,
    mask_train, mask_test}, scored on test. Classes are those predicted on test, as in
    run_explanation_ablation.global_summary: a class without rules (e.g. never predicted on
    train) has the empty explanation, coverage and F1 0; a class not predicted on test is skipped."""
    out = []
    for k in np.unique(np.r_[pred_tr, pred_te]):
        distinct = {}
        for r in rules:
            if r["k"] != k or r["mask_train"] is None:
                continue
            key = r["mask_train"].tobytes()
            cur = distinct.get(key)
            if cur is None or (r["length"], -r["tp_train"]) < (cur["length"], -cur["tp_train"]):
                distinct[key] = r
        R = list(distinct.values())
        pos = pred_tr == k
        # select_disjuncts reads only len() of a rule given its mask and returns the rules
        # themselves: pass placeholders of the rule's length and map them back by identity
        placeholders = [[None] * r["length"] for r in R]
        chosen = ir.select_disjuncts(placeholders, None, pos, max(1, int(np.ceil(min_new_share * pos.sum()))),
                                     masks=[r["mask_train"] for r in R]) if R else []
        sel = [R[next(i for i, p in enumerate(placeholders) if p is c)] for c in chosen]
        mask = np.zeros(len(pred_te), dtype=bool)
        for r in sel:
            mask |= r["mask_test"]
        m = ir.rule_metrics(mask, int(k), pred_te)
        if np.isnan(m["coverage"]):     # class not predicted on test: nothing to score
            continue
        out.append({"k": int(k), "n_rules": len(sel), "length": sum(r["length"] for r in sel), **m,
                    "f1": f1(m) if sel else 0.0})
    return out


def surrogate_scores(sur: dict, pred_tr: np.ndarray, pred_te: np.ndarray) -> list[dict]:
    """global_scores for a global surrogate (baselines.explanation.surrogates): its OR for each class."""
    out = []
    for k in np.unique(np.r_[pred_tr, pred_te]):
        c = sur["classes"].get(int(k))
        mask = c["masks"]["test"] if c else np.zeros(len(pred_te), dtype=bool)
        m = ir.rule_metrics(mask, int(k), pred_te)
        if np.isnan(m["coverage"]):
            continue
        rules = c["rules"] if c else []
        out.append({"k": int(k), "n_rules": len(rules), "length": sum(len(r) for r in rules), **m,
                    "f1": f1(m) if rules else 0.0})
    return out


def sweep_methods(base: str, values: list[float]) -> dict:
    """Method name -> parameter value: base for a single value, else "<base>@<value>" for each
    (ours over --confidence, PIAXp over --piaxp_delta, Anchors over --anchor_threshold)."""
    return {base: values[0]} if len(values) == 1 else {f"{base}@{v:g}": v for v in values}


def piaxp_methods(deltas: list[float]) -> dict:
    """Method name -> delta: "piaxp" for a single delta, else "piaxp@<delta>" for each."""
    return sweep_methods("piaxp", deltas)


def family(method: str) -> str:
    """The method a swept variant belongs to: "anchors@0.9" -> "anchors"."""
    return method.split("@")[0]


def run(args, dataset: str, run_id: int) -> None:
    piaxp = piaxp_methods(args.piaxp_delta)
    ours = sweep_methods("stlrocket", args.confidence)
    anch = sweep_methods("anchors", args.anchor_threshold)
    swept = {"stlrocket": ours, "piaxp": piaxp, "anchors": anch}
    def expand(ms):
        return [n for m in ms for n in swept.get(m, [m])]
    out_dir = Path(args.out_dir)
    prefix = out_dir / f"{dataset}_run{run_id}"
    done_path = Path(f"{prefix}.done.json")
    append = bool(args.add)
    prev = prev_inst = None
    if append:
        if not done_path.exists():
            log(f"{dataset} run {run_id}: not complete, nothing to add to, skipped")
            return
        prev = json.loads(done_path.read_text())
        if prev.get("status") != "ok":
            log(f"{dataset} run {run_id}: status {prev.get('status')}, nothing to add to, skipped")
            return
        prev_methods = set(pd.read_csv(f"{prefix}.summary.csv").method)
        methods = [m for m in expand(args.add) if m not in prev_methods]
        if not methods:
            log(f"{dataset} run {run_id}: already has {args.add}, skipped")
            return
        prev_inst = pd.read_csv(f"{prefix}.instances.csv.gz")
    elif done_path.exists():
        log(f"{dataset} run {run_id}: already complete, skipped")
        return
    else:
        methods = expand([m for m in METHODS if m not in args.skip])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = args.base_seed + run_id
    done = {"dataset": dataset, "run": run_id, "seed": seed, "args": vars(args)}

    t0 = time.perf_counter()
    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    cfg = ExperimentConfig(
        dataset=dataset, n_formulas=args.n_formulas, depth_max=args.depth, until_weight=0.0,
        cv=args.cv, cut_point=args.cut_point, fit_intercept=False, base_seed=args.base_seed,
        device=args.device,
    )
    rcfg = ir.RuleConfig(n_max=args.n_max, confidence=args.confidence[0], min_new_share=args.min_new_share)
    acfg = {"threshold": args.anchor_threshold[0], "delta": args.anchor_delta, "tau": args.anchor_tau,
            "batch_size": args.anchor_batch_size, "beam_size": args.anchor_beam_size, "n_max": args.n_max,
            "timeout": args.anchor_timeout}
    lcfg = {"timeout": args.lore_timeout}
    xcfg = {"timeout": args.lux_timeout, "neighborhood_size": args.lux_neighborhood_size, "max_depth": args.n_max}
    done.update(rules=dataclasses.asdict(rcfg), anchors=acfg, lore=lcfg, lux=xcfg)

    formulas, F_tr, F_te, sigma = build_formula_bank(X_tr, X_te, y_tr, cfg, seed)
    model = train_classifier(F_tr, y_tr, cfg, seed=seed)
    W = ir.model_logits_matrix(model)
    classes = model.classes_
    index = {c: i for i, c in enumerate(classes)}
    F = {"train": F_tr, "test": F_te}
    pred = {s: ir.predict_indices(F[s], W) for s in SPLITS}
    true = {"train": np.array([index[c] for c in y_tr]), "test": np.array([index[c] for c in y_te])}
    S = np.flatnonzero(np.any(W != 0, axis=0))
    done.update(n_train=len(X_tr), n_test=len(X_te), n_classes=len(classes), n_selected=int(len(S)),
                balanced_accuracy={s: float(balanced_accuracy_score(true[s], pred[s])) for s in SPLITS},
                model_s=time.perf_counter() - t0)
    log(f"{dataset} run {run_id}: {len(S)} formulae selected, balanced accuracy test "
        f"{done['balanced_accuracy']['test']:.3f}")
    if append and (done["n_selected"] != prev["n_selected"]
                   or abs(done["balanced_accuracy"]["test"] - prev["balanced_accuracy"]["test"]) > 1e-9):
        raise RuntimeError(f"rebuilt model differs from .done.json: {done['n_selected']} vs {prev['n_selected']} "
                           f"formulae, test balanced accuracy {done['balanced_accuracy']['test']} vs "
                           f"{prev['balanced_accuracy']['test']}")
    if len(S) == 0:
        done["status"] = "empty_model"
        Path(f"{prefix}.done.json").write_text(json.dumps(done, indent=1))
        log("no formula selected: nothing to explain")
        return

    rng = np.random.default_rng(seed)
    explained = {s: rng.permutation(len(F[s]))[:args.max_explained] for s in SPLITS}
    # one Anchors explainer per threshold; they share the discretizer (fitted on F_tr), hence D
    anchors_ex = {name: Anchors(F_tr, W, S, classes, {**acfg, "threshold": tau})
                  for name, tau in anch.items() if name in methods}
    anchors = next(iter(anchors_ex.values()), None)
    lore = Lore(F_tr, W, S, pred["train"], lcfg) if "lore" in methods else None
    lux = Lux(F_tr, W, S, pred["train"], xcfg) if "lux" in methods else None
    D = {s: anchors.bins(F[s]) for s in SPLITS} if anchors else None
    lo, hi = F_tr.min(axis=0), F_tr.max(axis=0)     # AXp domain: the box of the train values
    sampler = MarginalSampler(F_tr, W, args.piaxp_samples) if set(piaxp) & set(methods) else None
    prev_att = {}                                    # append: series each sampled method attempted
    if append:
        for r in prev_inst[prev_inst.method.map(family).isin(SAMPLED)].itertuples():
            prev_att.setdefault((r.split, int(r.i)), {})[r.method] = r.status in ("ok", "timeout")

    rows, rules = [], {m: [] for m in methods}
    times = {}
    for own in args.splits:
        idx = explained[own]
        res = {}
        seeds = [seed * 1_000_003 + int(i) + (0 if own == "train" else 500_009) for i in idx]
        for name, alpha in ours.items():
            if name not in methods:
                continue
            # STLRocket: batched (and possibly parallel), time per series is the mean
            t = time.perf_counter()
            out = ir.explain_instances(F[own][idx], W, F_tr, pred["train"],
                                       dataclasses.replace(rcfg, confidence=alpha), n_jobs=args.n_jobs,
                                       exclude=list(idx) if own == "train" else None)
            t_ours = (time.perf_counter() - t) / len(idx)
            res[name] = [("ok" if r["literals"] else "not_found", r, t_ours) for r in out]
        for name, delta in piaxp.items():
            if name not in methods:
                continue
            res[name] = []
            for i, sd in zip(idx, seeds):
                t = time.perf_counter()
                r = probabilistic_inflated_axp(F[own][i], W, lo, hi, sampler, delta=delta, seed=sd)
                res[name].append(("ok" if r["sufficient"] else "not_found", r, time.perf_counter() - t))
        for name, fn in (("axp", axp), ("iaxp", inflated_axp)):
            if name in methods:
                res[name] = []
                for i in idx:
                    t = time.perf_counter()
                    r = fn(F[own][i], W, lo, hi)
                    res[name].append(("ok" if r["sufficient"] else "not_found", r, time.perf_counter() - t))
        for name, explainer in (("lore", lore), ("lux", lux), *anchors_ex.items()):
            if explainer is not None:
                # Anchors' samples take batch_size * 10^4 * |S| bytes per process
                n_jobs = args.n_jobs if family(name) != "anchors" else max(1, min(args.n_jobs, int(
                    args.anchor_mem_gb * 1e9 / (args.anchor_batch_size * 1e4 * len(S)))))
                t = time.perf_counter()
                n = len(idx) if args.sampled_max_explained is None else min(len(idx), args.sampled_max_explained)
                res[name] = explain_sampled(explainer, F[own][idx[:n]], seeds[:n], n_jobs, args.max_timeouts,
                                            f"{own} {name}")
                res[name] += [(None, None, np.nan)] * (len(idx) - n)     # not attempted: no row
                times[f"{name}_{own}_s"] = time.perf_counter() - t

        for p, i in enumerate(idx):
            attempted = (prev_att.get((own, int(i)), {}) if append
                         else {m: res[m][p][0] in ("ok", "timeout") for m in res if family(m) in SAMPLED})
            for method in methods:
                status, r, secs = res[method][p]
                if status is None:
                    continue
                extra, k, literals, bins = {}, int(pred[own][i]), None, None
                if r is not None:
                    literals = r["literals"]     # scored for the model's class k, whatever the explainer's
                    if family(method) == "stlrocket":
                        extra = {"rule": json.dumps(r["literals"]), "lcb_train": r["lcb"]}
                    elif method in ("axp", "iaxp"):
                        extra = {"rule": json.dumps(r["literals"]), "n_features": len(r["features"])}
                    elif method in piaxp:
                        extra = {"rule": json.dumps(r["literals"]), "n_features": len(r["features"]),
                                 "est_precision": r["est_precision"]}
                    elif method == "lore":
                        extra = {"rule": json.dumps(r["literals"]), "fidelity": r["fidelity"], "n_calls": r["n_calls"],
                                 "rule_class": r["k"]}
                    elif method == "lux":
                        extra = {"rule": json.dumps(r["literals"]), "est_precision": r["confidence"],
                                 "n_calls": r["n_calls"], "rule_class": r["k"], "smote_failed": r["smote_failed"]}
                    else:   # Anchors, at any threshold
                        extra = {"rule": r["rule"], "n_features": r["n_features"], "est_precision": r["est_precision"],
                                 "est_coverage": r["est_coverage"], "n_calls": r["n_calls"]}
                        bins = D
                if status != "ok":
                    masks = None
                elif bins is not None:
                    masks = {s: anchors_ex[method].mask(literals, bins[s]) for s in SPLITS}
                else:   # an empty rule (LORE, LUX, Anchors: a pure neighbourhood) covers every series
                    masks = {s: ir.covered(literals, F[s]) for s in SPLITS}
                row = {"method": method, "split": own, "i": int(i), "k": int(k), "status": status,
                       "found": masks is not None, "length": len(literals) if literals else 0,
                       "time_s": secs, **extra}
                if masks is not None:
                    # formulae of the rule; Anchors' literals hold positions in S
                    js = {int(S[l[0]]) if family(method) == "anchors" else l[0] for l in literals}
                    row["beta"] = margin_share(F[own][i], W, sorted(js)) if js else np.nan
                    for s in SPLITS:
                        m = ir.rule_metrics(masks[s], k, pred[s], exclude=int(i) if s == own else None)
                        row.update({f"{c}_{s}": m[c] for c in ("support", "tp", "precision", "coverage")})
                rows.append(row)
                if own == "train":
                    rules[method].append({"k": k, "length": row["length"], "tp_train": row.get("tp_train", 0),
                                          "mask_train": masks["train"] if masks else None,
                                          "mask_test": masks["test"] if masks else None,
                                          "attempted": attempted})
        log(f"{own}: {len(idx)} series explained, s/series: "
            + ", ".join(f"{m} {np.nanmean([x[2] for x in res[m]]) if any(x[0] != 'skipped' for x in res[m]) else np.nan:.3g}"
                        f" ({sum(x[0] == 'ok' for x in res[m])} ok)" for m in methods))

    inst = pd.DataFrame(rows)
    # subset "all": from every train series the method explained; "lore", "lux", "anchors": from the
    # train series that method attempted (found or timed out), the same for every method
    sampled_present = set(prev_inst.method) if append else set(methods)
    subsets = ["all"] + sorted(m for m in sampled_present if family(m) in SAMPLED)
    # global explanations are built from the explanations of train series: none without them
    glob = [{"method": m, "subset": sub, **g} for m in methods for sub in subsets
            for g in global_scores([r for r in rules[m] if sub == "all" or r["attempted"].get(sub)],
                                   pred["train"], pred["test"], args.min_new_share)
            if sub == "all" or any(r["attempted"].get(sub) for r in rules[m])] if "train" in args.splits else []
    for name in SURROGATES:
        if name in args.skip or append:
            continue
        t = time.perf_counter()
        sur = (tree_surrogate(F, S, pred, args.cv, seed, n_jobs=args.n_jobs) if name == "tree"
               else ripper_surrogate(F, S, pred, seed))
        times[f"{name}_s"] = time.perf_counter() - t
        sur_pred = {s: np.full(len(F[s]), -1) for s in SPLITS}
        for k, c in sur["classes"].items():
            for s in SPLITS:
                sur_pred[s][c["masks"][s] & (sur_pred[s] < 0)] = k
        done[name] = {**{key: v for key, v in sur.items() if key != "classes"},
                      "fidelity": {s: float(balanced_accuracy_score(pred[s], sur_pred[s])) for s in SPLITS},
                      "time_s": times[f"{name}_s"]}
        glob += [{"method": name, "subset": "all", **g} for g in surrogate_scores(sur, pred["train"], pred["test"])]
        log(f"{name}: test fidelity {done[name]['fidelity']['test']:.3f}, {times[f'{name}_s']:.1f} s")
    glob = pd.DataFrame(glob, columns=None if glob else
                        ["method", "subset", "k", "n_rules", "length", "precision", "coverage", "f1"])

    summary = []
    for m in list(methods) + ([] if append else [s for s in SURROGATES if s not in args.skip]):
        d = inst[(inst.method == m) & (inst.split == "test") & (inst.status != "skipped")]
        found = d[d.found]
        g = glob[(glob.method == m) & (glob.subset == "all")]
        summary.append({
            "dataset": dataset, "run": run_id, "method": m, "n_explained": len(d),
            "found": float(d.found.mean()) if len(d) else np.nan,
            "mean_precision_test": float(found.precision_test.mean()) if len(found) else np.nan,
            "mean_coverage_test": float(found.coverage_test.mean()) if len(found) else np.nan,
            "mean_precision_train": float(found.precision_train.mean()) if len(found) else np.nan,
            "mean_length": float(found.length.mean()) if len(found) else np.nan,
            "median_beta_test": float(found.beta.median()) if len(found) else np.nan,
            "share_beta_pos_test": float((found.beta.dropna() > 0).mean()) if len(found) else np.nan,
            "time_s": float(d.time_s.mean()) if len(d) else np.nan,
            "global_precision_test": float(g.precision.mean()), "global_coverage_test": float(g.coverage.mean()),
            "global_f1_test": float(g.f1.mean()), "global_rules": float(g.n_rules.mean()),
            "global_length": float(g.length.mean())})
    summary = pd.DataFrame(summary)
    if append:      # merge the added methods into the run's files
        def merge(path, new, read=pd.read_csv):
            old = read(path)
            pd.concat([old[~old.method.isin(methods)], new], ignore_index=True).to_csv(path, index=False)
        merge(f"{prefix}.instances.csv.gz", inst)
        merge(f"{prefix}.global.csv", glob)
        merge(f"{prefix}.summary.csv", summary)
        prev.setdefault("added", {}).update({m: {"args": vars(args), "time_s": time.perf_counter() - t0}
                                             for m in methods})
        done_path.write_text(json.dumps(prev, indent=1, default=float))
    else:
        inst.to_csv(f"{prefix}.instances.csv.gz", index=False)
        glob.to_csv(f"{prefix}.global.csv", index=False)
        summary.to_csv(f"{prefix}.summary.csv", index=False)
        done.update(status="ok", times_s=times, total_s=time.perf_counter() - t0)
        done_path.write_text(json.dumps(done, indent=1, default=float))
    summary = summary.to_dict("records")
    for s in summary:
        log(f"  {s['method']:10s} test precision {s['mean_precision_test']:.3f}, coverage "
            f"{s['mean_coverage_test']:.3f}, length {s['mean_length']:.2f}, global F1 {s['global_f1_test']:.3f} "
            f"({s['global_rules']:.1f} rules), {s['time_s']:.3g} s/series")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--runs", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--n_formulas", type=int, default=10000)
    p.add_argument("--cv", type=int, default=3)
    p.add_argument("--cut_point", type=float, default=1.0)
    defaults = ir.RuleConfig()
    p.add_argument("--n_max", type=int, default=defaults.n_max, help="max literals (ours) / predicates (Anchors)")
    p.add_argument("--confidence", type=float, nargs="+", default=[defaults.confidence],
                   help="confidence (alpha) of the Wilson bound; several values give the methods stlrocket@<alpha>")
    p.add_argument("--min_new_share", type=float, default=defaults.min_new_share,
                   help="global: share of its class a rule must newly cover to enter the OR")
    p.add_argument("--anchor_threshold", type=float, nargs="+", default=[0.95],
                   help="Anchors: precision threshold (tau); several values give the methods anchors@<tau>")
    p.add_argument("--anchor_delta", type=float, default=0.1)
    p.add_argument("--anchor_tau", type=float, default=0.15)
    p.add_argument("--anchor_batch_size", type=int, default=100)
    p.add_argument("--anchor_beam_size", type=int, default=4)
    p.add_argument("--anchor_timeout", type=float, default=600.0, help="Anchors: seconds per series")
    p.add_argument("--anchor_mem_gb", type=float, default=24.0,
                   help="Anchors: memory for its samples, which bounds its processes")
    p.add_argument("--lore_timeout", type=float, default=900.0, help="LORE: seconds per series")
    p.add_argument("--lux_timeout", type=float, default=900.0, help="LUX: seconds per series")
    p.add_argument("--lux_neighborhood_size", type=float, default=0.1,
                   help="LUX: neighbours per class, as a share of the class (<= 1) or a count")
    p.add_argument("--max_timeouts", type=int, default=8,
                   help="LORE, LUX, Anchors: consecutive timeouts after which the method stops for the run")
    p.add_argument("--piaxp_delta", type=float, nargs="+", default=[0.95],
                   help="probabilistic inflated AXp: probability the literals must keep (as Anchors' "
                        "threshold); several values give the methods piaxp@<delta>")
    p.add_argument("--piaxp_samples", type=int, default=2000,
                   help="probabilistic inflated AXp: Monte Carlo draws per explanation")
    p.add_argument("--add", nargs="*", default=[], choices=list(METHODS),
                   help="extend complete runs with these methods only (see the docstring)")
    p.add_argument("--max_explained", type=int, default=None, help="series explained per split (default: all)")
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS),
                   help="splits whose series are explained; without train no global explanation is built")
    p.add_argument("--sampled_max_explained", type=int, default=None,
                   help="LORE, LUX, Anchors: the first series of those explained per split (default: all)")
    p.add_argument("--skip", nargs="*", default=[], choices=list(METHODS[1:]) + list(SURROGATES),
                   help="methods not to run")
    p.add_argument("--base_seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
                   help="processes for ours, LORE, LUX, Anchors and the tree's CV")
    p.add_argument("--out_dir", default="results/instance_comparison")
    args = p.parse_args()
    for dataset in args.datasets:
        for run_id in args.runs:
            run(args, dataset, run_id)


if __name__ == "__main__":
    main()
