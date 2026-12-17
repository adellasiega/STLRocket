#!/usr/bin/env python
"""
Instance explanations of STLRocket (stlrocket/instance_rules.py, paper Section
"Explanations") against other explainers of the same classifier, on the official train/test split.

The formula bank and the lasso are built on train as in scripts/run_explanations.py (same
settings and seed = base_seed + run, hence the same model). Every explainer works on the same
features, the formulae selected by the classifier (the only ones it reads), and every
explanation is a conjunction of thresholds on their robustness, i.e. an STL formula.

Instance explanations (one per explained series):
  stlrocket  ours: counts train series and maximises the Wilson lower bound
  stlrocket_nosf  ours without semantic fidelity (RuleConfig(semantic_fidelity=False)): cuts may
             lie past 0, so a literal can cover series that disagree with tau on its formula; the
             ablation of that constraint, on the same model and series. Not run unless asked for
             (it is in --skip by default); its rows count the literals cut past 0 (n_cross)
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
  lux        LUX (Bobek and Nalepa 2025; package lux-explainer, LUX with its defaults but
             axis-parallel splits): the path of the series in an uncertain
             decision tree fitted to itself and its nearest train series of each class, oversampled
             with SMOTE (when LUX can) and with SHAP-based samples
  anchors   Anchors (Ribeiro et al. 2018; package anchor-exp, AnchorTabularExplainer with its
             default quartile discretizer), threshold --anchor_threshold on its estimated
             precision
No method has a cap on the length of its explanation: each stops by its own rule.
Parameter sweeps: several values of --confidence (ours' alpha), --piaxp_delta, --anchor_threshold
(Anchors' tau) or --lux_max_depth (the depth of LUX's tree, inf: no limit) give one method per
value, stlrocket@<alpha>, piaxp@<delta>, anchors@<tau>, lux@<depth>, on the same model and
explained series (scripts/plot_pr_sweep.py). Each LUX depth is a separate LUX run. --splits test explains only the test
series.

    python scripts/run_instance_comparison.py --datasets ERing --runs 0 1

Every method explains the same series: all those of each split, or a random --max_explained of
them, in a random order drawn once per run (LORE, LUX and Anchors the first ones). LORE, LUX and Anchors run in --n_jobs processes; a series
one of them has not explained within its timeout (--lore_timeout, --lux_timeout, --anchor_timeout) is recorded
with status "timeout", and after --max_timeouts consecutive timeouts the method stops for the run
(status "skipped" for the remaining series). A series on which the explainer raises an error (e.g.
SHAP inside LUX on a very small model, LORE meeting a class the model never predicts on train) is
recorded with status "error", and the run goes on; the first message of each kind is logged. Every rule is evaluated exactly on train and test as
the mask of the series satisfying it, and scored w.r.t. the classes predicted by the model
(rule_metrics; the explained series is left out of its own split). On the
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
  .summary.csv       one row per method: headline means
  .done.json         settings, model and status; written last, so it marks the run
                     as complete

Runs whose .done.json exists are skipped, so a resubmitted job only redoes unfinished runs.
With --add METHOD ..., complete runs are instead extended with those methods only: the model is
rebuilt (same seed; checked against .done.json), the series of .done.json are explained by the
added methods, and their rows are merged into the run's files. Runs that are not complete, or already have the methods, are skipped.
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

from stlrocket.config import ExperimentConfig
from stlrocket.data import load_dataset
from stlrocket.features import build_formula_bank
from stlrocket.classifier import train_classifier
from stlrocket import instance_rules as ir
from baselines.explanation.abductive import MarginalSampler, axp, inflated_axp, probabilistic_inflated_axp
from experiment_lib.rule_analysis import margin_share

SPLITS = ("train", "test")
METHODS = ("stlrocket", "stlrocket_nosf", "axp", "iaxp", "piaxp", "lore", "lux", "anchors")


class Timeout(Exception):
    pass


_ALARM = {"on": False}     # whether the alarm handler raises Timeout


def _alarm(signum, frame):
    if _ALARM["on"]:
        raise Timeout


def _stop_alarm() -> None:
    """Switch the alarm off. An alarm that rings meanwhile raises Timeout inside the loop, which
    absorbs it; once _ALARM["on"] is False the handler raises nothing, so an alarm still pending
    when the timer is stopped is harmless."""
    while True:
        try:
            _ALARM["on"] = False
            signal.setitimer(signal.ITIMER_REAL, 0)
            return
        except Timeout:
            pass


def with_timeout(seconds: float, fn, *args):
    """fn(*args), or None after `seconds`. SIGALRM interrupts it between two Python bytecodes,
    so at most one numpy call late, and again every second, as LUX's bare excepts swallow it.
    Because the alarm repeats, a second one can ring while the first Timeout is being handled
    (e.g. both pending during a long numpy call): the timer is switched off before the Timeout
    is handled (inner finally), and a Timeout raised before that is caught too (outer except),
    so no Timeout escapes this function."""
    signal.signal(signal.SIGALRM, _alarm)
    _ALARM["on"] = True
    signal.setitimer(signal.ITIMER_REAL, seconds, 1.0)
    try:
        try:
            return fn(*args)
        finally:
            _stop_alarm()
    except Timeout:     # from fn, or from an alarm that rang before _stop_alarm took over
        _stop_alarm()
        return None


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
            max_anchor_size=None))   # no cap on the predicates, the library default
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
    """LUX explains predict_proba with shap's default explainer at its default 500 evaluations:
    with 10 features or fewer shap picks the exact explainer, which needs 2^n_features (an error
    with 9 or 10 features), otherwise the permutation explainer, which needs 2 n_features + 1 (an
    error with 250 or more). Raised to what the explainer shap picks needs."""
    import types
    import shap
    import lux.pyuid3.uid3 as uid3
    import lux.samplers as samplers

    def make_explainer(model, data, **kwargs):
        explainer = shap.Explainer(model, data, **kwargs)
        n = data.shape[1]
        need = 2 ** n if n <= 10 else 2 * n + 1     # exact explainer up to 10 features
        return lambda X: explainer(X, max_evals=max(500, need))

    for module in (samplers, uid3):
        if module.shap is shap:
            module.shap = types.SimpleNamespace(Explainer=make_explainer)


class Lux:
    """LUX (Bobek and Nalepa 2025; package lux-explainer, lux.lux.LUX with its defaults but
    axis-parallel splits and cfg["max_depth"], None for no limit) on the selected features S of
    the classifier W.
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
                             neighborhood_size=cfg["neighborhood_size"], max_depth=cfg.get("max_depth"))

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
        try:
            out = _WORKER["explainer"].explain(x, seed)
        except Timeout:     # safety net: with_timeout lets none escape, but a timeout must never end the run
            _stop_alarm()
            out = None
        except Exception as e:      # an explainer's own failure on this series: recorded, not fatal
            _stop_alarm()
            out = _Error(f"{type(e).__name__}: {e}")
        return pos, out, time.perf_counter() - t


class _Error(str):
    """The message of an exception an explainer raised on one series."""


def explain_sampled(explainer, X: np.ndarray, seeds: list, n_jobs: int, max_timeouts: int, name: str):
    """explainer.explain on every row of X in order, in n_jobs forked processes, in batches;
    stops after max_timeouts consecutive timeouts. Returns [(status, result, seconds)], status
    "ok", "timeout", "error" (the explainer raised) or "skipped"."""
    _WORKER["explainer"] = explainer
    out = [("skipped", None, np.nan)] * len(X)
    batch = max(1, 4 * n_jobs)
    ctx = mp.get_context("fork")
    errors = set()
    with ctx.Pool(n_jobs) if n_jobs > 1 else _Serial() as pool:
        run = 0
        for start in range(0, len(X), batch):
            tasks = [(p, X[p], seeds[p]) for p in range(start, min(start + batch, len(X)))]
            for p, res, secs in pool.imap(_work, tasks):
                if isinstance(res, _Error):
                    kind = res.split(":")[0]
                    if kind not in errors:
                        errors.add(kind)
                        log(f"{name}: error on series {p}: {res[:300]}")
                    out[p] = ("error", None, secs)
                else:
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


def sweep_methods(base: str, values: list[float]) -> dict:
    """Method name -> parameter value: base for a single value, else "<base>@<value>" for each
    (ours over --confidence, PIAXp over --piaxp_delta, Anchors over --anchor_threshold, LUX over
    --lux_max_depth)."""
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
    nosf = sweep_methods("stlrocket_nosf", args.confidence)
    anch = sweep_methods("anchors", args.anchor_threshold)
    luxd = sweep_methods("lux", args.lux_max_depth)
    swept = {"stlrocket": ours, "stlrocket_nosf": nosf, "piaxp": piaxp, "anchors": anch, "lux": luxd}
    def expand(ms):
        return [n for m in ms for n in swept.get(m, [m])]
    out_dir = Path(args.out_dir)
    prefix = out_dir / f"{dataset}_run{run_id}"
    done_path = Path(f"{prefix}.done.json")
    append = bool(args.add)
    prev = None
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
    rcfg = ir.RuleConfig(confidence=args.confidence[0])
    acfg = {"threshold": args.anchor_threshold[0], "delta": args.anchor_delta, "tau": args.anchor_tau,
            "batch_size": args.anchor_batch_size, "beam_size": args.anchor_beam_size,
            "timeout": args.anchor_timeout}
    lcfg = {"timeout": args.lore_timeout}
    xcfg = {"timeout": args.lux_timeout, "neighborhood_size": args.lux_neighborhood_size}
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
    # one LUX explainer per tree depth (inf: no limit, LUX's default)
    lux_ex = {name: Lux(F_tr, W, S, pred["train"], {**xcfg, "max_depth": None if np.isinf(d) else int(d)})
              for name, d in luxd.items() if name in methods}
    D = {s: anchors.bins(F[s]) for s in SPLITS} if anchors else None
    lo, hi = F_tr.min(axis=0), F_tr.max(axis=0)     # AXp domain: the box of the train values
    sampler = MarginalSampler(F_tr, W, args.piaxp_samples) if set(piaxp) & set(methods) else None

    rows = []
    times = {}
    for own in args.splits:
        idx = explained[own]
        res = {}
        seeds = [seed * 1_000_003 + int(i) + (0 if own == "train" else 500_009) for i in idx]
        for name, alpha in {**ours, **nosf}.items():
            if name not in methods:
                continue
            # STLRocket: batched (and possibly parallel), time per series is the mean
            t = time.perf_counter()
            out = ir.explain_instances(F[own][idx], W, F_tr, pred["train"],
                                       dataclasses.replace(rcfg, confidence=alpha,
                                                           semantic_fidelity=name not in nosf),
                                       n_jobs=args.n_jobs,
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
        for name, explainer in (("lore", lore), *lux_ex.items(), *anchors_ex.items()):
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
            for method in methods:
                status, r, secs = res[method][p]
                if status is None:
                    continue
                extra, k, literals, bins = {}, int(pred[own][i]), None, None
                if r is not None:
                    literals = r["literals"]     # scored for the model's class k, whatever the explainer's
                    if family(method) == "stlrocket":
                        extra = {"rule": json.dumps(r["literals"]), "lcb_train": r["lcb"]}
                    elif family(method) == "stlrocket_nosf":
                        extra = {"rule": json.dumps(r["literals"]), "lcb_train": r["lcb"],
                                 "n_cross": sum(s < 0 for _, _, s in r["literals"])}
                    elif method in ("axp", "iaxp"):
                        extra = {"rule": json.dumps(r["literals"]), "n_features": len(r["features"])}
                    elif method in piaxp:
                        extra = {"rule": json.dumps(r["literals"]), "n_features": len(r["features"]),
                                 "est_precision": r["est_precision"]}
                    elif method == "lore":
                        extra = {"rule": json.dumps(r["literals"]), "fidelity": r["fidelity"], "n_calls": r["n_calls"],
                                 "rule_class": r["k"]}
                    elif family(method) == "lux":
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
        log(f"{own}: {len(idx)} series explained, s/series: "
            + ", ".join(f"{m} {np.nanmean([x[2] for x in res[m]]) if any(x[0] != 'skipped' for x in res[m]) else np.nan:.3g}"
                        f" ({sum(x[0] == 'ok' for x in res[m])} ok)" for m in methods))

    inst = pd.DataFrame(rows)

    summary = []
    for m in methods:
        d = inst[(inst.method == m) & (inst.split == "test") & (inst.status != "skipped")]
        found = d[d.found]
        summary.append({
            "dataset": dataset, "run": run_id, "method": m, "n_explained": len(d),
            "found": float(d.found.mean()) if len(d) else np.nan,
            "mean_precision_test": float(found.precision_test.mean()) if len(found) else np.nan,
            "mean_coverage_test": float(found.coverage_test.mean()) if len(found) else np.nan,
            "mean_precision_train": float(found.precision_train.mean()) if len(found) else np.nan,
            "mean_length": float(found.length.mean()) if len(found) else np.nan,
            "median_beta_test": float(found.beta.median()) if len(found) else np.nan,
            "share_beta_pos_test": float((found.beta.dropna() > 0).mean()) if len(found) else np.nan,
            "time_s": float(d.time_s.mean()) if len(d) else np.nan})
    summary = pd.DataFrame(summary)
    if append:      # merge the added methods into the run's files
        def merge(path, new, read=pd.read_csv):
            old = read(path)
            pd.concat([old[~old.method.isin(methods)], new], ignore_index=True).to_csv(path, index=False)
        merge(f"{prefix}.instances.csv.gz", inst)
        merge(f"{prefix}.summary.csv", summary)
        prev.setdefault("added", {}).update({m: {"args": vars(args), "time_s": time.perf_counter() - t0}
                                             for m in methods})
        done_path.write_text(json.dumps(prev, indent=1, default=float))
    else:
        inst.to_csv(f"{prefix}.instances.csv.gz", index=False)
        summary.to_csv(f"{prefix}.summary.csv", index=False)
        done.update(status="ok", times_s=times, total_s=time.perf_counter() - t0)
        done_path.write_text(json.dumps(done, indent=1, default=float))
    summary = summary.to_dict("records")
    for s in summary:
        log(f"  {s['method']:10s} test precision {s['mean_precision_test']:.3f}, coverage "
            f"{s['mean_coverage_test']:.3f}, length {s['mean_length']:.2f}, {s['time_s']:.3g} s/series")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--runs", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--n_formulas", type=int, default=10000)
    p.add_argument("--cv", type=int, default=3)
    p.add_argument("--cut_point", type=float, default=1.0)
    defaults = ir.RuleConfig()
    p.add_argument("--confidence", type=float, nargs="+", default=[defaults.confidence],
                   help="confidence (alpha) of the Wilson bound; several values give the methods stlrocket@<alpha>")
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
    p.add_argument("--lux_max_depth", type=float, nargs="+", default=[float("inf")],
                   help="LUX: depth of its tree (inf: no limit, the default); several values give the "
                        "methods lux@<depth>")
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
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=["test"],
                   help="splits whose series are explained")
    p.add_argument("--sampled_max_explained", type=int, default=None,
                   help="LORE, LUX, Anchors: the first series of those explained per split (default: all)")
    p.add_argument("--skip", nargs="*", default=["stlrocket_nosf"], choices=list(METHODS[1:]),
                   help="methods not to run (default: the semantic-fidelity ablation)")
    p.add_argument("--base_seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
                   help="processes for ours, LORE, LUX and Anchors")
    p.add_argument("--out_dir", default="results/instance_comparison")
    args = p.parse_args()
    for dataset in args.datasets:
        for run_id in args.runs:
            run(args, dataset, run_id)


if __name__ == "__main__":
    main()
