#!/usr/bin/env python
"""
Test-set comparison of STLRocket's classifier with other classifiers (no explanations). Every
method is trained on the official train split and evaluated on the official test split of
each dataset, both preprocessed as in the experiments (stlrocket.data.load_dataset: each
variable standardized on train). Run r uses seed = base_seed + r for
every random choice of every method. With --resample, run r is also trained and tested on
resample r of the dataset (load_dataset(resample=r)): run 0 is the official split, run r > 0
a stratified resample with the same train size and train class counts.

    python scripts/run_comparison.py --datasets ERing --runs 0 1 [--methods stlrocket minirocket ...]

Methods (METHODS):
  stlrocket          the pipeline of the experiments: formula bank (depth, M) and lasso
                     (classifier.train_classifier: no intercept, balanced weights,
                     stratified CV on balanced accuracy, cut_point standard errors)
  stl_tree           DecisionTreeClassifier(class_weight="balanced") on the same STL feature
                     matrix as stlrocket (built once per run and shared), max_depth in
                     baselines.classification.tree.DEPTHS (1, 3, 5, 7 or unlimited) chosen by CV on balanced
                     accuracy over the same folds, ties to the shallower tree
  stl_ridge          ablation: the same STL feature matrix with the classifier of
                     MiniRocketClassifier, StandardScaler(with_mean=False) and
                     RidgeClassifierCV(alphas=logspace(-3, 3, 10)); differs from minirocket only
                     in the feature map and from stlrocket only in the classifier
  minirocket         aeon MiniRocketClassifier, default parameters; series shorter than 9
                     time steps (PenDigits) are zero-padded to 9 (ROCKET_MIN_LENGTH)
  multirockethydra   aeon MultiRocketHydraClassifier, default parameters; series zero-padded
                     to 10 (MULTIROCKET_MIN_LENGTH)
  mrseql             aeon MrSEQLClassifier, default parameters; univariate only, so on
                     multivariate data one MrSEQL per channel, fitted in parallel, with
                     probabilities summed as in aeon's ClassifierChannelEnsemble; recorded
                     as "mode"
  bombara            decision tree of STL primitives learned from the series, after Bombara and
                     Belta 2021 (baselines.classification.stldecisiontree): primitives P1 and P2, multiclass information
                     gain on balanced class weights, PSO (--pso_particles, --pso_iter) over the
                     time parameters with the exact threshold; max depth in stldecisiontree.DEPTHS
                     (1, 3, 5, 7 or unlimited, as stl_tree) chosen by CV on balanced accuracy
                     over the same folds, ties to the shallower tree
  minirocket_lasso   ablation: aeon MiniRocket transform fitted on train, each feature
                     standardized with its class-balanced train mean and std, as the STL
                     features (constant features set to 0), then exactly the lasso of
                     stlrocket; only the feature map differs
  catch22            aeon Catch22Classifier, default parameters (catch24 features per channel,
                     random forest)
  rocket             aeon RocketClassifier, default parameters (10000 kernels, ridge); series
                     zero-padded to 9 (ROCKET_MIN_LENGTH)
  quant              aeon QUANTClassifier, default parameters (quantiles of dyadic intervals,
                     extra trees; one core, aeon exposes no n_jobs)
  drcif              aeon DrCIFClassifier, default parameters (200 interval trees on catch22 and
                     summary features of the series, its first difference and periodogram)
  rdst               aeon RDSTClassifier, default parameters (10000 random dilated shapelets, ridge)
  dtw_d              1-NN with dependent DTW (one warping path for all channels, as DTW_D in the
                     bake off of Ruiz et al. 2021), full window: aeon
                     KNeighborsTimeSeriesClassifier(distance="dtw", n_neighbors=1); not predicted
                     on train (each series is its own neighbour), so bacc_train and acc_train are null
  tlinet             TLINet, after Li, Cai, Vasile and Tron 2023 (baselines.classification.tlinet): STL formula
                     learned end to end by gradient descent, 3 predicates per variable, one-vs-rest
                     with class-balanced hinge, prediction by the authors' evaluation of the hard
                     network (the exact STL semantics of its formulas recorded as bacc_*_exact);
                     architecture in tlinet.ARCHITECTURES (one clause, or two layers of 2
                     or 4 clauses) chosen by CV on balanced accuracy over the same folds, ties to
                     the simpler one; --tlinet_epochs epochs (500, the authors')
  roge               ROGE, after Nenzi, Silvetti, Bartocci and Bortolussi 2018 (baselines.classification.roge,
                     the roge package unchanged): one STL formula per binary problem, by a genetic
                     algorithm on the structure and GP-UCB on the parameters maximizing the
                     discrimination G, then the threshold shift; one-vs-rest, a series to the class
                     of largest robustness (two classes: one formula for class 1); its default
                     settings (--roge_ng generations), population capped at --roge_ne_max by
                     sampling the templates; no CV (no capacity hyperparameter)
  bustle             BUSTLE, after Pigozzi, Medvet and Nenzi 2024 (baselines.classification.bustle, the
                     authors' Java code unchanged, installed by scripts/setup_bustle.sh): one STL formula
                     per binary problem by grammar-guided GP on the structure with a GP-based local
                     search of the parameters (its Main: population 500, 50 generations), one-vs-rest
                     as roge; series min-max scaled with the train bounds; each binary run stops at the
                     first generation past --bustle_time_limit seconds (the generations reached are
                     recorded); models run --bustle_parallel at a time, each on n_jobs / that threads;
                     no CV

Written to OUT_DIR/<dataset>/run<r>/:
  <method>.json      balanced accuracy and accuracy on train and test, fit and predict times,
                     and per-method details (stlrocket and minirocket_lasso: lambda and
                     number of selected features; stl_tree: chosen depth (null: unlimited), depth,
                     leaves and CV scores; bombara: the same, and the node count of each
                     class's STL formula; tlinet: architecture, CV scores, formula sizes and training diagnostics;
                     stl_ridge: alpha; mrseql: mode). Written last, so it marks the method as complete
  formulas.pkl.gz,   the formula bank and feature scales (sigma) of the run, written with the
  bank_stats.npz     STL features
  stl_tree.pkl       the fitted tree, which with the bank gives the STL formula of each leaf
                     (baselines.classification.tree.path_formulas)
  bombara_tree.json  the fitted Bombara tree: every node's split (primitive kind, variable,
                     time parameters, threshold) and weighted class counts
  tlinet_formulas.json  the STL formula of every TLINet model (one per class, or one for class
                     1 with two classes), with its size and the configuration
  bustle_formulas.json  the STL formula of every BUSTLE model, with its G, size, seed, generations
                     reached, fit time and per-generation log, and the min-max bounds
  roge_formulas.json the shifted STL formula of every ROGE model (one per class, or one for class
                     1 with two classes), with the formula before the shift, its G, size, seed
                     and the per-generation history

Methods whose json exists are skipped. The STL feature matrix is computed only if a method
needing it is not complete; with --feature_cache it is also saved, and loaded by later jobs.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.classification import stldecisiontree
from stlrocket.classifier import available_cpus, cv_splitter, train_classifier
from stlrocket.config import ExperimentConfig
from stlrocket.data import load_dataset
from stlrocket.features import build_formula_bank
from baselines.classification.tree import train_tree

ROCKET_MIN_LENGTH = 9   # shortest series MiniRocket accepts
# MultiRocket also reads the first-order difference of each series, one step shorter: aeon
# accepts 9 time steps but then fails ("unable to broadcast"), so it needs 10
MULTIROCKET_MIN_LENGTH = 10
METHODS = ("stlrocket", "stl_tree", "stl_ridge", "minirocket", "multirockethydra", "mrseql", "minirocket_lasso",
           "bombara", "catch22", "rocket", "quant", "drcif", "rdst", "dtw_d", "tlinet", "roge", "bustle")
# settings of the experiments each method depends on, recorded in its json
LASSO_SETTINGS = {"stlrocket": ("depth", "n_formulas", "cv", "cut_point"), "stl_tree": ("depth", "n_formulas", "cv"),
                  "minirocket_lasso": ("cv", "cut_point"), "bombara": ("cv", "pso_particles", "pso_iter"), "tlinet": ("cv", "tlinet_epochs"), "roge": ("roge_ng", "roge_ne_max"),
                  "bustle": ("bustle_time_limit", "bustle_generations", "bustle_parallel")}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def scores(y_tr, p_tr, y_te, p_te) -> dict:
    return {"bacc_train": float(balanced_accuracy_score(y_tr, p_tr)),
            "bacc_test": float(balanced_accuracy_score(y_te, p_te)),
            "acc_train": float(np.mean(np.asarray(y_tr) == np.asarray(p_tr))),
            "acc_test": float(np.mean(np.asarray(y_te) == np.asarray(p_te)))}


def lasso_predict(model, F):
    return np.asarray(model.predict(F)).reshape(len(F), -1)[:, 0]


def lasso_details(model) -> dict:
    coef = np.asarray(model.coef_)
    return {"lambda": float(np.atleast_1d(model.lambda_best_)[0]), "n_features": int(coef.shape[1]),
            "n_selected": int(np.any(coef != 0, axis=0).sum())}


class STLFeatures:
    """The STL feature matrix of a run, built at most once (or loaded from the cache)."""

    def __init__(self, args, out: Path, X_tr, y_tr, X_te, cfg: ExperimentConfig, seed: int, stem: str):
        self.args, self.out, self.X_tr, self.y_tr, self.X_te, self.cfg, self.seed = args, out, X_tr, y_tr, X_te, cfg, seed
        self.cache = Path(args.feature_cache) / f"{stem}.npz" if args.feature_cache else None
        self._F = None

    def get(self):
        if self._F is None:
            t = time.perf_counter()
            if self.cache is not None and self.cache.exists():
                z = np.load(self.cache)
                self._F = (z["F_tr"], z["F_te"], float(z["time_s"]))
                log(f"  STL features loaded from {self.cache}")
            else:
                formulas, F_tr, F_te, sigma = build_formula_bank(self.X_tr, self.X_te, self.y_tr, self.cfg, self.seed)
                elapsed = time.perf_counter() - t
                with gzip.open(self.out / "formulas.pkl.gz", "wb") as f:
                    pickle.dump(formulas, f)
                np.savez(self.out / "bank_stats.npz", sigma=sigma)
                if self.cache is not None:
                    self.cache.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(self.cache, F_tr=F_tr, F_te=F_te, time_s=elapsed)
                self._F = (F_tr, F_te, elapsed)
                log(f"  STL features: {F_tr.shape[1]} formulae in {elapsed:.0f} s")
        return self._F


def run_stlrocket(ctx) -> dict:
    F_tr, F_te, feat_s = ctx["stl"].get()
    t = time.perf_counter()
    model = train_classifier(F_tr, ctx["y_tr"], ctx["cfg"], seed=ctx["seed"])
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    p_te = lasso_predict(model, F_te)
    return {**scores(ctx["y_tr"], lasso_predict(model, F_tr), ctx["y_te"], p_te),
            "features_s": feat_s, "fit_s": fit_s, "predict_s": time.perf_counter() - t, **lasso_details(model)}


def run_stl_tree(ctx) -> dict:
    F_tr, F_te, feat_s = ctx["stl"].get()
    t = time.perf_counter()
    search = train_tree(F_tr, ctx["y_tr"], ctx["args"].cv, ctx["seed"], n_jobs=ctx["n_jobs"])
    fit_s = time.perf_counter() - t
    tree = search.best_estimator_
    with open(ctx["out"] / "stl_tree.pkl", "wb") as f:
        pickle.dump(tree, f)
    t = time.perf_counter()
    p_te = tree.predict(F_te)
    return {**scores(ctx["y_tr"], tree.predict(F_tr), ctx["y_te"], p_te),
            "features_s": feat_s, "fit_s": fit_s, "predict_s": time.perf_counter() - t,
            "max_depth": search.best_params_["max_depth"], "depth": int(tree.get_depth()),
            "n_leaves": int(tree.get_n_leaves()), "n_splits": int(search.n_splits_),
            "cv_bacc": {str(d): float(s) for d, s in zip(search.cv_results_["param_max_depth"],
                                                        search.cv_results_["mean_test_score"])}}


def run_bombara(ctx) -> dict:
    args, X_tr, y_tr, seed = ctx["args"], ctx["X_tr"], ctx["y_tr"], ctx["seed"]
    cfg = stldecisiontree.PSOConfig(n_particles=args.pso_particles, n_iter=args.pso_iter)
    t = time.perf_counter()
    folds = list(cv_splitter(y_tr, args.cv, seed).split(X_tr, y_tr))
    depth, cv_bacc = stldecisiontree.choose_depth(X_tr, y_tr, folds, seed, cfg=cfg, n_jobs=ctx["n_jobs"])
    tree = stldecisiontree.fit_tree(X_tr, y_tr, depth, seed, cfg, ctx["n_jobs"])
    fit_s = time.perf_counter() - t
    (ctx["out"] / "bombara_tree.json").write_text(json.dumps(tree.to_json()))
    t = time.perf_counter()
    p_te = tree.predict(ctx["X_te"])
    predict_s = time.perf_counter() - t
    sizes = stldecisiontree.formula_sizes(tree)
    return {**scores(y_tr, tree.predict(X_tr), ctx["y_te"], p_te),
            "fit_s": fit_s, "predict_s": predict_s, "max_depth": depth, "depth": tree.depth(),
            "n_leaves": tree.n_leaves(), "formula_size": int(sum(sizes)), "class_formula_sizes": sizes,
            "cv_bacc": {str(d): s for d, s in cv_bacc.items()}, "pso": dataclasses.asdict(cfg)}


def run_tlinet(ctx) -> dict:
    from baselines.classification import tlinet
    args, X_tr, y_tr, seed = ctx["args"], ctx["X_tr"], ctx["y_tr"], ctx["seed"]
    cfg = tlinet.TLINetConfig(epochs=args.tlinet_epochs)
    t = time.perf_counter()
    folds = list(cv_splitter(y_tr, args.cv, seed).split(X_tr, y_tr))
    arch, cv_bacc = tlinet.choose_architecture(X_tr, y_tr, folds, seed, cfg, device=args.device)
    clf = tlinet.TLINetClassifier(arch, cfg, seed, args.device).fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t
    (ctx["out"] / "tlinet_formulas.json").write_text(json.dumps(clf.to_json(), indent=1))
    t = time.perf_counter()
    p_te = clf.predict(ctx["X_te"])
    predict_s = time.perf_counter() - t
    sizes = clf.formula_sizes()
    exact = scores(y_tr, clf.predict(X_tr, "exact"), ctx["y_te"], clf.predict(ctx["X_te"], "exact"))
    return {**scores(y_tr, clf.predict(X_tr), ctx["y_te"], p_te),
            **{f"{k}_exact": v for k, v in exact.items()}, "semantics": cfg.semantics,
            "fit_s": fit_s, "predict_s": predict_s, "n_clauses": arch,
            "cv_bacc": {str(a): s for a, s in cv_bacc.items()},
            "formula_size": int(sum(sizes)), "class_formula_sizes": sizes, "refit_s": clf.fit_s_,
            **{k: v for k, v in clf.diagnostics_.items() if k not in ("n_clauses", "bacc_train_exact")}}


def run_roge(ctx) -> dict:
    from baselines.classification import roge
    args, X_tr, y_tr = ctx["args"], ctx["X_tr"], ctx["y_tr"]
    opts = roge.ROGEOptions(ng=args.roge_ng, ne_max=args.roge_ne_max)
    t = time.perf_counter()
    clf = roge.ROGEClassifier(opts, ctx["seed"], ctx["n_jobs"]).fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t
    (ctx["out"] / "roge_formulas.json").write_text(json.dumps(clf.to_json(), indent=1))
    t = time.perf_counter()
    p_te = clf.predict(ctx["X_te"])
    predict_s = time.perf_counter() - t
    sizes = clf.formula_sizes()
    return {**scores(y_tr, clf.predict(X_tr), ctx["y_te"], p_te),
            "fit_s": fit_s, "predict_s": predict_s, "formula_size": int(sum(sizes)),
            "class_formula_sizes": sizes, "G": [m["G"] for m in clf.models_],
            "model_fit_s": [m["fit_s"] for m in clf.models_], "ne": clf.models_[0]["ne"],
            "options": dataclasses.asdict(opts)}


def run_bustle(ctx) -> dict:
    from baselines.classification import bustle
    args, X_tr, y_tr, X_te = ctx["args"], ctx["X_tr"], ctx["y_tr"], ctx["X_te"]
    opts = bustle.BUSTLEOptions(generations=args.bustle_generations, time_limit_s=args.bustle_time_limit)
    t = time.perf_counter()
    clf = bustle.BUSTLEClassifier(opts, ctx["seed"], ctx["n_jobs"], args.bustle_parallel).fit(X_tr, y_tr, X_te)
    fit_s = time.perf_counter() - t
    (ctx["out"] / "bustle_formulas.json").write_text(json.dumps(clf.to_json(), indent=1))
    t = time.perf_counter()
    p_te = clf.predict(X_te)   # the robustness was computed in fit
    predict_s = time.perf_counter() - t
    sizes = clf.formula_sizes()
    gens = [m["generations"] for m in clf.models_]
    return {**scores(y_tr, clf.predict(X_tr), ctx["y_te"], p_te),
            "fit_s": fit_s, "predict_s": predict_s, "formula_size": int(sum(sizes)),
            "class_formula_sizes": sizes, "G": [m["G"] for m in clf.models_],
            "model_fit_s": [m["fit_s"] for m in clf.models_], "generations": gens,
            "complete": all(g >= opts.generations for g in gens), "n_parallel": clf.n_parallel_,
            "threads": clf.threads_, "options": dataclasses.asdict(opts)}


def run_stl_ridge(ctx) -> dict:
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    F_tr, F_te, feat_s = ctx["stl"].get()
    t = time.perf_counter()
    # the classifier of aeon's MiniRocketClassifier with its defaults (no class weights)
    clf = make_pipeline(StandardScaler(with_mean=False), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))
    clf.fit(F_tr, ctx["y_tr"])
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    p_te = clf.predict(F_te)
    return {**scores(ctx["y_tr"], clf.predict(F_tr), ctx["y_te"], p_te),
            "features_s": feat_s, "fit_s": fit_s, "predict_s": time.perf_counter() - t,
            "alpha": float(clf[-1].alpha_)}


def pad_series(X_tr, X_te, min_length: int):
    """Zero-pad the series at the end up to min_length time steps (MiniRocket and MultiRocket
    need at least ROCKET_MIN_LENGTH, more than PenDigits has). The series are standardized,
    so 0 is the train mean of each variable. Returns X_tr, X_te and the details to record."""
    T = X_tr.shape[2]
    if T >= min_length:
        return X_tr, X_te, {}
    pad = ((0, 0), (0, 0), (0, min_length - T))
    return np.pad(X_tr, pad), np.pad(X_te, pad), {"padded_from": int(T), "padded_to": int(min_length)}


def run_aeon(ctx, make, min_length: int = 0, dtype=None) -> dict:
    """Fit and evaluate the aeon classifier make(ctx) returns, as (classifier, details), on
    the series zero-padded to min_length (pad_series), cast to dtype if given."""
    clf, details = make(ctx)
    X_tr, X_te, padded = pad_series(ctx["X_tr"], ctx["X_te"], min_length)
    if dtype is not None:
        X_tr, X_te = X_tr.astype(dtype), X_te.astype(dtype)
    t = time.perf_counter()
    clf.fit(X_tr, ctx["y_tr"])
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    p_te = clf.predict(X_te)
    predict_s = time.perf_counter() - t
    return {**scores(ctx["y_tr"], clf.predict(X_tr), ctx["y_te"], p_te),
            "fit_s": fit_s, "predict_s": predict_s, **details, **padded}


def make_minirocket(ctx):
    from aeon.classification.convolution_based import MiniRocketClassifier
    return MiniRocketClassifier(n_jobs=ctx["n_jobs"], random_state=ctx["seed"]), {}


def make_multirockethydra(ctx):
    from aeon.classification.convolution_based import MultiRocketHydraClassifier
    return MultiRocketHydraClassifier(n_jobs=ctx["n_jobs"], random_state=ctx["seed"]), {}


def make_catch22(ctx):
    from aeon.classification.feature_based import Catch22Classifier
    return Catch22Classifier(n_jobs=ctx["n_jobs"], random_state=ctx["seed"]), {}


def make_rocket(ctx):
    from aeon.classification.convolution_based import RocketClassifier
    return RocketClassifier(n_jobs=ctx["n_jobs"], random_state=ctx["seed"]), {}


def make_quant(ctx):
    from aeon.classification.interval_based import QUANTClassifier
    return QUANTClassifier(random_state=ctx["seed"]), {}


def make_drcif(ctx):
    from aeon.classification.interval_based import DrCIFClassifier
    return DrCIFClassifier(n_jobs=ctx["n_jobs"], random_state=ctx["seed"]), {}


def make_rdst(ctx):
    from aeon.classification.shapelet_based import RDSTClassifier
    return RDSTClassifier(n_jobs=ctx["n_jobs"], random_state=ctx["seed"]), {}


def run_dtw_d(ctx) -> dict:
    """1-NN DTW_D, full window. Not predicted on train: every train series is its own nearest
    neighbour at distance 0, so the train score is trivially 1 and would cost N_tr^2 DTWs."""
    from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
    clf = KNeighborsTimeSeriesClassifier(n_neighbors=1, distance="dtw", n_jobs=ctx["n_jobs"])
    t = time.perf_counter()
    clf.fit(ctx["X_tr"], ctx["y_tr"])
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    p_te = clf.predict(ctx["X_te"])
    predict_s = time.perf_counter() - t
    return {"bacc_train": None, "acc_train": None,
            "bacc_test": float(balanced_accuracy_score(ctx["y_te"], p_te)),
            "acc_test": float(np.mean(np.asarray(ctx["y_te"]) == np.asarray(p_te))),
            "fit_s": fit_s, "predict_s": predict_s, "distance": "dtw", "window": None}


def _channel_proba(make, X_tr, y_tr, X_te):
    """Fit make() on one channel; its classes and class probabilities on train and test."""
    clf = make().fit(X_tr, y_tr)
    return list(clf.classes_), clf.predict_proba(X_tr), clf.predict_proba(X_te)


def channel_ensemble(make, X_tr, y_tr, X_te, n_jobs: int, seed: int):
    """Train and test predictions of aeon's ClassifierChannelEnsemble(channels=["all-split"],
    majority_vote=False, random_state=seed), with the channels fitted in parallel (aeon fits
    them one after the other): one make() per channel, class probabilities summed, ties
    broken at random as aeon does. Each worker fits and predicts its own channel and returns
    only probabilities, so the fitted models never have to be pickled."""
    from joblib import Parallel, delayed
    from sklearn.utils import check_random_state
    out = Parallel(n_jobs=n_jobs)(delayed(_channel_proba)(make, X_tr[:, [c]], y_tr, X_te[:, [c]])
                                  for c in range(X_tr.shape[1]))
    classes = np.unique(y_tr)
    assert all(o[0] == list(classes) for o in out)

    def predict(i):
        dists = sum(o[i] for o in out)
        rng = check_random_state(seed)   # a fresh generator per predict call, as in aeon
        return np.array([classes[int(rng.choice(np.flatnonzero(p == p.max())))]
                         for p in dists / dists.sum(axis=1, keepdims=True)])

    return predict(1), predict(2)


def run_mrseql(ctx) -> dict:
    """MrSEQLClassifier with default parameters; it is univariate only, so on multivariate
    data one per channel (channel_ensemble). The times of the channel ensemble include
    prediction, which runs in the same workers."""
    from aeon.classification.dictionary_based import MrSEQLClassifier
    if MrSEQLClassifier.get_class_tag("capability:multivariate") or ctx["X_tr"].shape[1] == 1:
        return run_aeon(ctx, lambda _: (MrSEQLClassifier(), {"mode": "native"}))
    t = time.perf_counter()
    p_tr, p_te = channel_ensemble(MrSEQLClassifier, ctx["X_tr"], ctx["y_tr"], ctx["X_te"], ctx["n_jobs"],
                                  ctx["seed"])
    return {**scores(ctx["y_tr"], p_tr, ctx["y_te"], p_te), "fit_s": time.perf_counter() - t, "predict_s": None,
            "mode": "channel_ensemble", "n_channels": int(ctx["X_tr"].shape[1])}


def run_minirocket_lasso(ctx) -> dict:
    from aeon.transformations.collection.convolution_based import MiniRocket
    t = time.perf_counter()
    transform = MiniRocket(n_jobs=ctx["n_jobs"], random_state=ctx["seed"])
    X_tr, X_te, padded = pad_series(ctx["X_tr"], ctx["X_te"], ROCKET_MIN_LENGTH)
    Z_tr = np.asarray(transform.fit_transform(X_tr), dtype=np.float64)
    Z_te = np.asarray(transform.transform(X_te), dtype=np.float64)
    # standardized with the class-balanced train statistics, as the STL features
    # (features._center_and_scale); constant columns are 0
    w = compute_sample_weight("balanced", ctx["y_tr"])
    mean = np.average(Z_tr, axis=0, weights=w)
    std = np.sqrt(np.average((Z_tr - mean) ** 2, axis=0, weights=w))
    const = std <= 1e-12 * np.maximum(np.abs(Z_tr).max(axis=0), 1.0)
    std[const] = 1.0
    Z_tr, Z_te = (Z_tr - mean) / std, (Z_te - mean) / std
    Z_tr[:, const], Z_te[:, const] = 0.0, 0.0
    feat_s = time.perf_counter() - t
    t = time.perf_counter()
    model = train_classifier(Z_tr, ctx["y_tr"], ctx["cfg"], seed=ctx["seed"])
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    p_te = lasso_predict(model, Z_te)
    return {**scores(ctx["y_tr"], lasso_predict(model, Z_tr), ctx["y_te"], p_te),
            "features_s": feat_s, "fit_s": fit_s, "predict_s": time.perf_counter() - t,
            "n_constant": int(const.sum()), **lasso_details(model), **padded}


RUNNERS = {
    "stlrocket": run_stlrocket,
    "stl_tree": run_stl_tree,
    "stl_ridge": run_stl_ridge,
    "minirocket": lambda ctx: run_aeon(ctx, make_minirocket, ROCKET_MIN_LENGTH),
    "multirockethydra": lambda ctx: run_aeon(ctx, make_multirockethydra, MULTIROCKET_MIN_LENGTH),
    "mrseql": run_mrseql,
    "minirocket_lasso": run_minirocket_lasso,
    "bombara": run_bombara,
    "catch22": lambda ctx: run_aeon(ctx, make_catch22),
    "rocket": lambda ctx: run_aeon(ctx, make_rocket, ROCKET_MIN_LENGTH),
    "quant": lambda ctx: run_aeon(ctx, make_quant),
    "drcif": lambda ctx: run_aeon(ctx, make_drcif),
    # RDST's numba kernels mix its float64 shapelet buffers with X and fail on float32
    "rdst": lambda ctx: run_aeon(ctx, make_rdst, dtype=np.float64),
    "dtw_d": run_dtw_d,
    "tlinet": run_tlinet,
    "roge": run_roge,
    "bustle": run_bustle,
}


def run(args, dataset: str, run_id: int) -> None:
    out = Path(args.out_dir) / dataset / f"run{run_id}"
    todo = [m for m in args.methods if not (out / f"{m}.json").exists()]
    if not todo:
        log(f"{dataset} run {run_id}: already complete, skipped")
        return
    out.mkdir(parents=True, exist_ok=True)
    seed = args.base_seed + run_id
    resample = run_id if args.resample else 0
    X_tr, y_tr, X_te, y_te = load_dataset(dataset, resample=resample)
    cfg = ExperimentConfig(
        dataset=dataset, n_formulas=args.n_formulas, depth_max=args.depth, until_weight=0.0,
        cv=args.cv, cut_point=args.cut_point, fit_intercept=False, base_seed=args.base_seed,
        device=args.device,
    )
    ctx = {"args": args, "out": out, "seed": seed, "cfg": cfg, "n_jobs": args.n_jobs,
           "X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te,
           "stl": STLFeatures(args, out, X_tr, y_tr, X_te, cfg, seed,
                                f"{dataset}_run{run_id}" + (f"_resample{resample}" if args.resample else ""))}
    log(f"{dataset} run {run_id} (resample {resample}): {len(X_tr)} train / {len(X_te)} test series, shape {X_tr.shape[1:]}, "
        f"methods {todo}")
    base = {"dataset": dataset, "run": run_id, "seed": seed, "resample": resample, "n_train": len(X_tr), "n_test": len(X_te),
            "n_channels": int(X_tr.shape[1]), "length": int(X_tr.shape[2]), "n_classes": int(len(np.unique(y_tr)))}
    for method in todo:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                res = RUNNERS[method](ctx)
        except Exception as e:   # one failing method must not lose the others
            log(f"  {method}: FAILED, {type(e).__name__}: {e}")
            if args.raise_errors:
                raise
            continue
        if method in LASSO_SETTINGS:
            res["settings"] = {k: getattr(args, k) for k in LASSO_SETTINGS[method]}
        (out / f"{method}.json").write_text(json.dumps({**base, "method": method, **res}, indent=1))
        train = "n/a" if res["bacc_train"] is None else f"{res['bacc_train']:.3f}"
        log(f"  {method}: balanced accuracy test {res['bacc_test']:.3f} (train {train}), "
            f"fit {res['fit_s']:.0f} s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--runs", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--n_formulas", type=int, default=10000)
    p.add_argument("--cv", type=int, default=3)
    p.add_argument("--cut_point", type=float, default=1.0)
    p.add_argument("--base_seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--n_jobs", type=int, default=available_cpus())
    p.add_argument("--pso_particles", type=int, default=stldecisiontree.PSOConfig.n_particles, help="bombara: swarm size")
    p.add_argument("--pso_iter", type=int, default=stldecisiontree.PSOConfig.n_iter, help="bombara: PSO iterations")
    p.add_argument("--tlinet_epochs", type=int, default=500, help="tlinet: training epochs")
    p.add_argument("--roge_ng", type=int, default=3, help="roge: generations")
    p.add_argument("--roge_ne_max", type=int, default=54,
                   help="roge: population cap (templates sampled when they exceed it)")
    p.add_argument("--bustle_time_limit", type=float, default=3600.0,
                   help="bustle: wall seconds per binary model, checked between generations")
    p.add_argument("--bustle_generations", type=int, default=50, help="bustle: generations (BUSTLE's Main: 50)")
    p.add_argument("--bustle_parallel", type=int, default=None,
                   help="bustle: models run at a time (default: as many as n_jobs allows); fewer saves memory")
    p.add_argument("--resample", action="store_true",
                   help="run r on resample r of the dataset (0: the official split) instead of the official split")
    p.add_argument("--feature_cache", default=None, help="directory where STL feature matrices are saved and reused")
    p.add_argument("--raise_errors", action="store_true", help="stop at the first failing method")
    p.add_argument("--out_dir", default="results/comparison_balanced")
    args = p.parse_args()
    for dataset in args.datasets:
        for run_id in args.runs:
            run(args, dataset, run_id)


if __name__ == "__main__":
    main()
