"""Instance rules (paper, Section "Explanations").

An instance rule L(tau) for the prediction k = f(tau) is a conjunction of literals, one
per reparametrized formula phi_j of the bank (already centred on the train series, see
features.build_formula_bank). Literal (j, e, s), with x_j = rho(phi_j, .) / sigma_j,
direction e = sgn(x_j(tau)) and cut s >= 0, holds on tau' iff e * x_j(tau') > s, i.e. iff
rho(phi_j, tau') lies beyond c = e * s * sigma_j on the same side of 0 as tau. By the
robustness shift property this is the STL formula phi_j^{-|c|} (e > 0) or
Not(phi_j)^{-|c|} (e < 0), so the whole search runs on the scaled train feature matrix
and STL is only evaluated to build the final formula (to_stl).

Rules are consistent: every literal holds on tau (0 <= s < e * x_j(tau)). Counts are
taken on the train set w.r.t. reference labels, the model's predictions: the support of
a rule is the number of train series satisfying it, TP the number of those predicted as
k. Among the consistent rules satisfied by at least one train series, the search maximises the Wilson
lower confidence bound of the precision TP / support (wilson_lower), which favours rules
that are both precise and supported by many series.

The STL formula of a rule is the conjunction of its literals (to_stl), with no further
simplification.

Semantic fidelity (paper, Problem Statement) is the restriction s >= 0: every series covered by
a literal lies on the same side of 0 as tau, i.e. agrees with tau on the satisfaction of phi_j.
RuleConfig(semantic_fidelity=False) lifts it for the ablation: cuts may also lie below 0
(s < e * x_j(tau) only), so a literal still holds on tau but can cover series that disagree with
it on phi_j; the direction e stays sgn(x_j(tau)).
"""
from __future__ import annotations

import copy
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, reduce
from statistics import NormalDist

import numpy as np
from torcheck.stl import And, Not

from .features import shift_atom_thresholds


@dataclass
class RuleConfig:
    """Hyperparameters of instance rules."""
    confidence: float = 0.95             # confidence level of the Wilson lower bound
    semantic_fidelity: bool = True       # cuts s >= 0 only (False: the ablation, any s < e x_j(tau))


def model_logits_matrix(model) -> np.ndarray:
    """(K, M) logit weights of a glmnet LogitNet without intercept. Binomial models
    store one row w with logit(class 1) = w x, i.e. logits (0, w x)."""
    assert np.all(np.asarray(model.intercept_) == 0), "instance rules assume fit_intercept=False"
    W = np.atleast_2d(model.coef_)
    return np.vstack([np.zeros_like(W), W]) if W.shape[0] == 1 else W


def predict_indices(X_feats: np.ndarray, W_full: np.ndarray) -> np.ndarray:
    """Predicted class indices (rows of W_full, i.e. positions in model.classes_)."""
    return np.argmax(X_feats @ W_full.T, axis=1)


def candidate_scores(x: np.ndarray, W_full: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """Predicted class k, scores s_j and candidates J ranked by decreasing s_j, from the
    margin attributions A_lj = (w_kj - w_lj) x_j (paper, "Selecting Candidates"): Gradient x
    Input, s_j = sum_l pi_l A_lj with weights pi_l = P(l|x) / (1 - P(k|x)), and J = {s_j > 0}.
    Unselected formulae (w_.j = 0) and columns constant on train (x_j = 0) have A_.j = 0 and
    are never candidates."""
    z = W_full @ x
    k = int(np.argmax(z))
    others = np.arange(len(z)) != k
    A = (W_full[k] - W_full[others]) * x       # (K-1, M) margin attributions
    P = np.exp(z - z.max())
    P /= P.sum()
    pi = P[others] / max(1.0 - P[k], 1e-300)
    if pi.sum() == 0:   # P(k|x) == 1 in floating point: fall back to uniform weights
        pi = np.full(others.sum(), 1.0 / others.sum())
    s = pi @ A
    J = np.flatnonzero(s > 0)
    return k, s, J[np.argsort(-s[J], kind="stable")]


def cuts(u: np.ndarray, u_tau: float, semantic_fidelity: bool = True) -> np.ndarray:
    """Cut grid of one literal, ascending. u: e * x_j over the (kept) train series,
    u_tau = e * x_j(tau) > 0. A cut s must satisfy 0 <= s < u_tau (consistency, and
    covered series on the same side of 0 as tau: semantic fidelity). The covered set {u > s}
    only changes when s crosses a train value, so each distinct set is represented by
    the midpoint between consecutive distinct train values, plus s = 0. Midpoints also
    keep every train value away from the cut, so feature-space and STL evaluation agree.
    semantic_fidelity=False: also the midpoints below 0 (s < u_tau only)."""
    v = np.unique(u)
    mid = (v[:-1] + v[1:]) / 2
    if not semantic_fidelity:
        return np.unique(np.concatenate([[0.0], mid[mid < u_tau]]))
    return np.concatenate([[0.0], mid[(mid > 0) & (mid < u_tau)]])


def covered(literals: list, X_feats: np.ndarray) -> np.ndarray:
    """Mask of rows of X_feats satisfying every literal (j, e, s)."""
    mask = np.ones(len(X_feats), dtype=bool)
    for j, e, s in literals:
        mask &= e * X_feats[:, j] > s
    return mask


@lru_cache(maxsize=None)
def _z(confidence: float) -> float:
    return NormalDist().inv_cdf(confidence)


def wilson_lower(tp, n, confidence: float = 0.9):
    """One-sided Wilson lower confidence bound of the precision tp / n (0 where n == 0):
    the smallest precision still plausible after tp hits in n series. It is close to
    tp / n for large n and far below it for small n (5/5: 0.75, 28/30: 0.85 at 0.9).
    Works elementwise on arrays."""
    tp, n = np.asarray(tp, dtype=float), np.asarray(n, dtype=float)
    z = _z(confidence)
    z2 = z * z
    with np.errstate(divide="ignore", invalid="ignore"):
        p = tp / n
        lb = (p + z2 / (2 * n) - z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / (1 + z2 / n)
    return np.where(n > 0, lb, 0.0)


def _cut_counts(values: np.ndarray, is_pos: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Support and true-positive counts of {values > s} for every s in grid."""
    all_sorted, pos_sorted = np.sort(values), np.sort(values[is_pos])
    n_cov = len(all_sorted) - np.searchsorted(all_sorted, grid, side="right")
    n_tp = len(pos_sorted) - np.searchsorted(pos_sorted, grid, side="right")
    return n_cov, n_tp


def explain_instance(
    x: np.ndarray,
    W_full: np.ndarray,
    X_tr_feats: np.ndarray,
    ref_labels: np.ndarray,
    cfg: RuleConfig,
    exclude: int | None = None,
    candidates=None,
    construct=None,
) -> dict:
    """Instance rule for the prediction on features x (paper, "Building Instance
    Explanations"): the candidate formulae (candidate_scores) are visited in the order of
    their attribution and become literals as ordered_scan says.

    ref_labels: train class indices counts are taken against, the model's predictions
    f(tau^(i)). exclude: train index of tau when tau is a train series (left out of every
    count). candidates, construct: replacements for candidate_scores and ordered_scan, with
    the same signatures (None: those two).

    Returns dict(k, literals [(j, e, s)], tp, support, precision, lcb, n_candidates), lcb
    the Wilson bound of the rule's train precision. If no rule is satisfied by a train series,
    the rule is the first candidate at cut 0, satisfied by tau alone (support 0, lcb 0), so
    literals is empty only without candidates.
    """
    k, score, J = (candidates or candidate_scores)(x, W_full)
    keep = np.ones(len(X_tr_feats), dtype=bool)
    if exclude is not None:
        keep[exclude] = False
    pos = (ref_labels == k) & keep
    empty = dict(k=k, literals=[], tp=0, support=0, precision=0.0, lcb=0.0, n_candidates=len(J))
    if len(J) == 0:   # cannot happen: some A_lj > 0 for every l, since every margin is positive
        return empty

    eps = np.sign(x[J])
    U = X_tr_feats[:, J] * eps                    # (N, |J|): literal p holds iff U[:, p] > s
    u_tau = x[J] * eps
    grids = [cuts(U[keep, p], u_tau[p], cfg.semantic_fidelity) for p in range(len(J))]

    lits = (construct or ordered_scan)(U, grids, keep, pos, score[J], cfg)
    if not lits:   # no cut of any candidate is satisfied by a train series: the top one at cut 0
        lits = ((0, 0.0),)
    mask = covered([(p, 1.0, s) for p, s in lits], U) & keep
    n, tp = int(mask.sum()), int((mask & pos).sum())
    literals = [(int(J[p]), float(eps[p]), float(s)) for p, s in lits]
    return dict(k=k, literals=literals, tp=tp, support=n, precision=tp / n if n else 0.0,
                lcb=float(wilson_lower(tp, n, cfg.confidence)), n_candidates=len(J))


def literal_options(values: np.ndarray, is_pos: np.ndarray, grid: np.ndarray, cfg: RuleConfig):
    """Cuts of one literal on the series still covered (values, is_pos): of the cuts giving
    the same covered set the middle one, satisfied by at least one series. Returns
    (cut, support, tp, bound) arrays."""
    n_cov, n_tp = _cut_counts(values, is_pos, grid)
    _, first, size = np.unique(-n_cov, return_index=True, return_counts=True)
    idx = first + size // 2
    idx = idx[n_cov[idx] > 0]
    return grid[idx], n_cov[idx], n_tp[idx], wilson_lower(n_tp[idx], n_cov[idx], cfg.confidence)


def ordered_scan(U, grids, keep, pos, score, cfg: RuleConfig):
    """Attribution-ordered construction: the columns of U are visited by decreasing
    attribution score (the order of candidate_scores) and a formula becomes a literal, at its
    cut with the largest Wilson bound given the literals already chosen (then more TP, then
    the looser cut), only if that raises the bound of the rule; otherwise it is skipped and the
    scan goes on down the ranking to its end. There is no cap on the number of literals: each
    formula is visited once, so a rule has at most one literal per candidate. The search is over
    cuts only, so score (the attribution of each column) is not used. A formula with no cut satisfied by a
    train series cannot form a literal and is skipped. Returns the literals (p, s) or None."""
    lits, mask, cur = [], keep.copy(), -np.inf
    for p in range(U.shape[1]):
        cut, n, tp, lcb = literal_options(U[mask, p], pos[mask], grids[p], cfg)
        if len(cut) == 0:
            continue
        c = np.lexsort((cut, -tp, -lcb))[0]
        if lcb[c] > cur:
            lits.append((p, float(cut[c])))
            mask &= U[:, p] > cut[c]
            cur = float(lcb[c])
    return tuple(lits) or None


def explain_instances(X_feats: np.ndarray, W_full: np.ndarray, X_tr_feats: np.ndarray,
                      ref_labels: np.ndarray, cfg: RuleConfig, train: bool = False,
                      n_jobs: int = 1, exclude: list | None = None,
                      candidates=None, construct=None) -> list[dict]:
    """Instance rules for every row of X_feats. train=True: the rows are the train
    series themselves, each left out of its own counts. exclude: for rows that are a
    subset of the train series, the train index of each row, left out likewise. n_jobs > 1: rows split over that
    many worker processes (same rules). candidates, construct: as in explain_instance; with
    n_jobs > 1 they must be module-level functions, which the workers import. Starting the
    workers takes ~15 s (each imports torch), so small problems stay in this process."""
    excl = exclude if exclude is not None else list(range(len(X_feats))) if train else [None] * len(X_feats)
    if n_jobs <= 1 or len(X_feats) * len(X_tr_feats) < MIN_PARALLEL_WORK:
        return [explain_instance(x, W_full, X_tr_feats, ref_labels, cfg, exclude=e,
                                 candidates=candidates, construct=construct)
                for x, e in zip(X_feats, excl)]
    chunks = [c for c in np.array_split(np.arange(len(X_feats)), 4 * n_jobs) if len(c)]
    ctx = multiprocessing.get_context("spawn")   # no fork of a process holding torch threads
    with ProcessPoolExecutor(n_jobs, mp_context=ctx, initializer=_init_worker,
                             initargs=(W_full, X_tr_feats, ref_labels, cfg, candidates, construct)) as ex:
        parts = ex.map(_explain_chunk, [(X_feats[c], [excl[i] for i in c]) for c in chunks])
        return [r for part in parts for r in part]


# Rows x train series below which explain_instances ignores n_jobs: ~1 min of serial work
MIN_PARALLEL_WORK = 200_000
_WORKER: dict = {}


def _init_worker(W_full, X_tr_feats, ref_labels, cfg, candidates, construct) -> None:
    _WORKER.update(W_full=W_full, X_tr_feats=X_tr_feats, ref_labels=ref_labels, cfg=cfg,
                   candidates=candidates, construct=construct)


def _explain_chunk(args) -> list[dict]:
    X, excl = args
    w = _WORKER
    return [explain_instance(x, w["W_full"], w["X_tr_feats"], w["ref_labels"], w["cfg"], exclude=e,
                             candidates=w["candidates"], construct=w["construct"])
            for x, e in zip(X, excl)]


def rule_metrics(satisfied: np.ndarray, k: int, labels: np.ndarray, exclude: int | None = None) -> dict:
    """TP, support, precision and coverage of a rule for class k
    on any split, given the mask of the series satisfying it and their class indices.
    coverage = TP / number of series of class k. exclude: row of the explained series
    itself, left out."""
    mask, pos = satisfied.copy(), labels == k
    if exclude is not None:
        mask[exclude] = pos[exclude] = False
    n, tp = int(mask.sum()), int((mask & pos).sum())
    return dict(tp=tp, support=n, precision=tp / n if n else np.nan,
                coverage=tp / pos.sum() if pos.any() else np.nan)


def to_stl(literals: list, formulas: list, sigma: np.ndarray):
    """STL formula of a rule: literal (j, e, s) is phi_j^{-c} (e > 0) or
    Not(phi_j)^{-c} (e < 0) with c = s * sigma_j, the cut on e * rho(phi_j, .).
    sigma: the feature scales from build_formula_bank."""
    if not literals:
        return None
    parts = []
    for j, e, s in literals:
        phi = copy.deepcopy(formulas[j])
        if e < 0:
            phi = Not(phi)
        shift_atom_thresholds(phi, -s * sigma[j])
        parts.append(phi)
    return reduce(And, parts)

