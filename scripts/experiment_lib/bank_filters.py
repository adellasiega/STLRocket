"""Correlation-filtered formula banks, for the ablations of the feature bank
(scripts/run_ablation.py --corr_thresholds, run_ridge_corr.py, run_dedup_ablation.py,
run_share_dedup.py). The method itself (stlrocket.features.build_formula_bank) does not filter."""
from __future__ import annotations

import numpy as np

from stlrocket.config import ExperimentConfig
from stlrocket.features import _center_and_scale, _make_generator, extract_features, set_device


def correlation_filter(F: np.ndarray, threshold: float, n_keep: int = 0, block: int = 1000) -> np.ndarray:
    """
        Greedy filter over the columns of F in order: a column is kept if its |Pearson
        correlation| with every previously kept column is < threshold. Constant columns
        are dropped. The first n_keep columns are assumed already kept. Returns kept indices.
    """
    std = F.std(axis=0)
    Z = np.zeros_like(F, dtype=np.float64)
    nz = std > 1e-12
    Z[:, nz] = (F[:, nz] - F[:, nz].mean(axis=0)) / (std[nz] * np.sqrt(len(F)))  # Z.T @ Z = r
    keep = list(range(n_keep))
    for start in range(n_keep, F.shape[1], block):
        cand = np.flatnonzero(nz[start:min(start + block, F.shape[1])]) + start
        if keep:
            cand = cand[(np.abs(Z[:, keep].T @ Z[:, cand]) < threshold).all(axis=0)]
        R = np.abs(Z[:, cand].T @ Z[:, cand])
        alive = np.ones(len(cand), dtype=bool)
        for i in range(len(cand)):
            if alive[i]:
                alive[i + 1:] &= R[i, i + 1:] < threshold
        keep.extend(cand[alive].tolist())
    return np.array(keep, dtype=int)


def build_decorrelated_formula_bank(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_tr: np.ndarray,
    config: ExperimentConfig,
    seed: int,
    threshold: float,
    max_rounds: int = 20,
) -> tuple[list, np.ndarray, np.ndarray, np.ndarray, int]:
    """Like build_formula_bank, but formulas whose train robustness has |corr| >= threshold
    with an earlier kept formula are dropped and replaced by new samples, until
    config.n_formulas are kept (or max_rounds resampling rounds are spent).

    The formulas come from the same seeded stream as build_formula_bank, so the kept
    bank is that stream filtered. Returns build_formula_bank's tuple plus n_sampled, the
    number of formulas drawn from the stream up to the last kept one.
    """
    np.random.seed(seed)
    set_device(config.device)

    M = config.n_formulas
    generator = _make_generator(X_tr, config, seed)
    sample = generator.sample

    formulas = sample(M)
    F_tr = extract_features(X_tr, formulas)
    keep = correlation_filter(F_tr, threshold)
    for _ in range(max_rounds):
        if len(keep) >= M:
            break
        # Draw enough to fill the gap at the acceptance rate seen so far, plus 20%.
        n_old = len(formulas)
        new = sample(int(min(M, max(1000, 1.2 * (M - len(keep)) * n_old / max(len(keep), 1)))))
        formulas += new
        F_tr = np.hstack([F_tr, extract_features(X_tr, new)])
        kept_new = correlation_filter(F_tr[:, np.r_[keep, n_old:len(formulas)]], threshold, n_keep=len(keep))
        keep = np.r_[keep, kept_new[len(keep):] - len(keep) + n_old]

    n_sampled = int(keep[M - 1]) + 1 if len(keep) >= M else len(formulas)
    keep = keep[:M]
    formulas = [formulas[i] for i in keep]
    return formulas, *_center_and_scale(formulas, X_tr, X_te, y_tr, F_tr[:, keep]), n_sampled
