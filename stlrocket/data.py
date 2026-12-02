from __future__ import annotations
import warnings
import numpy as np


def standardize_series(X_tr: np.ndarray, X_te: np.ndarray, return_stats: bool = False):
    """Standardize each variable with its mean and std over all train series and time
    steps, so that atom thresholds and robustness are in standard deviations of the
    variable. A variable constant on train is only centred.

    Returns (X_tr, X_te), plus the per-variable (mean, std) used if return_stats is set True."""

    m = X_tr.mean(axis=(0, 2), keepdims=True)
    s = X_tr.std(axis=(0, 2), keepdims=True)
    s[s == 0] = 1.0
    out = (X_tr - m) / s, (X_te - m) / s
    return (*out, m.ravel(), s.ravel()) if return_stats else out


def load_dataset(name: str, return_stats: bool = False, resample: int = 0):
    """Load a dataset from the aeon library.

    Returns X_tr, y_tr, X_te, y_te where X arrays have shape (N, V, T).
    resample 0 is the official train/test split. resample r > 0 pools train and test and
    draws a new split with the same size and train class counts as the official one
    The series are converted to float32 and every variable is standardized on the train
    split (standardize_series). With return_stats, also returns the per-variable train 
    (mean, std) of the original series.
    """
    from aeon.datasets import load_classification

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        X_tr, y_tr = load_classification(name, split="TRAIN")
        X_te, y_te = load_classification(name, split="TEST")
    if resample:
        from aeon.benchmarking.resampling import stratified_resample_data
        X_tr, y_tr, X_te, y_te = stratified_resample_data(X_tr, y_tr, X_te, y_te, random_state=resample)

    X_tr, X_te, m, s = standardize_series(X_tr.astype(np.float32), X_te.astype(np.float32), return_stats=True)
    return (X_tr, y_tr, X_te, y_te, m, s) if return_stats else (X_tr, y_tr, X_te, y_te)
