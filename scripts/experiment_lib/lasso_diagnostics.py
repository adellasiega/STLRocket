"""Diagnostics of the lasso's lambda path (CV curve, selected vs best-CV lambda, accuracy
along the path), logged by the experiment scripts. Not needed to fit or use the model."""
from __future__ import annotations

import numpy as np
from glmnet import LogitNet
from sklearn.metrics import balanced_accuracy_score


def path_balanced_accuracy(model: LogitNet, X_feats: np.ndarray, y: np.ndarray) -> list:
    """Balanced accuracy at every lambda of the path, in path order."""
    y_pred = np.asarray(model.predict(X_feats, lamb=model.lambda_path_)).reshape(len(X_feats), -1)
    return [float(balanced_accuracy_score(y, y_pred[:, i])) for i in range(y_pred.shape[1])]


def selection_diagnostics(model: LogitNet) -> dict:
    """Cross-validation curve over the lambda path and the two candidate lambdas:
    index_1se is the selected one (lambda_best_, sparsest within cut_point SEs of the
    best CV score), index_cvmax the one with the best CV score (lambda_max_).
    n_selected_path counts the formulae with a nonzero weight for at least one class."""
    return {
        "n_splits": int(model.n_splits),
        "n_lambda": int(model.n_lambda_),
        "index_1se": int(np.atleast_1d(model.lambda_best_inx_)[0]),
        "index_cvmax": int(model.lambda_max_inx_),
        "lambda_path": model.lambda_path_.tolist(),
        "cv_mean_score": model.cv_mean_score_.tolist(),
        "cv_standard_error": model.cv_standard_error_.tolist(),
        "n_selected_path": np.any(model.coef_path_ != 0, axis=0).sum(axis=0).tolist(),
    }
