"""Checks of baselines/classification/bustle.py.

    python tests/test_bustle.py        (or pytest tests/)

The checks that run BUSTLE need it installed (scripts/setup_bustle.sh) and a JDK; they are skipped
without them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import functools
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.classification import bustle as bb


def installed() -> bool:
    try:
        bb.check_install()
        return True
    except FileNotFoundError:
        return False


def needs_bustle(f):
    @functools.wraps(f)
    def wrapper():
        if not installed():
            print(f"{f.__name__}: skipped, BUSTLE not installed (scripts/setup_bustle.sh)")
            return
        f()
    return wrapper


def test_minmax_train_bounds_and_constant_variables():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5, 3, 7))
    X[:, 1] = 2.0   # constant on train: dropped
    s = bb.MinMax().fit(X)
    assert s.variables_ == ["x0", "x2"]
    Z = s.transform(X)
    assert Z.shape == (5, 2, 7)
    assert Z.min() == 0.0 and Z.max() == 1.0
    # BUSTLE scales the written train data again: the identity
    lo, hi = Z.min(axis=(0, 2)), Z.max(axis=(0, 2))
    np.testing.assert_array_equal((Z - lo[:, None]) / (hi - lo)[:, None], Z)
    # test series use the train bounds
    np.testing.assert_allclose(s.transform(X + 1.0)[:, 0], Z[:, 0] + 1.0 / (X[:, 0].max() - X[:, 0].min()))


def test_write_series_is_time_major():
    tmp_path = Path(tempfile.mkdtemp())
    X = np.arange(2 * 2 * 3, dtype=float).reshape(2, 2, 3)   # (N, C, T)
    bb.write_series(tmp_path / "d.csv", X, ["x0", "x1"])
    lines = (tmp_path / "d.csv").read_text().splitlines()
    assert lines[0] == "x0,x1"
    # series 0: x0 = 0 1 2, x1 = 3 4 5 -> t0 (0, 3), t1 (1, 4), t2 (2, 5)
    assert [float(v) for v in lines[1].split(",")] == [0, 3, 1, 4, 2, 5]


@needs_bustle
def test_grammar_replaces_only_the_variables():
    for local in (True, False):
        original = (bb.bustle_home() / bb.GRAMMARS[local]).read_text()
        g = bb.grammar(["x0", "x3"], local)
        assert "<num_var> ::= x0 | x3" in g
        assert g.replace("<num_var> ::= x0 | x3", "<num_var> ::= x1") == original


def _toy(n, K, seed):
    """Class k: a bump of height 2 on variable k % 2 around time 5 + 4k, else noise."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(K), n)
    X = 0.3 * rng.standard_normal((len(y), 2, 30))
    for i, k in enumerate(y):
        X[i, k % 2, 5 + 4 * k: 9 + 4 * k] += 2.0
    return X, y


@needs_bustle
def test_binary_and_multiclass():
    opts = bb.BUSTLEOptions(generations=1, time_limit_s=300)
    for K in (2, 3):
        X, y = _toy(8, K, 0)
        X_te, y_te = _toy(5, K, 1)
        clf = bb.BUSTLEClassifier(opts, seed=0, n_jobs=4).fit(X, y, X_te)
        assert len(clf.models_) == (1 if K == 2 else K)
        assert clf.robustness(X).shape == (len(X), len(clf.models_))
        assert clf.robustness(X_te).shape == (len(X_te), len(clf.models_))
        assert set(clf.predict(X_te)) <= set(range(K))
        for m in clf.models_:
            assert m["generations"] == 1 and m["size"] >= 1 and np.isfinite(m["G"])
        try:
            clf.predict(X_te.copy())
            raise AssertionError("predict accepted series not given to fit")
        except ValueError:
            pass
        clf.to_json()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(name, "ok")
