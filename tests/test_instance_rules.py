"""Property checks of stlrocket/instance_rules.py, and of the variants of the rule search in
scripts/experiment_lib/rule_variants.py, on synthetic data.

    python tests/test_instance_rules.py        (or pytest tests/)
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from stlrocket import instance_rules as ir
from stlrocket.config import ExperimentConfig
from stlrocket.features import build_formula_bank, eval_robustness
from experiment_lib import rule_variants as rv


def random_model(rng, n=200, m=30, k=4, density=0.5):
    """Scaled features, logit weights with some zero entries, and the model's predictions."""
    F = rng.standard_normal((n, m))
    W = rng.standard_normal((k, m)) * (rng.random((k, m)) < density)
    return F, W, ir.predict_indices(F, W)


def test_candidates():
    rng = np.random.default_rng(0)
    for k in (2, 4):
        F, W, _ = random_model(rng, k=k)
        for x in F[:50]:
            J = {m: set(f(x, W)[2].tolist()) for m, f in rv.CANDIDATE_METHODS.items()}
            assert J["gxi"] and J["ig"] and J["union"]
            assert J["gxi"] <= J["union"] and J["ig"] <= J["union"] <= J["all"]
            if k == 2:   # a single competitor: nothing to aggregate
                assert J["gxi"] == J["ig"] == J["union"]
            # completeness of Integrated Gradients: sum_j s_j = log(K P(k|x))
            cls, s, _ = rv.ig_scores(x, W)
            z = W @ x
            log_p = z[cls] - z.max() - np.log(np.exp(z - z.max()).sum())
            assert abs(s.sum() - (np.log(k) + log_p)) < 1e-3


def check_rule(rule, i, F, pred, cfg):
    """A returned rule is consistent with its series and its counts are the ones of covered()."""
    assert rule["k"] == pred[i]
    assert all(s >= 0 and e * F[i, j] > s for j, e, s in rule["literals"])   # consistency
    assert len({j for j, _, _ in rule["literals"]}) == len(rule["literals"]) <= cfg.n_max
    m = ir.rule_metrics(ir.covered(rule["literals"], F), rule["k"], pred, exclude=i)
    assert (m["tp"], m["support"]) == (rule["tp"], rule["support"]) and m["support"] >= 1
    assert np.isclose(rule["lcb"], ir.wilson_lower(m["tp"], m["support"], cfg.confidence))


def test_rules():
    rng = np.random.default_rng(1)
    F, W, pred = random_model(rng)
    for method, i in itertools.product(rv.CANDIDATE_METHODS, range(40)):
        cfg = rv.VariantConfig(candidates=method)
        rule = rv.explain_instance(F[i], W, F, pred, cfg, exclude=i)
        if rule["literals"]:
            check_rule(rule, i, F, pred, cfg)


def test_rule_satisfied_by_tau_alone():
    """No cut of any candidate is satisfied by another train series (tau alone is positive on
    every formula): the rule is the first candidate at cut 0, still consistent with tau."""
    rng = np.random.default_rng(2)
    F = -np.abs(rng.standard_normal((50, 6)))
    F[0] = np.abs(F[0])
    W = rng.standard_normal((3, 6))
    pred = ir.predict_indices(F, W)
    for construction in rv.CONSTRUCTIONS:
        cfg = rv.VariantConfig(construction=construction)
        rule = rv.explain_instance(F[0], W, F, pred, cfg, exclude=0)
        j0 = int(ir.candidate_scores(F[0], W)[2][0])
        assert rule["literals"] == [(j0, 1.0, 0.0)]
        assert (rule["support"], rule["tp"], rule["lcb"]) == (0, 0, 0.0)


def test_ordered_rules():
    """Attribution-ordered constructions: literals follow the ranking of the candidates."""
    rng = np.random.default_rng(3)
    F, W, pred = random_model(rng)
    for method, conf, i in itertools.product(("gxi", "ig"), (0.9, 0.99), range(40)):
        rank = {j: r for r, j in enumerate(rv.CANDIDATE_METHODS[method](F[i], W)[2].tolist())}
        rules = {}
        for construction in ("ordered_prefix", "ordered_scan", "ordered_nocut"):
            cfg = rv.VariantConfig(candidates=method, confidence=conf, construction=construction)
            rules[construction] = rule = rv.explain_instance(F[i], W, F, pred, cfg, exclude=i)
            check_rule(rule, i, F, pred, cfg)
            order = [rank[j] for j, _, _ in rule["literals"]]
            assert order == sorted(order) and len(order) >= 1
        assert all(s == 0 for _, _, s in rules["ordered_nocut"]["literals"])
        # a scan starts as the prefix does and can only go on from there
        prefix, scan = rules["ordered_prefix"]["literals"], rules["ordered_scan"]["literals"]
        assert scan[:len(prefix)] == prefix and rules["ordered_scan"]["lcb"] >= rules["ordered_prefix"]["lcb"]


def test_stl_and_simplification():
    """A rule's STL formula is satisfied by the series its literals cover, on the train
    series, and simplification does not change them."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((80, 2, 20)).cumsum(axis=2).astype(np.float32)
    cfg = ExperimentConfig(
        dataset="synthetic", n_formulas=200, depth_max=2, until_weight=0.0, cv=3, cut_point=1.0,
        fit_intercept=False, base_seed=0, device="cpu")
    formulas, F, _, sigma = build_formula_bank(X, X[:5], np.zeros(len(X), dtype=int), cfg, 0)
    W = rng.standard_normal((3, F.shape[1])) * (rng.random((3, F.shape[1])) < 0.1)
    pred = ir.predict_indices(F, W)
    rcfg = ir.RuleConfig()
    n_rules = 0
    for i in range(30):
        lits = ir.explain_instance(F[i], W, F, pred, rcfg, exclude=i)["literals"]
        if not lits:
            continue
        n_rules += 1
        mask = ir.covered(lits, F)
        raw = ir.rule_formula(lits, formulas, sigma, X, simplify=False)
        assert np.array_equal(eval_robustness(raw, X) > 0, mask)
        assert np.array_equal(eval_robustness(ir.simplify_rule(raw, X), X) > 0, mask)
    assert n_rules > 0


def test_formula_key():
    """Disjuncts are deduplicated by exact thresholds and bounds, not by their printed form,
    which rounds thresholds to 4 decimals."""
    from torcheck.stl import And, Atom, Globally

    def phi(c, b):
        return Globally(And(Atom(var_index=0, threshold=c, lte=False), Atom(var_index=1, threshold=-1.0, lte=True)),
                        unbound=False, left_time_bound=2, right_time_bound=b)
    assert ir.formula_key(phi(0.12341, 5)) == ir.formula_key(phi(0.12341, 5))
    assert str(phi(0.12341, 5)) == str(phi(0.12342, 5))
    assert ir.formula_key(phi(0.12341, 5)) != ir.formula_key(phi(0.12342, 5))
    assert ir.formula_key(phi(0.12341, 5)) != ir.formula_key(phi(0.12341, 6))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name}: ok")
