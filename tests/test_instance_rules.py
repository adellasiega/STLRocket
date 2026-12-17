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
    assert len({j for j, _, _ in rule["literals"]}) == len(rule["literals"]) <= rule["n_candidates"]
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


def test_cuts_semantic_fidelity():
    """The default grid is the same as before the semantic_fidelity flag (0 <= s < u_tau); the
    relaxed grid adds the cuts below 0 and keeps s < u_tau, ascending."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        u = rng.standard_normal(60)
        u_tau = abs(rng.standard_normal()) + 1e-3
        v = np.unique(u)
        mid = (v[:-1] + v[1:]) / 2
        strict = ir.cuts(u, u_tau)
        assert np.array_equal(strict, np.concatenate([[0.0], mid[(mid > 0) & (mid < u_tau)]]))
        loose = ir.cuts(u, u_tau, semantic_fidelity=False)
        assert np.all(np.diff(loose) > 0) and np.all(loose < u_tau)
        assert set(strict.tolist()) <= set(loose.tolist())
        assert set(loose[loose < 0].tolist()) == set(mid[mid < 0].tolist())


def test_rules_without_semantic_fidelity():
    """Without semantic fidelity rules still hold on their series, keep the direction
    sgn(x_j(tau)) and exact counts, and some of them cut past 0; with it (the default) none do."""
    rng = np.random.default_rng(4)
    F, W, pred = random_model(rng)
    strict, loose = ir.RuleConfig(), ir.RuleConfig(semantic_fidelity=False)
    n_cross = 0
    for i in range(60):
        r = ir.explain_instance(F[i], W, F, pred, strict, exclude=i)
        assert r == ir.explain_instance(F[i], W, F, pred, ir.RuleConfig(semantic_fidelity=True), exclude=i)
        check_rule(r, i, F, pred, strict)
        q = ir.explain_instance(F[i], W, F, pred, loose, exclude=i)
        assert q["k"] == pred[i]
        assert all(e == np.sign(F[i, j]) and e * F[i, j] > s for j, e, s in q["literals"])   # applicability
        m = ir.rule_metrics(ir.covered(q["literals"], F), q["k"], pred, exclude=i)
        assert (m["tp"], m["support"]) == (q["tp"], q["support"])
        assert np.isclose(q["lcb"], ir.wilson_lower(m["tp"], m["support"], loose.confidence))
        n_cross += sum(s < 0 for _, _, s in q["literals"])
    assert n_cross > 0


def test_stl_matches_literals():
    """A rule's STL formula is satisfied by the series its literals cover, on the train
    series, with and without semantic fidelity (cuts past 0)."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((80, 2, 20)).cumsum(axis=2).astype(np.float32)
    cfg = ExperimentConfig(
        dataset="synthetic", n_formulas=200, depth_max=2, until_weight=0.0, cv=3, cut_point=1.0,
        fit_intercept=False, base_seed=0, device="cpu")
    formulas, F, _, sigma = build_formula_bank(X, X[:5], np.zeros(len(X), dtype=int), cfg, 0)
    W = rng.standard_normal((3, F.shape[1])) * (rng.random((3, F.shape[1])) < 0.1)
    pred = ir.predict_indices(F, W)
    n_rules = 0
    for i, rcfg in itertools.product(range(30), (ir.RuleConfig(), ir.RuleConfig(semantic_fidelity=False))):
        lits = ir.explain_instance(F[i], W, F, pred, rcfg, exclude=i)["literals"]
        if not lits:
            continue
        n_rules += 1
        mask = ir.covered(lits, F)
        assert np.array_equal(eval_robustness(ir.to_stl(lits, formulas, sigma), X) > 0, mask)
    assert n_rules > 0


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name}: ok")
