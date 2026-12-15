"""Variants of the instance-rule search compared in the explanation ablation
(scripts/run_explanation_ablation.py, plot_explanation_ablation.py). The method itself
(stlrocket.instance_rules) uses gxi candidates and the ordered_scan construction; the other
variants plug into it through the candidates and construct arguments of
instance_rules.explain_instance(s).

VariantConfig is RuleConfig plus the choice of variant, as the experiment scripts save it in
their config.json. explain_instance(s) here run the variant it names.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stlrocket import instance_rules as ir


@dataclass
class VariantConfig(ir.RuleConfig):
    beam_width: int = 5                  # rules kept per beam search step (beam only)
    candidates: str = "gxi"              # candidate formulae: a key of CANDIDATE_METHODS
    construction: str = "ordered_scan"   # how a rule is built: a key of CONSTRUCTIONS


# ---------------------------------------------------------------- candidates
IG_STEPS = 64   # midpoint quadrature of the Integrated Gradients path integral


def _attributions(x: np.ndarray, W_full: np.ndarray):
    """Logits z, predicted class k, mask of the other classes and the (K-1, M) margin
    attributions A_lj = (w_kj - w_lj) x_j."""
    z = W_full @ x
    k = int(np.argmax(z))
    others = np.arange(len(z)) != k
    return z, k, others, (W_full[k] - W_full[others]) * x


def _ranked(k: int, s: np.ndarray):
    J = np.flatnonzero(s > 0)
    return k, s, J[np.argsort(-s[J], kind="stable")]


def ig_scores(x: np.ndarray, W_full: np.ndarray):
    """As instance_rules.candidate_scores (gxi), with Integrated Gradients weights:
    P(l | beta x) averaged over beta in [0, 1] (reference 0, where every class has
    probability 1/K), J = {s_j > 0}."""
    z, k, others, A = _attributions(x, W_full)
    beta = (np.arange(IG_STEPS) + 0.5) / IG_STEPS
    Z = np.outer(beta, z)                  # logits along the path from 0 to x
    P = np.exp(Z - Z.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    return _ranked(k, P.mean(axis=0)[others] @ A)


def union_scores(x: np.ndarray, W_full: np.ndarray):
    """Per-competitor candidates J = {j : A_lj > 0 for some l}, s_j = max_l A_lj."""
    _, k, _, A = _attributions(x, W_full)
    return _ranked(k, A.max(axis=0))


def all_scores(x: np.ndarray, W_full: np.ndarray):
    """Every formula with some A_lj != 0, s_j = max_l |A_lj|: no attribution."""
    _, k, _, A = _attributions(x, W_full)
    return _ranked(k, np.abs(A).max(axis=0))


CANDIDATE_METHODS = {"gxi": ir.candidate_scores, "ig": ig_scores, "union": union_scores, "all": all_scores}


# ---------------------------------------------------------------- constructions
def beam_rule(U, grids, keep, pos, score, cfg: VariantConfig):
    """Beam search over conjunctions of literals (p, s), p a column of U: the rule with the
    largest Wilson bound met at any step (on equal bound the shorter one, then the one with
    more TP), or None. score: attribution score of each column, the last tie-break between
    extensions. cfg.beam_width rules are kept per step. The search stops at the first step
    whose extensions do not improve the best rule (or when there are none left)."""
    def summary(lits, mask):
        return dict(literals=lits, mask=mask)

    def rank(c):    # larger bound, then shorter, then more TP
        return (c["lcb"], -len(c["literals"]), c["tp"])

    beam = [summary((), keep.copy())]              # B_0 = {T}
    best = None
    while True:
        ext = {}                                   # literal set -> (sort key, literals, support, tp)
        for state in beam:
            used = {p for p, _ in state["literals"]}
            mask = state["mask"]
            pos_mask = pos[mask]
            U_mask = np.ascontiguousarray(U[mask].T)  # (|J|, n covered): one row per formula
            for p in range(U.shape[1]):
                if p in used:
                    continue
                grid = grids[p]
                n_cov, n_tp = ir._cut_counts(U_mask[p], pos_mask, grid)
                # Cuts giving the same covered set (same count, since sets are nested):
                # keep the middle one, i.e. the widest margin among the covered values.
                _, first, size = np.unique(-n_cov, return_index=True, return_counts=True)
                idx = first + size // 2
                idx = idx[n_cov[idx] > 0]
                if len(idx) == 0:
                    continue
                n, tp = n_cov[idx], n_tp[idx]
                lcb = ir.wilson_lower(tp, n, cfg.confidence)
                # These extensions share the formula, hence the score: only the beam_width
                # best by (bound, TP), earlier on ties, can enter the beam or be the best rule.
                # (Any other one is beaten by beam_width distinct rules of this same set.)
                if len(idx) > cfg.beam_width:
                    top = np.sort(np.lexsort((np.arange(len(idx)), -tp, -lcb))[:cfg.beam_width])
                    idx, n, tp, lcb = idx[top], n[top], tp[top], lcb[top]
                for i, n_i, tp_i, lcb_i in zip(idx.tolist(), n.tolist(), tp.tolist(), lcb.tolist()):
                    lits = state["literals"] + ((p, float(grid[i])),)
                    key = frozenset(lits)
                    # By the bound, then TP, then the attribution score of the new formula.
                    sort_key = (lcb_i, tp_i, score[p])
                    if key not in ext or sort_key > ext[key][0]:
                        ext[key] = (sort_key, lits, n_i, tp_i)
        if not ext:
            break
        ranked = sorted(ext.values(), key=lambda e: e[0], reverse=True)
        beam = [summary(lits, ir.covered([(p, 1.0, s) for p, s in lits], U) & keep)
                for _, lits, _, _ in ranked[:cfg.beam_width]]
        # Track the best rule over all extensions of all steps; stop when this step found none better
        improved = False
        for sort_key, lits, n, tp in ranked:
            cand = dict(literals=lits, tp=tp, lcb=sort_key[0])
            if best is None or rank(cand) > rank(best):
                best, improved = cand, True
        if not improved:
            break

    return best["literals"] if best is not None else None


def _ordered(U, grids, keep, pos, cfg, prefix: bool, nocut: bool):
    """instance_rules.ordered_scan, except: prefix stops at the first formula that does not
    raise the bound (the rule uses the top formulae of the ranking); nocut fixes every cut at
    0 (a literal only asks for the sign the formula has on tau)."""
    lits, mask, cur = [], keep.copy(), -np.inf
    for p in range(U.shape[1]):
        grid = grids[p][:1] if nocut else grids[p]
        cut, n, tp, lcb = ir.literal_options(U[mask, p], pos[mask], grid, cfg)
        if len(cut) == 0:
            continue
        c = np.lexsort((cut, -tp, -lcb))[0]
        if lcb[c] > cur:
            lits.append((p, float(cut[c])))
            mask &= U[:, p] > cut[c]
            cur = float(lcb[c])
        elif prefix:
            break
    return tuple(lits) or None


def ordered_prefix(U, grids, keep, pos, score, cfg):
    return _ordered(U, grids, keep, pos, cfg, prefix=True, nocut=False)


def ordered_nocut(U, grids, keep, pos, score, cfg):
    return _ordered(U, grids, keep, pos, cfg, prefix=False, nocut=True)


CONSTRUCTIONS = {"beam": beam_rule, "ordered_prefix": ordered_prefix, "ordered_scan": ir.ordered_scan,
                 "ordered_nocut": ordered_nocut}


# ---------------------------------------------------------------- running a variant
def variant_functions(cfg) -> dict:
    """candidates and construct arguments of instance_rules.explain_instance(s) for the
    variant cfg names (a plain RuleConfig: the method's own, gxi and ordered_scan)."""
    return dict(candidates=CANDIDATE_METHODS[getattr(cfg, "candidates", "gxi")],
                construct=CONSTRUCTIONS[getattr(cfg, "construction", "ordered_scan")])


def explain_instance(x, W_full, X_tr_feats, ref_labels, cfg, exclude=None) -> dict:
    return ir.explain_instance(x, W_full, X_tr_feats, ref_labels, cfg, exclude=exclude, **variant_functions(cfg))


def explain_instances(X_feats, W_full, X_tr_feats, ref_labels, cfg, **kwargs) -> list[dict]:
    return ir.explain_instances(X_feats, W_full, X_tr_feats, ref_labels, cfg, **kwargs, **variant_functions(cfg))
