import numpy as np
import pytest

from apvp.core import (
    adaptive_protection_prune,
    best_match_sets,
    build_contexts,
    gap_weighted_reward,
    protection_sequence,
    sample_unit_directions,
    voronoi_prune,
    voronoi_removal_order,
)
from apvp.reference import G_hat, algorithm1


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _instance(seed, m, dim=8, n_q=3, q_len=4, dup=False):
    rng = np.random.default_rng(seed)
    D = _unit(rng.standard_normal((m, dim)))
    if dup and m >= 4:
        D[3] = D[1]  # exact duplicate token -> exercises tie-breaking
    queries = [_unit(rng.standard_normal((q_len, dim))) for _ in range(n_q)]
    return D, build_contexts(queries)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("dup", [False, True])
def test_fast_matches_reference(seed, dup):
    m = 6 + seed % 7
    D, ctx = _instance(seed, m, dup=dup)
    Z = sample_unit_directions(400, D.shape[1], seed=seed)
    eps, k, delta = [0.05, 0.1, 0.3][seed % 3], 1 + seed % 3, [0.0, 0.05, 0.2][seed % 3]
    B, sims = best_match_sets(D, ctx.vectors, k, delta)
    H = gap_weighted_reward(sims, B, ctx.weights, delta)
    targets = list(range(1, m + 1))
    fast = adaptive_protection_prune(D, targets, Z, ctx, eps=eps, k=k, delta=delta)
    for t in targets:
        ref_kept, ref_P = algorithm1(D, t, eps, Z, B, ctx.weights, H)
        assert fast[t].protected == ref_P, (t, fast[t].protected, ref_P)
        assert fast[t].kept.tolist() == ref_kept, (t, fast[t].kept, ref_kept)


@pytest.mark.parametrize("seed", range(8))
def test_empty_protection_is_plain_voronoi(seed):
    m = 5 + seed
    D, _ = _instance(seed, m)
    Z = sample_unit_directions(300, D.shape[1], seed=seed)
    targets = list(range(1, m + 1))
    fast = voronoi_prune(D, targets, Z)
    via_alg = adaptive_protection_prune(D, targets, Z, contexts=None)
    for t in targets:
        ref_kept, ref_P = algorithm1(D, t, 0.1, Z)
        assert ref_P == []
        assert fast[t].tolist() == ref_kept
        assert via_alg[t].kept.tolist() == ref_kept
        assert via_alg[t].protected == [] and via_alg[t].coverage is None


@pytest.mark.parametrize("seed", range(10))
def test_invariants(seed):
    m = 30
    D, ctx = _instance(seed, m, dim=16, n_q=5, q_len=8)
    Z = sample_unit_directions(2000, 16, seed=seed)
    eps = 0.1
    res = adaptive_protection_prune(D, [1, 3, 8, 15, 22, 30], Z, ctx, eps=eps, k=3, delta=0.05)
    for t, r in res.items():
        assert len(r.kept) == t  # |D'| = t
        assert set(r.protected) <= set(r.kept.tolist())  # protection never pruned
        assert len(r.protected) <= t
        assert r.reached == (r.coverage >= 1 - eps - 1e-12)
        if len(r.protected) == t:
            assert sorted(r.protected) == r.kept.tolist()  # |P| = t  =>  D' = P


def test_coverage_trace_monotone_and_reaches_target():
    D, ctx = _instance(0, 40, dim=16, n_q=6, q_len=10)
    B, _ = best_match_sets(D, ctx.vectors, 3, 0.05)
    seq, cov = protection_sequence(B, ctx.weights, eps=0.05, cap=40)
    assert all(b >= a - 1e-15 for a, b in zip(cov, cov[1:]))
    assert cov[-1] >= 0.95 - 1e-12  # with a generous cap the target is reached
    assert len(set(seq)) == len(seq)


def test_dominated_token_removed_first():
    rng = np.random.default_rng(1)
    D = _unit(rng.standard_normal((6, 8)))
    D = np.vstack([D, 0.5 * (D[0] + D[1])])  # convex combination -> empty cell, zero cost
    Z = sample_unit_directions(1000, 8, seed=1)
    order, costs = voronoi_removal_order(D, Z, (), stop_size=1)
    assert order[0] == 6 and costs[0] == 0.0


def test_incremental_costs_match_definition():
    D, _ = _instance(3, 12)
    Z = sample_unit_directions(500, 8, seed=3)
    order, costs = voronoi_removal_order(D, Z, (), stop_size=1)
    S = set(range(12))
    for d, c in zip(order, costs):
        assert c == pytest.approx(G_hat(d, S, D, Z), abs=1e-12)
        S.remove(d)


def test_targets_clipped_and_full_keep():
    D, ctx = _instance(5, 10)
    Z = sample_unit_directions(200, 8)
    res = adaptive_protection_prune(D, [0, 10, 99], Z, ctx)
    assert sorted(res) == [1, 10]
    assert res[10].kept.tolist() == list(range(10))
