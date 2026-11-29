"""Adaptive Protection for Voronoi Pruning (Algorithm 1), fast NumPy implementation.

Notation follows the project PDF:
  D        token vectors of one document, shape (m, dim)
  t        target number of kept vectors (1 <= t <= m)
  eps      coverage tolerance, 0 < eps < 1
  F_hat(P) sum_a alpha_a * 1{P intersects B_a}            (training coverage)
  H(d)     backup reward, used only to break ties in Phase 1
  G_hat    (1/N) sum_l [max_{v in S} z_l.v - max_{v in S\\{d}} z_l.v]   (removal cost)

Phase 1 greedily builds the protection set P (weighted max-coverage).
Phase 2 is iterative Voronoi pruning over S \\ P (protected vectors still shape the
Voronoi cells, they just cannot be removed).

Implementation notes
- G_hat(d; S) is non-zero only on sampled directions whose arg-max is d, where it equals
  (best - second best). We keep the top-2 of every direction and update only the
  directions whose top-1 or top-2 was just removed, so each removal step costs
  O(#affected directions * m) instead of O(N * m).
- The greedy protection sequence does not depend on t except through the |P| < t cap,
  so P_t is a prefix of one sequence. Phase 2 removal is also prefix-consistent for a
  fixed P. `adaptive_protection_prune` exploits both to answer many targets at once;
  results are identical to running Algorithm 1 separately for each t (tested).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

TIE_TOL = 1e-9  # tolerance used when comparing gains / costs for ties


# --------------------------------------------------------------------------- utilities
def sample_unit_directions(n: int, dim: int, seed: int = 0) -> np.ndarray:
    """Fixed sampled unit directions z_1..z_N (uniform on the unit sphere)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, dim))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return z


@dataclass
class Contexts:
    """Training query-token contexts for ONE document."""

    vectors: np.ndarray  # (n_ctx, dim) query-token embeddings
    weights: np.ndarray  # (n_ctx,) alpha_a >= 0, sums to 1


def build_contexts(
    query_embeddings: Sequence[np.ndarray],
    query_weights: Sequence[float] | None = None,
) -> Contexts | None:
    """Turn the relevant training queries of a document into contexts.

    Each query gets weight w_q (uniform by default), split evenly over its tokens,
    then all alphas are renormalised to sum to one.
    """
    if len(query_embeddings) == 0:
        return None
    if query_weights is None:
        query_weights = np.ones(len(query_embeddings))
    vecs, alph = [], []
    for q, w in zip(query_embeddings, query_weights):
        q = np.asarray(q, dtype=np.float64)
        vecs.append(q)
        alph.append(np.full(len(q), float(w) / len(q)))
    alpha = np.concatenate(alph)
    if alpha.sum() <= 0:
        return None
    return Contexts(np.concatenate(vecs, axis=0), alpha / alpha.sum())


def best_match_sets(
    D: np.ndarray, ctx_vectors: np.ndarray, k: int, delta: float
) -> tuple[np.ndarray, np.ndarray]:
    """B_a = original top-k doc vectors whose similarity is within delta of the best.

    Returns (B, sims): B is a bool matrix (n_ctx, m); sims = ctx_vectors @ D.T.
    Top-k ties are broken by lower token id (stable sort).
    """
    sims = ctx_vectors @ D.T
    m = D.shape[0]
    k = min(k, m)
    order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    topk = np.zeros_like(sims, dtype=bool)
    np.put_along_axis(topk, order, True, axis=1)
    best = sims.max(axis=1, keepdims=True)
    B = topk & (sims >= best - delta - 1e-12)
    return B, sims


def gap_weighted_reward(
    sims: np.ndarray, B: np.ndarray, alpha: np.ndarray, delta: float
) -> np.ndarray:
    """PLACEHOLDER for H(d), the 'gap-weighted top-k reward' (not defined in the PDF).

    H(d) = sum_a alpha_a * 1{d in B_a} * (1 - gap_a(d)/delta),  gap_a(d) = best_a - sim_a(d).
    With delta == 0 the weight is 1. Only used to break ties in Phase 1.
    Swap in the real definition by passing `reward_fn` to `adaptive_protection_prune`.
    """
    if delta > 0:
        gap = sims.max(axis=1, keepdims=True) - sims
        w = np.clip(1.0 - gap / delta, 0.0, 1.0)
    else:
        w = np.ones_like(sims)
    return (alpha[:, None] * B * w).sum(axis=0)


# --------------------------------------------------------------------------- Phase 1
def protection_sequence(
    B: np.ndarray,
    alpha: np.ndarray,
    eps: float,
    cap: int,
    H: np.ndarray | None = None,
) -> tuple[list[int], list[float]]:
    """Greedy weighted max-coverage (Algorithm 1, lines 2-11) with |P| < cap.

    Returns the protection sequence (greedy order) and the coverage F_hat after each
    addition (coverage[i] = F_hat(seq[:i+1])).
    """
    n_ctx, m = B.shape
    Bf = B.astype(np.float64)
    uncovered = np.ones(n_ctx, dtype=bool)
    in_p = np.zeros(m, dtype=bool)
    seq: list[int] = []
    cov_trace: list[float] = []
    cov = 0.0
    while cov < 1.0 - eps - 1e-12 and len(seq) < cap:
        gains = (alpha * uncovered) @ Bf
        gains[in_p] = -np.inf
        gmax = gains.max()
        if gmax <= 1e-15:  # Delta_{d*} == 0
            break
        cand = np.flatnonzero(gains >= gmax - TIE_TOL)
        if len(cand) > 1 and H is not None:  # larger H(d), then token id
            hc = H[cand]
            cand = cand[hc >= hc.max() - TIE_TOL]
        d = int(cand[0])
        seq.append(d)
        in_p[d] = True
        uncovered &= ~B[:, d]
        cov = float(alpha[~uncovered].sum())
        cov_trace.append(cov)
    return seq, cov_trace


# --------------------------------------------------------------------------- Phase 2
def _top2(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Top-1 / top-2 (index, value) per row; rows hold -inf for dead columns."""
    n, m = rows.shape
    if m == 1:
        i1 = np.zeros(n, dtype=np.int64)
        return i1, rows[:, 0], np.full(n, -1), np.full(n, -np.inf)
    ar = np.arange(n)
    i1 = rows.argmax(axis=1)  # argmax returns the lowest index on ties
    v1 = rows[ar, i1]
    tmp = rows.copy()
    tmp[ar, i1] = -np.inf
    i2 = tmp.argmax(axis=1)
    v2 = tmp[ar, i2]
    return i1, v1, i2, v2


def voronoi_removal_order(
    D: np.ndarray,
    Z: np.ndarray,
    protected: Sequence[int] = (),
    stop_size: int = 1,
) -> tuple[list[int], list[float]]:
    """Iterative greedy Voronoi pruning with a fixed protection set.

    Removes, one at a time, the unprotected vector with the smallest G_hat(d; S)
    (ties -> lower token id) until |S| == max(stop_size, |P|).
    Returns the removal order and the G_hat value of each removed vector.
    """
    m = D.shape[0]
    stop_size = max(int(stop_size), len(set(protected)), 1)
    if m <= stop_size:
        return [], []
    N = Z.shape[0]
    scores = Z @ D.T  # (N, m)
    alive = np.ones(m, dtype=bool)
    removable = np.ones(m, dtype=bool)
    removable[list(protected)] = False

    i1, v1, i2, v2 = _top2(scores)
    g = np.bincount(i1, weights=v1 - v2, minlength=m)  # N * G_hat
    order: list[int] = []
    costs: list[float] = []
    size = m
    neg_inf_row = np.full(m, -np.inf)
    while size > stop_size:
        cand_cost = np.where(alive & removable, g, np.inf)
        cmin = cand_cost.min()
        d = int(np.flatnonzero(cand_cost <= cmin + TIE_TOL * N)[0])
        order.append(d)
        costs.append(float(g[d] / N))
        alive[d] = False
        size -= 1
        rows = np.flatnonzero((i1 == d) | (i2 == d))
        if rows.size:
            # remove the old contributions of affected rows
            np.subtract.at(g, i1[rows], v1[rows] - v2[rows])
            sub = np.where(alive, scores[rows], neg_inf_row)
            a1, b1, a2, b2 = _top2(sub)
            i1[rows], v1[rows], i2[rows], v2[rows] = a1, b1, a2, b2
            np.add.at(g, i1[rows], v1[rows] - v2[rows])
        g[d] = 0.0
    return order, costs


# --------------------------------------------------------------------------- Algorithm 1
@dataclass
class PruneResult:
    kept: np.ndarray  # sorted indices of D' (|D'| = t)
    protected: list[int]  # P in greedy order
    coverage: float | None  # F_hat(P) (None if no training evidence)
    reached: bool | None  # F_hat(P) >= 1 - eps
    extra: dict = field(default_factory=dict)


def adaptive_protection_prune(
    D: np.ndarray,
    targets: Sequence[int],
    Z: np.ndarray,
    contexts: Contexts | None = None,
    eps: float = 0.1,
    k: int = 3,
    delta: float = 0.05,
    reward_fn: Callable | None = gap_weighted_reward,
) -> dict[int, PruneResult]:
    """Run Algorithm 1 for every target size in `targets` (one document).

    contexts=None means no training-query evidence -> P = {} (plain Voronoi pruning).
    """
    if not 0 < eps < 1:
        raise ValueError("eps must be in (0, 1)")
    D = np.asarray(D, dtype=np.float64)
    m = D.shape[0]
    targets = sorted({int(min(max(t, 1), m)) for t in targets})

    seq: list[int] = []
    cov_trace: list[float] = []
    if contexts is not None:
        B, sims = best_match_sets(D, contexts.vectors, k, delta)
        H = reward_fn(sims, B, contexts.weights, delta) if reward_fn else None
        seq, cov_trace = protection_sequence(B, contexts.weights, eps, cap=max(targets), H=H)

    # group targets by effective protection-prefix length L_t = min(|seq|, t)
    groups: dict[int, list[int]] = {}
    for t in targets:
        groups.setdefault(min(len(seq), t), []).append(t)

    out: dict[int, PruneResult] = {}
    for L, ts in groups.items():
        P = seq[:L]
        order, _ = voronoi_removal_order(D, Z, P, stop_size=min(ts))
        for t in ts:
            removed = set(order[: m - t])
            kept = np.array([i for i in range(m) if i not in removed], dtype=np.int64)
            if contexts is None:
                cov, reached = None, None
            else:
                cov = cov_trace[L - 1] if L > 0 else 0.0
                reached = cov >= 1.0 - eps - 1e-12
            out[t] = PruneResult(kept, list(P), cov, reached)
    return out


def voronoi_prune(D: np.ndarray, targets: Sequence[int], Z: np.ndarray) -> dict[int, np.ndarray]:
    """Plain (local, per-document) Voronoi pruning = Algorithm 1 with P = {}."""
    D = np.asarray(D, dtype=np.float64)
    m = D.shape[0]
    targets = sorted({int(min(max(t, 1), m)) for t in targets})
    order, _ = voronoi_removal_order(D, Z, (), stop_size=min(targets))
    res = {}
    for t in targets:
        removed = set(order[: m - t])
        res[t] = np.array([i for i in range(m) if i not in removed], dtype=np.int64)
    return res
