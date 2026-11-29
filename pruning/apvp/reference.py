"""Literal, slow implementation of Algorithm 1 exactly as written in the PDF.

Used only by the tests to check that the fast implementation in core.py returns the
same pruned set and protection set. Do not use it for experiments.
"""
from __future__ import annotations

import numpy as np

from .core import TIE_TOL


def F_hat(P: set[int], B: np.ndarray, alpha: np.ndarray) -> float:
    return float(sum(alpha[a] for a in range(B.shape[0]) if any(B[a, d] for d in P)))


def G_hat(d: int, S: set[int], D: np.ndarray, Z: np.ndarray) -> float:
    S_list = sorted(S)
    rest = [v for v in S_list if v != d]
    full = (Z @ D[S_list].T).max(axis=1)
    without = (Z @ D[rest].T).max(axis=1)
    return float(np.mean(full - without))


def algorithm1(
    D: np.ndarray,
    t: int,
    eps: float,
    Z: np.ndarray,
    B: np.ndarray | None = None,
    alpha: np.ndarray | None = None,
    H: np.ndarray | None = None,
) -> tuple[list[int], list[int]]:
    """Returns (sorted D' indices, P in insertion order)."""
    m = D.shape[0]
    S = set(range(m))
    P: list[int] = []
    if B is not None:  # training evidence available
        while F_hat(set(P), B, alpha) < 1 - eps - 1e-12 and len(P) < t:
            base = F_hat(set(P), B, alpha)
            deltas = {d: F_hat(set(P) | {d}, B, alpha) - base for d in sorted(S - set(P))}
            best = max(deltas.values())
            cand = [d for d in sorted(deltas) if deltas[d] >= best - TIE_TOL]
            if len(cand) > 1 and H is not None:
                hmax = max(H[d] for d in cand)
                cand = [d for d in cand if H[d] >= hmax - TIE_TOL]
            d_star = cand[0]
            if best <= 1e-15:
                break
            P.append(d_star)
    while len(S) > t:
        g = {d: G_hat(d, S, D, Z) for d in sorted(S - set(P))}
        gmin = min(g.values())
        d_min = [d for d in sorted(g) if g[d] <= gmin + TIE_TOL][0]
        S.remove(d_min)
    return sorted(S), P
