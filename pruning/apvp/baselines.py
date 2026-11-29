"""Baseline pruning methods. Each returns sorted kept indices, except token pooling
which returns new (merged) vectors."""
from __future__ import annotations

import numpy as np
from scipy.cluster import hierarchy


def first_k(m: int, t: int) -> np.ndarray:
    """Keep the first t tokens (Liu et al. 2024 'First-alpha')."""
    return np.arange(min(t, m), dtype=np.int64)


def random_k(m: int, t: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(m, size=min(t, m), replace=False)).astype(np.int64)


def idf_top_k(token_ids: np.ndarray, idf: np.ndarray, t: int) -> np.ndarray:
    """Keep the t tokens with the highest IDF (ties -> earlier position)."""
    scores = idf[token_ids]
    order = np.argsort(-scores, kind="stable")[:t]
    return np.sort(order).astype(np.int64)


def compute_idf(doc_token_ids: list[np.ndarray], vocab_size: int | None = None) -> np.ndarray:
    """idf(w) = log(N / df(w)) over documents (unseen ids get the max idf)."""
    if vocab_size is None:
        vocab_size = int(max(int(t.max()) for t in doc_token_ids if len(t))) + 1
    df = np.zeros(vocab_size, dtype=np.int64)
    for ids in doc_token_ids:
        df[np.unique(ids)] += 1
    n = len(doc_token_ids)
    return np.log(n / np.maximum(df, 1)).astype(np.float64)


def token_pool(D: np.ndarray, t: int, protected_tokens: int = 1) -> np.ndarray:
    """Token Pooling (Clavie et al. 2024): Ward hierarchical clustering on cosine
    distance, mean-pool each cluster. The first `protected_tokens` vectors ([CLS]) are
    kept as is, so the output has at most t vectors. Mirrors PyLate's implementation."""
    m = D.shape[0]
    if t >= m:
        return D.copy()
    protected = D[:protected_tokens]
    rest = D[protected_tokens:]
    n_clusters = max(t - protected_tokens, 1)
    if n_clusters >= len(rest):
        return D.copy()
    cos = rest @ rest.T
    dist = np.clip(1.0 - cos, 0.0, None)
    condensed = dist[np.triu_indices(len(rest), k=1)]
    labels = hierarchy.fcluster(hierarchy.linkage(condensed, method="ward"), t=n_clusters, criterion="maxclust") - 1
    sums = np.zeros((labels.max() + 1, D.shape[1]))
    np.add.at(sums, labels, rest)
    counts = np.bincount(labels)
    pooled = sums[counts > 0] / counts[counts > 0, None]
    return np.vstack([protected, pooled])
