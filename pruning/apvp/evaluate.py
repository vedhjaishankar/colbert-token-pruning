"""Exact (brute-force) MaxSim retrieval, IR metrics and intrinsic pruning metrics.

Exact search over the whole corpus means any change in effectiveness comes from
pruning alone (no PLAID / ANN approximation in the way).
"""
from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:  # numpy fallback (slow but fine for small corpora / tests)
    torch = None


class MaxSimScorer:
    def __init__(self, doc_vecs: list[np.ndarray], device: str | None = None, doc_chunk: int = 256):
        self.n = len(doc_vecs)
        self.L = max(len(d) for d in doc_vecs)
        self.dim = doc_vecs[0].shape[1]
        pad = np.zeros((self.n, self.L, self.dim), dtype=np.float32)
        mask = np.zeros((self.n, self.L), dtype=bool)
        for i, d in enumerate(doc_vecs):
            pad[i, : len(d)] = d
            mask[i, : len(d)] = True
        self.doc_chunk = doc_chunk
        if torch is not None:
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            dt = torch.float16 if self.device.startswith("cuda") else torch.float32
            self.D = torch.from_numpy(pad).to(self.device, dt)
            self.neg = torch.from_numpy(np.where(mask, 0.0, -1e4).astype(np.float32)).to(self.device, dt)
        else:
            self.device = "cpu"
            self.D, self.neg = pad, np.where(mask, 0.0, -1e4).astype(np.float32)

    def score(self, Q: np.ndarray, q_batch: int = 16) -> np.ndarray:
        """Q: (nq, Lq, dim) -> scores (nq, n_docs) = sum_i max_j q_i . d_j."""
        out = np.zeros((len(Q), self.n), dtype=np.float32)
        for qs in range(0, len(Q), q_batch):
            qb = Q[qs : qs + q_batch]
            if torch is not None:
                qt = torch.from_numpy(qb).to(self.device, self.D.dtype)
                for ds in range(0, self.n, self.doc_chunk):
                    Dc, Nc = self.D[ds : ds + self.doc_chunk], self.neg[ds : ds + self.doc_chunk]
                    sim = torch.einsum("qid,njd->qnij", qt, Dc) + Nc[None, :, None, :]
                    out[qs : qs + len(qb), ds : ds + len(Dc)] = sim.amax(-1).float().sum(-1).cpu().numpy()
            else:
                for ds in range(0, self.n, self.doc_chunk):
                    Dc, Nc = self.D[ds : ds + self.doc_chunk], self.neg[ds : ds + self.doc_chunk]
                    sim = np.einsum("qid,njd->qnij", qb, Dc, optimize=True) + Nc[None, :, None, :]
                    out[qs : qs + len(qb), ds : ds + len(Dc)] = sim.max(-1).sum(-1)
        return out


# --------------------------------------------------------------------------- metrics
def rank_topk(scores: np.ndarray, k: int = 100) -> np.ndarray:
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    """trec_eval-style nDCG@k with linear gains (as used by BEIR / pytrec_eval)."""
    dcg = sum(rels.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / np.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: list[str], rels: dict[str, int], k: int = 100) -> float:
    rel = {d for d, r in rels.items() if r > 0}
    return len(rel & set(ranked[:k])) / len(rel) if rel else 0.0


def evaluate_run(scores: np.ndarray, qids: list[str], doc_ids: list[str], qrels: dict) -> dict[str, np.ndarray]:
    top = rank_topk(scores, 100)
    nd, rc = [], []
    for qi, q in enumerate(qids):
        ranked = [doc_ids[j] for j in top[qi]]
        nd.append(ndcg_at_k(ranked, qrels[q], 10))
        rc.append(recall_at_k(ranked, qrels[q], 100))
    return {"ndcg@10": np.array(nd), "recall@100": np.array(rc)}


# --------------------------------------------------------------------------- intrinsic
def pair_intrinsics(
    pairs: list[tuple[int, int]],
    Q: np.ndarray,
    full_docs: list[np.ndarray],
    kept: list[np.ndarray] | None,
    pruned_docs: list[np.ndarray],
    k: int,
    delta: float,
) -> dict[str, float]:
    """For (eval query, relevant doc) pairs:
    - maxsim_retention: MaxSim(q, D') / MaxSim(q, D)
    - test_coverage: fraction of query tokens a with B_a (on the ORIGINAL doc) hit by D'.
      This is F_hat measured on unseen queries; undefined for pooling (kept=None).
    """
    ret, cov = [], []
    for qi, di in pairs:
        q, D, Dp = Q[qi], full_docs[di], pruned_docs[di]
        s_full = (q @ D.T).max(1).sum()
        s_pr = (q @ Dp.T).max(1).sum()
        ret.append(s_pr / s_full if s_full != 0 else 1.0)
        if kept is not None:
            sims = q @ D.T
            kk = min(k, D.shape[0])
            topk = np.argsort(-sims, axis=1, kind="stable")[:, :kk]
            ok = np.take_along_axis(sims, topk, 1) >= sims.max(1, keepdims=True) - delta - 1e-12
            keep_mask = np.zeros(D.shape[0], dtype=bool)
            keep_mask[kept[di]] = True
            cov.append(float(np.mean((keep_mask[topk] & ok).any(1))))
    return {
        "maxsim_retention": float(np.mean(ret)) if ret else float("nan"),
        "test_coverage": float(np.mean(cov)) if cov else float("nan"),
    }
