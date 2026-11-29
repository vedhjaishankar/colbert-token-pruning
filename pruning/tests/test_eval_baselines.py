import numpy as np
import pytest

from apvp.baselines import compute_idf, first_k, idf_top_k, random_k, token_pool
from apvp.evaluate import MaxSimScorer, ndcg_at_k, rank_topk, recall_at_k


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_maxsim_scorer_matches_brute_force():
    rng = np.random.default_rng(0)
    docs = [_unit(rng.standard_normal((rng.integers(1, 40), 16))).astype(np.float32) for _ in range(37)]
    Q = _unit(rng.standard_normal((5, 8, 16))).astype(np.float32)
    got = MaxSimScorer(docs, device="cpu", doc_chunk=10).score(Q, q_batch=2)
    ref = np.array([[(q @ d.T).max(1).sum() for d in docs] for q in Q])
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_ndcg_and_recall_by_hand():
    rels = {"a": 2, "b": 1, "c": 0, "z": 1}
    ranked = ["c", "a", "x", "b"]
    dcg = 2 / np.log2(3) + 1 / np.log2(5)
    idcg = 2 / np.log2(2) + 1 / np.log2(3) + 1 / np.log2(4)
    assert ndcg_at_k(ranked, rels, 10) == pytest.approx(dcg / idcg)
    assert recall_at_k(ranked, rels, 100) == pytest.approx(2 / 3)
    assert ndcg_at_k(["x"], {"a": 0}, 10) == 0.0


def test_rank_topk_sorted():
    s = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert rank_topk(s, 3).tolist() == [[1, 3, 2]]


def test_baselines_shapes():
    rng = np.random.default_rng(0)
    ids = np.array([5, 1, 5, 2, 9, 1])
    idf = compute_idf([ids, np.array([5, 2]), np.array([5])])
    assert idf[5] == pytest.approx(0.0) and idf[9] == pytest.approx(np.log(3))
    assert first_k(6, 3).tolist() == [0, 1, 2]
    assert len(random_k(6, 4, rng)) == 4
    kept = idf_top_k(ids, idf, 2)
    assert 4 in kept.tolist()  # token id 9 is rarest
    D = _unit(rng.standard_normal((20, 8)))
    P = token_pool(D, 7)
    assert P.shape[0] <= 7 and np.allclose(P[0], D[0])
