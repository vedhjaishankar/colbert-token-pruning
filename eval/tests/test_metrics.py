"""Comparison metrics and a cross-check of ir_measures against a hand nDCG."""

import math

import pytest

from evalkit.metrics import (
    MetricsError,
    ir_measures_per_query,
    pair_reversal_rate,
    ranks_from_order,
    top_k_overlap,
    unjudged_fraction,
)
from tests.fixtures import synthetic


def test_overlap_is_one_when_the_run_reproduces_the_full_top_10() -> None:
    full_top = [f"d{i}" for i in range(1, 11)]
    assert top_k_overlap(full_top, full_top) == 1.0


def test_overlap_counts_shared_documents_regardless_of_order() -> None:
    full_top = [f"d{i}" for i in range(1, 11)]
    run_top = ["d10", "d9", "d8", "d7", "d6", "x1", "x2", "x3", "x4", "x5"]
    assert top_k_overlap(full_top, run_top) == pytest.approx(0.5)


def test_overlap_ignores_documents_below_rank_10() -> None:
    full_top = [f"d{i}" for i in range(1, 11)]
    run_top = [f"x{i}" for i in range(10)] + ["d1"]
    assert top_k_overlap(full_top, run_top) == 0.0


def test_overlap_denominator_shrinks_on_a_corpus_smaller_than_10() -> None:
    """With 6 documents a perfect run must still score 1.0, not 0.6."""
    full_top = ["d1", "d2", "d3", "d4", "d5", "d6"]
    assert top_k_overlap(full_top, full_top) == 1.0


def test_pair_reversal_rate_is_zero_for_an_identical_ranking() -> None:
    full_top = [f"d{i}" for i in range(1, 11)]
    assert pair_reversal_rate(full_top, ranks_from_order(full_top)) == 0.0


def test_pair_reversal_rate_is_one_for_a_fully_reversed_ranking() -> None:
    """All 45 pairs of a 10-document top list flip."""
    full_top = [f"d{i}" for i in range(1, 11)]
    assert pair_reversal_rate(full_top, ranks_from_order(full_top[::-1])) == 1.0


def test_pair_reversal_rate_counts_pairs_by_hand() -> None:
    """full [A,B,C] vs run [C,A,B]: (A,C) and (B,C) flip, (A,B) does not."""
    full_top = ["A", "B", "C"]
    assert pair_reversal_rate(full_top, ranks_from_order(["C", "A", "B"])) == pytest.approx(2 / 3)


def test_pair_reversal_rate_uses_all_available_pairs_when_fewer_than_10() -> None:
    full_top = ["A", "B", "C", "D"]  # 6 pairs
    run_rank = ranks_from_order(["B", "A", "C", "D"])  # only (A,B) flips
    assert pair_reversal_rate(full_top, run_rank) == pytest.approx(1 / 6)


def test_pair_reversal_rate_needs_the_full_models_documents() -> None:
    with pytest.raises(MetricsError, match="missing"):
        pair_reversal_rate(["A", "B"], ranks_from_order(["A"]))


def test_unjudged_fraction_counts_documents_with_no_qrels_entry() -> None:
    """A label of 0 is judged; only a missing entry counts as unjudged."""
    judged = {"d1": 2, "d2": 0}
    assert unjudged_fraction(["d1", "d2", "d3"], judged) == pytest.approx(1 / 3)


def test_unjudged_fraction_ignores_documents_below_rank_10() -> None:
    judged = {f"d{i}": 1 for i in range(10)}
    run_top = [f"d{i}" for i in range(10)] + ["unjudged"]
    assert unjudged_fraction(run_top, judged) == 0.0


def hand_ndcg_at_10(ranked_docs: list[str], labels: dict[str, int]) -> float:
    """nDCG@10 with linear gain and log2(rank + 1) discount.

    This mirrors the convention trec_eval (and therefore ir_measures) uses:
    gain is the graded label itself, not 2**label - 1.
    """

    def dcg(label_sequence: list[int]) -> float:
        return sum(label / math.log2(rank + 2) for rank, label in enumerate(label_sequence[:10]))

    retrieved = [labels.get(doc_id, 0) for doc_id in ranked_docs]
    ideal = sorted(labels.values(), reverse=True)
    ideal_dcg = dcg(ideal)
    if ideal_dcg == 0:
        return 0.0
    return dcg(retrieved) / ideal_dcg


@pytest.mark.parametrize("query_id", ["q1", "q2", "q3"])
def test_ndcg_matches_a_hand_written_implementation(query_id: str) -> None:
    ranked = {query_id: synthetic.EXPECTED_FULL_RANKING[query_id]}
    measured = ir_measures_per_query(synthetic.QRELS, ranked)
    expected = hand_ndcg_at_10(ranked[query_id], synthetic.QRELS[query_id])
    assert measured[query_id]["ndcg@10"] == pytest.approx(expected)


def test_mrr_and_recall_treat_label_zero_as_non_relevant() -> None:
    """q1's ranking is d1(2), d6(1), d2(0), ...: MRR is 1.0 from d1 at rank 1."""
    ranked = {"q1": synthetic.EXPECTED_FULL_RANKING["q1"]}
    measured = ir_measures_per_query(synthetic.QRELS, ranked)["q1"]
    assert measured["mrr@10"] == pytest.approx(1.0)
    assert measured["recall@100"] == pytest.approx(1.0)


def test_ir_measures_respects_the_pipeline_tie_break() -> None:
    """Rank order decides, not raw scores: a tie resolved as [d2, d1] stays that way."""
    qrels = {"q": {"d1": 1}}
    first = ir_measures_per_query(qrels, {"q": ["d2", "d1"]})["q"]["mrr@10"]
    second = ir_measures_per_query(qrels, {"q": ["d1", "d2"]})["q"]["mrr@10"]
    assert first == pytest.approx(0.5)
    assert second == pytest.approx(1.0)
