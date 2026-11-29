"""MaxSim scores, ranking and the shared tie-break, on the synthetic dataset."""

from pathlib import Path

import numpy as np
import pytest

from evalkit.config import load_config
from evalkit.embeddings import load_embeddings
from evalkit.scoring import ScoringError, build_kept_index, rank_order, score_queries
from tests.fixtures import synthetic


def full_keeps(embeddings) -> dict[str, list[int]]:
    """Keep every stored position of every document."""
    return {
        doc_id: list(range(embeddings.doc_token_count(index)))
        for index, doc_id in enumerate(embeddings.doc_ids)
    }


def test_maxsim_matches_hand_computed_scores(synthetic_dataset: Path) -> None:
    config = load_config(synthetic_dataset)
    embeddings = load_embeddings(config.paths.embeddings)

    results = {
        result.query_id: dict(zip(result.doc_ids, result.scores, strict=True))
        for result in score_queries(
            embeddings, full_keeps(embeddings), synthetic.TEST_QUERIES, None, config.scoring
        )
    }

    for query_id, expected in synthetic.EXPECTED_SCORES.items():
        for doc_id, expected_score in expected.items():
            assert results[query_id][doc_id] == pytest.approx(expected_score), (
                f"{query_id}/{doc_id}"
            )


def test_ranking_breaks_ties_by_doc_id_ascending(synthetic_dataset: Path) -> None:
    config = load_config(synthetic_dataset)
    embeddings = load_embeddings(config.paths.embeddings)

    rankings = {
        result.query_id: result.doc_ids
        for result in score_queries(
            embeddings, full_keeps(embeddings), synthetic.TEST_QUERIES, None, config.scoring
        )
    }
    assert rankings == synthetic.EXPECTED_FULL_RANKING


def test_masked_query_positions_do_not_contribute(synthetic_dataset: Path) -> None:
    """q2's third position holds e2 but is masked off, so d5 (e0, e2) scores 1, not 2."""
    config = load_config(synthetic_dataset)
    embeddings = load_embeddings(config.paths.embeddings)

    scores = {
        result.query_id: dict(zip(result.doc_ids, result.scores, strict=True))
        for result in score_queries(
            embeddings, full_keeps(embeddings), ["q2"], None, config.scoring
        )
    }
    assert scores["q2"]["d5"] == pytest.approx(1.0)


def test_rank_order_is_score_descending_then_doc_id_ascending() -> None:
    doc_ids = ["d9", "d2", "d10", "d1"]
    scores = np.array([1.0, 2.0, 2.0, 2.0], dtype=np.float32)
    order = rank_order(doc_ids, scores)
    assert [doc_ids[i] for i in order] == ["d1", "d10", "d2", "d9"]


def test_pruned_keeps_change_the_scores(synthetic_dataset: Path) -> None:
    """Keeping only d1's first two vectors (e0, e1) drops its q1 score from 3 to 2."""
    config = load_config(synthetic_dataset)
    embeddings = load_embeddings(config.paths.embeddings)
    keeps = full_keeps(embeddings)
    keeps["d1"] = [0, 1]

    result = next(iter(score_queries(embeddings, keeps, ["q1"], None, config.scoring)))
    scores = dict(zip(result.doc_ids, result.scores, strict=True))
    assert scores["d1"] == pytest.approx(2.0)


def test_candidates_restrict_which_documents_are_ranked(synthetic_dataset: Path) -> None:
    config = load_config(synthetic_dataset)
    embeddings = load_embeddings(config.paths.embeddings)
    candidates = {"q1": {"d4", "d5"}, "q2": {"d1"}}

    results = {
        result.query_id: result.doc_ids
        for result in score_queries(
            embeddings, full_keeps(embeddings), ["q1", "q2"], candidates, config.scoring
        )
    }
    assert results == {"q1": ["d5", "d4"], "q2": ["d1"]}


def test_scoring_a_document_with_no_kept_vectors_fails(synthetic_dataset: Path) -> None:
    config = load_config(synthetic_dataset)
    embeddings = load_embeddings(config.paths.embeddings)
    keeps = full_keeps(embeddings)
    keeps["d3"] = []

    with pytest.raises(ScoringError, match="keeps no vectors"):
        build_kept_index(embeddings, keeps, embeddings.doc_ids)


def test_unknown_test_query_fails(synthetic_dataset: Path) -> None:
    config = load_config(synthetic_dataset)
    embeddings = load_embeddings(config.paths.embeddings)

    with pytest.raises(ScoringError, match="not in the embeddings"):
        list(
            score_queries(embeddings, full_keeps(embeddings), ["q1", "nope"], None, config.scoring)
        )


def test_small_similarity_blocks_give_the_same_scores(synthetic_dataset: Path) -> None:
    """sim_block_mb only bounds memory; chunking documents must not change a score."""
    config = load_config(synthetic_dataset)
    embeddings = load_embeddings(config.paths.embeddings)
    keeps = full_keeps(embeddings)

    def ranked(block_mb: int, batch_size: int) -> dict[str, list[str]]:
        scoring = type(config.scoring)(
            run_depth=config.scoring.run_depth,
            batch_size=batch_size,
            bytes_per_value=config.scoring.bytes_per_value,
            sim_block_mb=block_mb,
        )
        return {
            result.query_id: result.doc_ids
            for result in score_queries(embeddings, keeps, synthetic.TEST_QUERIES, None, scoring)
        }

    assert ranked(1, 1) == ranked(128, 4) == synthetic.EXPECTED_FULL_RANKING


def test_a_test_query_with_no_candidates_fails(synthetic_dataset: Path) -> None:
    config = load_config(synthetic_dataset)
    embeddings = load_embeddings(config.paths.embeddings)
    candidates = {"q1": {"d1"}, "q2": set()}

    with pytest.raises(ScoringError, match="empty candidate pool"):
        list(
            score_queries(
                embeddings, full_keeps(embeddings), ["q1", "q2"], candidates, config.scoring
            )
        )
