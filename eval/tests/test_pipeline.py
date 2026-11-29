"""End-to-end: baselines, scoring, evaluation and analysis on the tiny dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import analyze
import evaluate
import make_baselines
import score
from evalkit.config import ConfigError, load_config
from evalkit.runs import ranked_docs_by_query, read_run, select_run_rows
from evalkit.scoring import QueryScores
from tests.fixtures import synthetic

BUDGET = "0.5"


def run_baselines(config_path: Path) -> None:
    """Write every baseline keep-file."""
    make_baselines.main(["--config", str(config_path)])


def run_score(config_path: Path, method: str, budget: str) -> None:
    """Score one method at one budget."""
    score.main(["--config", str(config_path), "--method", method, "--budget", budget])


def full_pipeline(config_path: Path, methods: tuple[str, ...] = ("first_k", "idf")) -> None:
    """Baselines, the full run, the given pruned runs, then evaluate and analyze."""
    run_baselines(config_path)
    run_score(config_path, "full", "1.0")
    for method in methods:
        run_score(config_path, method, BUDGET)
    evaluate.main(["--config", str(config_path)])
    analyze.main(["--config", str(config_path)])


def test_baselines_obey_the_budget_rule(synthetic_dataset: Path) -> None:
    """At budget 0.5 with ceil, the six documents keep 2, 2, 2, 1, 1 and 2 vectors."""
    run_baselines(synthetic_dataset)
    from evalkit.keepfiles import read_keep_file

    config = load_config(synthetic_dataset)
    expected = {"d1": 2, "d2": 2, "d3": 2, "d4": 1, "d5": 1, "d6": 2}
    for method in ("first_k", "idf", "random_s0", "random_s1", "random_s2"):
        keeps = read_keep_file(config.keep_file(method, BUDGET))
        assert {doc: len(positions) for doc, positions in keeps.items()} == expected, method


def test_full_keep_file_keeps_every_position(synthetic_dataset: Path) -> None:
    run_baselines(synthetic_dataset)
    from evalkit.keepfiles import read_keep_file

    config = load_config(synthetic_dataset)
    keeps = read_keep_file(config.keep_file("full", "1.0"))
    assert keeps == {
        doc_id: list(range(len(tokens))) for doc_id, tokens in synthetic.DOC_TOKENS.items()
    }


def test_idf_baseline_prefers_rarer_tokens(synthetic_dataset: Path) -> None:
    """e3 appears in 3 of 6 documents and e1 in 4, so d6 keeps e3 over e1."""
    run_baselines(synthetic_dataset)
    from evalkit.keepfiles import read_keep_file

    config = load_config(synthetic_dataset)
    keeps = read_keep_file(config.keep_file("idf", BUDGET))
    # d6's tokens in storage order are e1, e3, e0, e2; the two rarest are e3 then any of the rest.
    assert 1 in keeps["d6"]


def test_scoring_full_requires_nothing_but_scoring_a_method_requires_full(
    synthetic_dataset: Path,
) -> None:
    run_baselines(synthetic_dataset)
    with pytest.raises(SystemExit, match="full model's run is missing"):
        run_score(synthetic_dataset, "first_k", BUDGET)


def test_full_run_matches_the_hand_computed_ranking(synthetic_dataset: Path) -> None:
    run_baselines(synthetic_dataset)
    run_score(synthetic_dataset, "full", "1.0")

    config = load_config(synthetic_dataset)
    ranked = ranked_docs_by_query(read_run(config.run_file("full", "1.0")))
    assert ranked == synthetic.EXPECTED_FULL_RANKING


def test_first_k_run_matches_a_hand_computed_ranking(synthetic_dataset: Path) -> None:
    """first_k at 0.5 keeps d1=[e0,e1], d3=[e1,e2], d2=[e0,e0], d5=[e0], d6=[e1,e3], d4=[e3].

    For q1 (e0, e1, e2) that gives d1=2, d3=2, d2=1, d5=1, d6=1, d4=0.
    """
    run_baselines(synthetic_dataset)
    run_score(synthetic_dataset, "full", "1.0")
    run_score(synthetic_dataset, "first_k", BUDGET)

    config = load_config(synthetic_dataset)
    run = read_run(config.run_file("first_k", BUDGET))
    q1 = run[run["query-id"] == "q1"].sort_values("rank")
    assert list(q1["corpus-id"]) == ["d1", "d3", "d2", "d5", "d6", "d4"]
    assert list(q1["score"]) == [2.0, 2.0, 1.0, 1.0, 1.0, 0.0]


def test_full_reproduces_itself(synthetic_dataset: Path) -> None:
    """Overlap 1.0, no reversals and retention 1.0 on every evaluated query."""
    full_pipeline(synthetic_dataset)

    config = load_config(synthetic_dataset)
    per_query = pd.read_csv(config.per_query_csv, dtype={"budget": str, "query_id": str})
    full_rows = per_query[per_query["method"] == "full"]

    assert len(full_rows) == 3  # q4 has no relevant judgment and is dropped
    assert (full_rows["top10_overlap"] == 1.0).all()
    assert (full_rows["pair_reversal_rate"] == 0.0).all()

    summary = pd.read_csv(config.paths.results_root / "summary.csv", dtype={"budget": str})
    full_summary = summary[summary["method"] == "full"].iloc[0]
    assert full_summary["retention_ndcg@10"] == pytest.approx(1.0)


def test_queries_without_relevant_judgments_are_dropped(synthetic_dataset: Path) -> None:
    full_pipeline(synthetic_dataset)

    config = load_config(synthetic_dataset)
    per_query = pd.read_csv(config.per_query_csv, dtype={"query_id": str})
    assert set(per_query["query_id"]) == {"q1", "q2", "q3"}


def test_unjudged_fraction_is_computed_per_query(synthetic_dataset: Path) -> None:
    """q1's full top 6 is d1,d6,d2,d3,d5,d4; d3 and d5 have no qrels entry."""
    full_pipeline(synthetic_dataset)

    config = load_config(synthetic_dataset)
    per_query = pd.read_csv(config.per_query_csv, dtype={"query_id": str})
    row = per_query[(per_query["method"] == "full") & (per_query["query_id"] == "q1")].iloc[0]
    assert row["unjudged_frac@10"] == pytest.approx(2 / 6)


def test_run_rows_keep_full_top_10_stragglers_at_their_true_rank() -> None:
    """A document the full model ranked top-10 is emitted even far below the cut.

    Ranks are the method's own positions, so the straggler keeps rank 17 rather
    than being renumbered to 6 behind the five documents above the cut.
    """
    doc_ids = [f"d{i:02d}" for i in range(20)]
    query_scores = QueryScores(
        query_id="q1",
        doc_ids=doc_ids,
        scores=np.arange(20, 0, -1, dtype=np.float32),
    )
    rows = select_run_rows(query_scores, run_depth=5, must_include=["d16", "d00"])

    assert [row.doc_id for row in rows] == ["d00", "d01", "d02", "d03", "d04", "d16"]
    assert [row.rank for row in rows] == [1, 2, 3, 4, 5, 17]


def test_run_depth_below_the_comparison_cutoff_is_rejected(tmp_path: Path, monkeypatch) -> None:
    config_path = synthetic.build_dataset(tmp_path, {"scoring": {"run_depth": 5}})
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match="run_depth must be at least 10"):
        load_config(config_path)


def test_scoring_is_byte_identical_when_repeated(synthetic_dataset: Path) -> None:
    run_baselines(synthetic_dataset)
    run_score(synthetic_dataset, "full", "1.0")

    config = load_config(synthetic_dataset)
    run_path = config.run_file("full", "1.0")
    first = run_path.read_bytes()
    run_score(synthetic_dataset, "full", "1.0")
    assert run_path.read_bytes() == first


def test_evaluating_twice_updates_rows_instead_of_duplicating_them(
    synthetic_dataset: Path,
) -> None:
    full_pipeline(synthetic_dataset)

    config = load_config(synthetic_dataset)
    before = pd.read_csv(config.per_query_csv)
    evaluate.main(["--config", str(synthetic_dataset)])
    evaluate.main(["--config", str(synthetic_dataset), "--method", "first_k", "--budget", BUDGET])
    after = pd.read_csv(config.per_query_csv)

    assert len(after) == len(before)
    assert not after.duplicated(subset=["method", "budget", "query_id"]).any()
    pd.testing.assert_frame_equal(before, after)


def test_analysis_is_byte_identical_when_repeated(synthetic_dataset: Path) -> None:
    full_pipeline(synthetic_dataset)

    config = load_config(synthetic_dataset)
    summary_csv = config.paths.results_root / "summary.csv"
    first = summary_csv.read_bytes()
    analyze.main(["--config", str(synthetic_dataset)])
    assert summary_csv.read_bytes() == first


def test_summary_marks_the_primary_comparison_and_nothing_else(
    synthetic_dataset: Path,
) -> None:
    """The fixture config pre-registers idf vs first_k at budget 0.5."""
    full_pipeline(synthetic_dataset)

    config = load_config(synthetic_dataset)
    summary = pd.read_csv(config.paths.results_root / "summary.csv", dtype={"budget": str})
    primary = summary[summary["comparison_role"] == "primary"]

    assert len(primary) == 1
    assert (primary.iloc[0]["method"], primary.iloc[0]["budget"]) == ("idf", "0.5")
    assert set(summary["comparison_role"]) == {"primary", "exploratory"}


def test_reference_compared_with_itself_has_a_zero_difference(synthetic_dataset: Path) -> None:
    full_pipeline(synthetic_dataset)

    config = load_config(synthetic_dataset)
    summary = pd.read_csv(config.paths.results_root / "summary.csv", dtype={"budget": str})
    reference_row = summary[(summary["method"] == "first_k") & (summary["budget"] == BUDGET)].iloc[
        0
    ]
    assert reference_row["vs_first_k_ndcg@10_mean_diff"] == pytest.approx(0.0)


def test_a_missing_reference_run_warns_instead_of_crashing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = synthetic.build_dataset(tmp_path, {"analysis": {"reference_method": "voronoi"}})
    monkeypatch.chdir(tmp_path)
    run_baselines(config_path)
    run_score(config_path, "full", "1.0")
    run_score(config_path, "first_k", BUDGET)
    evaluate.main(["--config", str(config_path)])

    analyze.main(["--config", str(config_path)])

    assert "reference method 'voronoi' has no run" in capsys.readouterr().err
    config = load_config(config_path)
    summary = pd.read_csv(config.paths.results_root / "summary.csv")
    assert summary["vs_voronoi_ndcg@10_mean_diff"].isna().all()


def test_index_stats_record_the_pruned_index_size(synthetic_dataset: Path) -> None:
    """17 vectors in total; at budget 0.5 the baselines keep 10, at 2 bytes x dim 4."""
    full_pipeline(synthetic_dataset)

    config = load_config(synthetic_dataset)
    stats = pd.read_csv(config.index_stats_csv, dtype={"budget": str})
    full_row = stats[stats["method"] == "full"].iloc[0]
    pruned_row = stats[(stats["method"] == "first_k") & (stats["budget"] == BUDGET)].iloc[0]

    assert full_row["vectors_kept"] == 17
    assert pruned_row["vectors_kept"] == 10
    assert pruned_row["index_bytes"] == 10 * 4 * 2


def test_summary_markdown_is_written_and_names_the_primary_comparison(
    synthetic_dataset: Path,
) -> None:
    full_pipeline(synthetic_dataset)

    config = load_config(synthetic_dataset)
    markdown = (config.paths.results_root / "summary.md").read_text()
    assert "Primary comparison (pre-registered)" in markdown
    assert "exploratory" in markdown.lower()


def test_evaluate_without_any_run_files_exits_clearly(synthetic_dataset: Path) -> None:
    with pytest.raises(SystemExit, match="no run files found"):
        evaluate.main(["--config", str(synthetic_dataset)])


def test_analyze_without_per_query_results_exits_clearly(synthetic_dataset: Path) -> None:
    with pytest.raises(SystemExit, match="run evaluate.py"):
        analyze.main(["--config", str(synthetic_dataset)])
