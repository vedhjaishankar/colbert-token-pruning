"""Stage 1: score one method's keep-file and write a run file.

python score.py --config configs/scifact.yaml --method voronoi --budget 0.25
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from evalkit.analysis import FULL_BUDGET, FULL_METHOD
from evalkit.budgets import canonical_budget
from evalkit.config import Config, load_config_or_exit
from evalkit.datasets import check_no_leakage, load_candidates, load_query_ids
from evalkit.embeddings import load_embeddings
from evalkit.keepfiles import read_keep_file, validate_keeps
from evalkit.logging_utils import setup_logging
from evalkit.runs import (
    index_stats,
    ranked_docs_by_query,
    read_run,
    select_run_rows,
    write_run,
    write_stats,
)
from evalkit.scoring import score_queries

LOGGER = logging.getLogger(__name__)

FULL_TOP_K = 10
PROGRESS_EVERY = 50


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the stage-1 command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="dataset config YAML")
    parser.add_argument("--method", required=True, help="pruning method name")
    parser.add_argument("--budget", required=True, help="token budget, e.g. 0.25")
    parser.add_argument(
        "--allow-budget-mismatch",
        action="store_true",
        help=(
            "downgrade budget-count validation failures to warnings. Structural "
            "problems (missing documents, out-of-range or duplicate positions) still fail."
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="log debug detail")
    return parser.parse_args(argv)


def full_model_top_docs(config: Config, k: int) -> dict[str, list[str]]:
    """Load the full model's top `k` documents per query.

    Pruned runs must contain these documents whatever their own rank, because
    top-10 overlap and pair reversals are defined against them.
    """
    full_run_path = config.run_file(FULL_METHOD, FULL_BUDGET)
    if not full_run_path.is_file():
        raise SystemExit(
            f"the full model's run is missing: {full_run_path}\n"
            f"Score it first: python score.py --config {config.config_path} "
            f"--method {FULL_METHOD} --budget {FULL_BUDGET}"
        )
    ranked = ranked_docs_by_query(read_run(full_run_path))
    return {query_id: docs[:k] for query_id, docs in ranked.items()}


def main(argv: list[str] | None = None) -> int:
    """Validate a keep-file, score every test query and write the run and stats."""
    args = parse_args(argv)
    setup_logging(args.verbose)
    config = load_config_or_exit(args.config)
    budget = canonical_budget(args.budget)
    is_full_run = args.method == FULL_METHOD and budget == FULL_BUDGET

    test_query_ids = load_query_ids(config.paths.test_queries, "test queries")
    train_query_ids = load_query_ids(config.paths.train_queries, "training queries")
    check_no_leakage(test_query_ids, train_query_ids)

    embeddings = load_embeddings(config.paths.embeddings)
    keep_path = config.keep_file(args.method, budget)
    keeps = read_keep_file(keep_path)
    validate_keeps(
        keeps,
        embeddings,
        budget,
        config.budget_rule,
        allow_budget_mismatch=args.allow_budget_mismatch,
        source=str(keep_path),
    )
    LOGGER.info("keep-file %s passed validation", keep_path)

    full_top = {} if is_full_run else full_model_top_docs(config, FULL_TOP_K)
    candidates = load_candidates(config.paths.candidates)

    started = time.perf_counter()
    rows = []
    scored = 0
    for query_scores in score_queries(
        embeddings, keeps, test_query_ids, candidates, config.scoring
    ):
        rows.extend(
            select_run_rows(
                query_scores,
                config.scoring.run_depth,
                full_top.get(query_scores.query_id, ()),
            )
        )
        scored += 1
        if scored % PROGRESS_EVERY == 0:
            LOGGER.info(
                "scored %d/%d queries (%.1fs elapsed)",
                scored,
                len(test_query_ids),
                time.perf_counter() - started,
            )
    scoring_seconds = time.perf_counter() - started

    run_path = config.run_file(args.method, budget)
    write_run(run_path, rows)
    stats = index_stats(keeps, embeddings.dim, config.scoring.bytes_per_value, scoring_seconds)
    stats_path = config.stats_file(args.method, budget)
    write_stats(
        stats_path, {"dataset": config.dataset, "method": args.method, "budget": budget, **stats}
    )

    LOGGER.info(
        "done: %s budget %s -- %d queries, %d run rows, %d vectors kept "
        "(%.1f per doc), index %.1f MB, %.1fs",
        args.method,
        budget,
        scored,
        len(rows),
        stats["vectors_kept"],
        stats["vectors_per_doc_mean"],
        stats["index_bytes"] / (1024 * 1024),
        scoring_seconds,
    )
    LOGGER.info("wrote %s and %s", run_path, stats_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
