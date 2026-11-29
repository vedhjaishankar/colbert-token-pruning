"""Stage 2: grade run files against the qrels.

    python evaluate.py --config configs/scifact.yaml
    python evaluate.py --config configs/scifact.yaml --method voronoi --budget 0.25

With no --method/--budget, every run file that is not already in
`results/<dataset>/per_query.csv` is evaluated. Naming a method and budget
re-evaluates exactly that pair, replacing its existing rows.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from evalkit.budgets import canonical_budget
from evalkit.config import load_config_or_exit
from evalkit.datasets import (
    check_no_leakage,
    load_qrels,
    load_query_ids,
    queries_with_relevant_docs,
)
from evalkit.evaluation import (
    collect_index_stats,
    discover_runs,
    evaluate_run,
    load_full_top,
    merge_per_query,
    read_per_query,
)
from evalkit.io_utils import atomic_write_text
from evalkit.logging_utils import setup_logging

LOGGER = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the stage-2 command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="dataset config YAML")
    parser.add_argument("--method", help="evaluate only this method (requires --budget)")
    parser.add_argument("--budget", help="evaluate only this budget (requires --method)")
    parser.add_argument("--verbose", action="store_true", help="log debug detail")
    args = parser.parse_args(argv)
    if bool(args.method) != bool(args.budget):
        parser.error("--method and --budget must be given together")
    return args


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    """Write a DataFrame to CSV atomically, without the index."""
    with atomic_write_text(path) as handle:
        frame.to_csv(handle, index=False, lineterminator="\n")


def main(argv: list[str] | None = None) -> int:
    """Evaluate run files and refresh per_query.csv and index_stats.csv."""
    args = parse_args(argv)
    setup_logging(args.verbose)
    config = load_config_or_exit(args.config)
    started = time.perf_counter()

    test_query_ids = load_query_ids(config.paths.test_queries, "test queries")
    train_query_ids = load_query_ids(config.paths.train_queries, "training queries")
    check_no_leakage(test_query_ids, train_query_ids)

    qrels = load_qrels(config.paths.qrels)
    evaluated_query_ids = queries_with_relevant_docs(test_query_ids, qrels)
    dropped = len(test_query_ids) - len(evaluated_query_ids)
    if dropped:
        LOGGER.info(
            "dropped %d of %d test queries with no relevant judgment", dropped, len(test_query_ids)
        )
    if not evaluated_query_ids:
        raise SystemExit("no test query has a relevant judgment; nothing to evaluate")

    available = discover_runs(config)
    if not available:
        raise SystemExit(f"no run files found under {config.paths.runs_root}")

    existing = read_per_query(config.per_query_csv)
    if args.method:
        target = (args.method, canonical_budget(args.budget))
        if target not in available:
            raise SystemExit(f"no run file for method {target[0]} budget {target[1]}")
        to_evaluate = [target]
    elif existing is None:
        to_evaluate = list(available)
    else:
        done = set(zip(existing["method"], existing["budget"], strict=True))
        to_evaluate = [pair for pair in available if pair not in done]

    if not to_evaluate:
        LOGGER.info("every run file is already in %s; nothing to do", config.per_query_csv)
    else:
        full_top = load_full_top(config)
        frames = []
        for method, budget in to_evaluate:
            LOGGER.info("evaluating %s budget %s", method, budget)
            frames.append(
                evaluate_run(config, method, budget, qrels, evaluated_query_ids, full_top)
            )
        fresh = pd.concat(frames, ignore_index=True)
        write_csv(config.per_query_csv, merge_per_query(existing, fresh))

    stats = collect_index_stats(config, available)
    if stats.empty:
        LOGGER.warning("no index stats files found; %s not written", config.index_stats_csv)
    else:
        write_csv(config.index_stats_csv, stats)

    LOGGER.info(
        "done: evaluated %d run(s) over %d queries in %.1fs; wrote %s",
        len(to_evaluate),
        len(evaluated_query_ids),
        time.perf_counter() - started,
        config.per_query_csv,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
