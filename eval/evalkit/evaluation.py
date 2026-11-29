"""Stage 2 logic: turn run files into per-query metric rows.

This module never learns how a run was produced. It sees a run file, the
qrels and the full model's ranking, and nothing else.
"""

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from evalkit.analysis import FULL_BUDGET, FULL_METHOD
from evalkit.budgets import canonical_budget
from evalkit.config import Config
from evalkit.metrics import (
    IR_MEASURE_COLUMNS,
    ir_measures_per_query,
    pair_reversal_rate,
    ranks_from_order,
    top_k_overlap,
    unjudged_fraction,
)
from evalkit.runs import ranked_docs_by_query, read_run, read_stats

LOGGER = logging.getLogger(__name__)

PER_QUERY_COLUMNS = (
    "dataset",
    "method",
    "budget",
    "query_id",
    "ndcg@10",
    "mrr@10",
    "recall@100",
    "top10_overlap",
    "pair_reversal_rate",
    "unjudged_frac@10",
)

FULL_TOP_K = 10
RUN_FILE_SUFFIX = ".tsv"


class EvaluationError(Exception):
    """Raised when a run file cannot be evaluated."""


def discover_runs(config: Config) -> list[tuple[str, str]]:
    """Find every (method, budget) with a run file, sorted for determinism.

    A run file lives at `runs/<dataset>/<method>/<budget>.tsv`.
    """
    runs_root = config.paths.runs_root
    if not runs_root.is_dir():
        return []
    found = [
        (path.parent.name, canonical_budget(path.stem))
        for path in runs_root.glob(f"*/*{RUN_FILE_SUFFIX}")
    ]
    return sorted(found, key=lambda pair: (pair[0], float(pair[1])))


def evaluate_run(
    config: Config,
    method: str,
    budget: str,
    qrels: Mapping[str, Mapping[str, int]],
    evaluated_query_ids: Sequence[str],
    full_top: Mapping[str, list[str]],
) -> pd.DataFrame:
    """Compute every per-query metric for one run file.

    `evaluated_query_ids` are the test queries that have at least one relevant
    judgment; queries outside that set are ignored. Raises EvaluationError if
    the run is missing a query it should have scored.
    """
    run_path = config.run_file(method, budget)
    ranked = ranked_docs_by_query(read_run(run_path))

    missing = [query_id for query_id in evaluated_query_ids if query_id not in ranked]
    if missing:
        raise EvaluationError(
            f"{run_path} has no results for {len(missing)} evaluated query/queries "
            f"(e.g. {missing[:5]}); rescore this method"
        )

    wanted = {query_id: ranked[query_id] for query_id in evaluated_query_ids}
    measure_values = ir_measures_per_query(qrels, wanted)

    records = []
    for query_id in evaluated_query_ids:
        docs = wanted[query_id]
        run_rank = ranks_from_order(docs)
        reference_top = full_top.get(query_id, [])
        per_query = measure_values.get(query_id, {})
        records.append(
            {
                "dataset": config.dataset,
                "method": method,
                "budget": budget,
                "query_id": query_id,
                **{column: per_query.get(column, 0.0) for column in IR_MEASURE_COLUMNS.values()},
                "top10_overlap": top_k_overlap(reference_top, docs),
                "pair_reversal_rate": pair_reversal_rate(reference_top, run_rank),
                "unjudged_frac@10": unjudged_fraction(docs, qrels.get(query_id, {})),
            }
        )
    return pd.DataFrame.from_records(records, columns=list(PER_QUERY_COLUMNS))


def load_full_top(config: Config, k: int = FULL_TOP_K) -> dict[str, list[str]]:
    """Load the full model's top `k` documents per query."""
    full_run_path = config.run_file(FULL_METHOD, FULL_BUDGET)
    if not full_run_path.is_file():
        raise EvaluationError(
            f"the full model's run is missing: {full_run_path}; "
            "overlap and pair reversals are defined against it"
        )
    ranked = ranked_docs_by_query(read_run(full_run_path))
    return {query_id: docs[:k] for query_id, docs in ranked.items()}


def merge_per_query(existing: pd.DataFrame | None, fresh: pd.DataFrame) -> pd.DataFrame:
    """Replace any rows for the freshly evaluated (method, budget) pairs.

    Rerunning a method updates its rows instead of appending duplicates. The
    result is sorted by method, numeric budget and query ID so the file is
    byte-identical for the same inputs.
    """
    frames = []
    if existing is not None and not existing.empty:
        touched = set(zip(fresh["method"], fresh["budget"], strict=True))
        keep_mask = [
            (method, budget) not in touched
            for method, budget in zip(existing["method"], existing["budget"], strict=True)
        ]
        frames.append(existing[keep_mask])
    frames.append(fresh)
    combined = pd.concat(frames, ignore_index=True)
    combined["_budget_sort"] = combined["budget"].astype(float)
    combined = combined.sort_values(["method", "_budget_sort", "query_id"], kind="stable").drop(
        columns="_budget_sort"
    )
    return combined.reset_index(drop=True)


def read_per_query(path: Path) -> pd.DataFrame | None:
    """Read an existing per-query CSV, or None if it does not exist yet."""
    if not path.is_file():
        return None
    return pd.read_csv(path, dtype={"method": str, "budget": str, "query_id": str})


def collect_index_stats(config: Config, pairs: Sequence[tuple[str, str]]) -> pd.DataFrame:
    """Gather the index-stats JSON of each (method, budget) into one table.

    A method whose stats file is missing is warned about and skipped rather
    than failing the whole command.
    """
    records = []
    for method, budget in pairs:
        stats_path = config.stats_file(method, budget)
        if not stats_path.is_file():
            LOGGER.warning("no index stats for %s budget %s (%s)", method, budget, stats_path)
            continue
        record = dict(read_stats(stats_path))
        record.setdefault("dataset", config.dataset)
        record["method"] = method
        record["budget"] = budget
        records.append(record)
    if not records:
        return pd.DataFrame()
    frame = pd.DataFrame.from_records(records)
    leading = [c for c in ("dataset", "method", "budget") if c in frame.columns]
    rest = sorted(c for c in frame.columns if c not in leading)
    frame = frame[leading + rest]
    frame["_budget_sort"] = frame["budget"].astype(float)
    return (
        frame.sort_values(["method", "_budget_sort"], kind="stable")
        .drop(columns="_budget_sort")
        .reset_index(drop=True)
    )
