"""Run files and index-stats files -- the handover between stages 1 and 2.

A run file is a TSV with header `query-id  corpus-id  rank  score`. It holds
the top `run_depth` documents per query, plus any document in the full model's
top 10 for that query. Those extra documents keep their true rank in the
complete ranking, so a rank of 457 means the method really put that document
457th; emitted ranks are therefore not always contiguous.
"""

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from evalkit.io_utils import atomic_write_text, read_json, write_json
from evalkit.scoring import QueryScores

LOGGER = logging.getLogger(__name__)

RUN_COLUMNS = ("query-id", "corpus-id", "rank", "score")
# Enough precision to reproduce a float32 MaxSim score's ordering exactly.
SCORE_FORMAT = "{:.6f}"


class RunFileError(Exception):
    """Raised when a run file is missing or malformed."""


@dataclass(frozen=True)
class RunRow:
    """One line of a run file."""

    query_id: str
    doc_id: str
    rank: int
    score: float


def select_run_rows(
    query_scores: QueryScores,
    run_depth: int,
    must_include: Iterable[str] = (),
) -> list[RunRow]:
    """Pick the rows to write for one query.

    Takes the top `run_depth` documents and adds any document in
    `must_include` (the full model's top 10) that fell below the cut, keeping
    each document's true rank. Rows come back in rank order.
    """
    rank_of = {doc_id: position + 1 for position, doc_id in enumerate(query_scores.doc_ids)}
    selected = set(query_scores.doc_ids[:run_depth])
    for doc_id in must_include:
        if doc_id in rank_of:
            selected.add(doc_id)

    rows = [
        RunRow(
            query_id=query_scores.query_id,
            doc_id=doc_id,
            rank=rank_of[doc_id],
            score=float(score),
        )
        for doc_id, score in zip(query_scores.doc_ids, query_scores.scores, strict=True)
        if doc_id in selected
    ]
    return rows


def write_run(path: Path, rows: Iterable[RunRow]) -> int:
    """Write a run file atomically; returns the number of rows written."""
    written = 0
    with atomic_write_text(path) as handle:
        handle.write("\t".join(RUN_COLUMNS) + "\n")
        for row in rows:
            handle.write(
                f"{row.query_id}\t{row.doc_id}\t{row.rank}\t{SCORE_FORMAT.format(row.score)}\n"
            )
            written += 1
    LOGGER.info("wrote %d rows to %s", written, path)
    return written


def read_run(path: Path) -> pd.DataFrame:
    """Read a run file into a DataFrame with the four run columns.

    Document and query IDs stay strings so that numeric-looking IDs keep their
    original spelling.
    """
    if not path.is_file():
        raise RunFileError(f"run file not found: {path}")
    frame = pd.read_csv(
        path,
        sep="\t",
        dtype={"query-id": str, "corpus-id": str, "rank": int, "score": float},
    )
    if tuple(frame.columns) != RUN_COLUMNS:
        raise RunFileError(
            f"{path}: expected columns {list(RUN_COLUMNS)}, got {list(frame.columns)}"
        )
    return frame


def ranked_docs_by_query(run: pd.DataFrame) -> dict[str, list[str]]:
    """Group a run into {query_id: doc_ids ordered by rank}."""
    ordered = run.sort_values(["query-id", "rank"], kind="stable")
    return {
        query_id: list(group["corpus-id"])
        for query_id, group in ordered.groupby("query-id", sort=True)
    }


def index_stats(
    keeps: Mapping[str, Sequence[int]],
    dim: int,
    bytes_per_value: int,
    scoring_seconds: float,
) -> dict[str, float | int | str]:
    """Summarise the pruned index.

    Counts cover every document in the keep-file, not just the documents a
    candidate pool happened to score. `scoring_seconds` is wall-clock time for
    the scoring stage and is informational only -- it is not a latency
    measurement.
    """
    counts = sorted(len(set(positions)) for positions in keeps.values())
    total = sum(counts)
    return {
        "n_docs": len(counts),
        "vectors_kept": total,
        "vectors_per_doc_mean": total / len(counts) if counts else 0.0,
        "vectors_per_doc_min": counts[0] if counts else 0,
        "vectors_per_doc_max": counts[-1] if counts else 0,
        "dim": dim,
        "bytes_per_value": bytes_per_value,
        "index_bytes": total * dim * bytes_per_value,
        "scoring_seconds_informational": round(scoring_seconds, 3),
    }


def write_stats(path: Path, stats: Mapping[str, object]) -> None:
    """Write an index-stats JSON file atomically."""
    write_json(path, dict(stats))


def read_stats(path: Path) -> dict[str, object]:
    """Read an index-stats JSON file."""
    if not path.is_file():
        raise RunFileError(f"index stats file not found: {path}")
    return read_json(path)
