"""Judgments, query splits and candidate pools."""

import logging
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

LOGGER = logging.getLogger(__name__)

QRELS_HEADER = ("query-id", "corpus-id", "score")
CANDIDATES_HEADER = ("query-id", "corpus-id")


class DatasetError(Exception):
    """Raised when qrels, a query split or a candidate file is unusable."""


class LeakageError(Exception):
    """Raised when a test query also appears in the training split."""


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    """Load BEIR-format qrels into {query_id: {doc_id: graded_label}}.

    The file must have the header `query-id\\tcorpus-id\\tscore`. A label of 0
    means judged non-relevant, which is different from having no entry at all.
    """
    if not path.is_file():
        raise DatasetError(f"qrels file not found: {path}")
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if tuple(header) != QRELS_HEADER:
            raise DatasetError(
                f"{path}: expected header {list(QRELS_HEADER)} separated by tabs, got {header}"
            )
        for line_number, line in enumerate(handle, start=2):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            fields = line.split("\t")
            if len(fields) != 3:
                raise DatasetError(f"{path} line {line_number}: expected 3 tab-separated fields")
            query_id, doc_id, raw_score = fields
            try:
                label = int(raw_score)
            except ValueError:
                raise DatasetError(
                    f"{path} line {line_number}: score {raw_score!r} is not an integer"
                ) from None
            qrels.setdefault(query_id, {})[doc_id] = label
    LOGGER.info("loaded qrels for %d queries from %s", len(qrels), path)
    return qrels


def load_query_ids(path: Path, what: str) -> list[str]:
    """Load a one-ID-per-line query split, preserving order.

    An empty file is allowed (the training split may be empty); duplicates are
    rejected because they would silently double-count a query.
    """
    if not path.is_file():
        raise DatasetError(f"{what} file not found: {path}")
    query_ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    query_ids = [query_id for query_id in query_ids if query_id]
    counts = Counter(query_ids)
    duplicates = sorted(query_id for query_id, n in counts.items() if n > 1)
    if duplicates:
        raise DatasetError(f"{path}: {what} contains duplicate IDs, e.g. {duplicates[:5]}")
    LOGGER.info("loaded %d %s from %s", len(query_ids), what, path)
    return query_ids


def check_no_leakage(test_query_ids: list[str], train_query_ids: list[str]) -> None:
    """Fail if any test query also appears in the training split.

    Pruning methods fit on training queries, so an overlap would let a method
    tune on the very queries it is graded on.
    """
    overlap = sorted(set(test_query_ids) & set(train_query_ids))
    if overlap:
        raise LeakageError(
            f"{len(overlap)} query ID(s) appear in both the test and training splits, "
            f"e.g. {overlap[:5]}; pruning methods must never see a test query"
        )


def load_candidates(path: Path | None) -> dict[str, set[str]] | None:
    """Load a candidate pool TSV into {query_id: {doc_id, ...}}, or None.

    None means exhaustive scoring: every document is scored for every query.
    """
    if path is None:
        return None
    if not path.is_file():
        raise DatasetError(f"candidates file not found: {path}")
    candidates: dict[str, set[str]] = {}
    with path.open(encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if tuple(header) != CANDIDATES_HEADER:
            raise DatasetError(
                f"{path}: expected header {list(CANDIDATES_HEADER)} separated by tabs, got {header}"
            )
        for line_number, line in enumerate(handle, start=2):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            fields = line.split("\t")
            if len(fields) != 2:
                raise DatasetError(f"{path} line {line_number}: expected 2 tab-separated fields")
            candidates.setdefault(fields[0], set()).add(fields[1])
    LOGGER.info("loaded candidate pools for %d queries from %s", len(candidates), path)
    return candidates


def queries_with_relevant_docs(
    query_ids: list[str], qrels: Mapping[str, Mapping[str, int]]
) -> list[str]:
    """Subset of `query_ids` that have at least one label >= 1.

    Queries without a relevant document are dropped from evaluation: nDCG and
    MRR are undefined for them and recall would be a division by zero.
    """
    return [
        query_id
        for query_id in query_ids
        if any(label >= 1 for label in qrels.get(query_id, {}).values())
    ]
