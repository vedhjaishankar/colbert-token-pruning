"""ColBERT MaxSim scoring over a pruned index.

MaxSim for a (query, document) pair is the sum, over the query positions the
mask marks as used, of the largest dot product between that query vector and
any of the document's *kept* vectors.

Everything is computed in float32 in blocks whose size is bounded by
`scoring.sim_block_mb`, so peak memory does not grow with the corpus.
"""

import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from evalkit.config import ScoringConfig
from evalkit.embeddings import Embeddings

LOGGER = logging.getLogger(__name__)

BYTES_PER_MB = 1024 * 1024
BYTES_PER_FLOAT32 = 4


class ScoringError(Exception):
    """Raised when a run cannot be scored (unknown query, document with no vectors)."""


@dataclass(frozen=True)
class QueryScores:
    """One query's complete ranking over the documents that were scored.

    `doc_ids` is ordered best-first; `scores[i]` is the MaxSim of `doc_ids[i]`.
    Ties in score are already broken by document ID ascending.
    """

    query_id: str
    doc_ids: list[str]
    scores: np.ndarray


@dataclass(frozen=True)
class KeptIndex:
    """The kept document vectors, flattened for block matrix multiplication.

    `rows` holds absolute row numbers into `Embeddings.doc_vectors`, grouped by
    document; document `j` of this index owns `rows[starts[j] : starts[j + 1]]`.
    `doc_ids[j]` is that document's ID.
    """

    doc_ids: list[str]
    rows: np.ndarray
    starts: np.ndarray

    @property
    def n_docs(self) -> int:
        """Number of documents in this index."""
        return len(self.doc_ids)

    @property
    def n_vectors(self) -> int:
        """Total number of kept vectors across all documents."""
        return int(self.rows.shape[0])


def rank_order(doc_ids: Sequence[str], scores: np.ndarray) -> np.ndarray:
    """Return positions that sort documents best-first.

    The ordering is score descending, ties broken by document ID ascending in
    plain string order. This is the single tie-break rule used everywhere in
    the pipeline -- scoring, run files and pair reversals.
    """
    doc_id_array = np.asarray(doc_ids, dtype=object)
    # lexsort's last key is primary, so this is "by -score, then by doc id".
    return np.lexsort((doc_id_array, -np.asarray(scores, dtype=np.float64)))


def build_kept_index(
    embeddings: Embeddings,
    keeps: Mapping[str, Sequence[int]],
    doc_ids: Sequence[str],
) -> KeptIndex:
    """Flatten the kept vectors of `doc_ids` into one row list.

    Positions are sorted within each document so the row list is ascending,
    which keeps reads from the memory-mapped vector file sequential. Raises
    ScoringError if a document keeps nothing, since MaxSim has no value then.
    """
    rows: list[np.ndarray] = []
    starts = np.zeros(len(doc_ids) + 1, dtype=np.int64)
    for position, doc_id in enumerate(doc_ids):
        doc_index = embeddings.doc_index[doc_id]
        kept_positions = np.unique(np.asarray(keeps[doc_id], dtype=np.int64))
        if kept_positions.size == 0:
            raise ScoringError(
                f"document {doc_id!r} keeps no vectors; MaxSim is undefined. "
                "Raise budget_rule.min_keep or fix the keep-file."
            )
        rows.append(kept_positions + int(embeddings.doc_offsets[doc_index]))
        starts[position + 1] = starts[position] + kept_positions.size
    return KeptIndex(
        doc_ids=list(doc_ids),
        rows=np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64),
        starts=starts,
    )


def _doc_chunk_bounds(index: KeptIndex, max_rows_per_chunk: int) -> list[tuple[int, int]]:
    """Split documents into chunks of at most `max_rows_per_chunk` kept vectors.

    Chunk boundaries always fall between documents, so a document's maximum is
    never taken across two chunks. A single document larger than the limit gets
    a chunk of its own.
    """
    bounds: list[tuple[int, int]] = []
    chunk_start = 0
    while chunk_start < index.n_docs:
        base_row = index.starts[chunk_start]
        limit_row = base_row + max_rows_per_chunk
        # First document whose end exceeds the row limit.
        chunk_end = int(np.searchsorted(index.starts, limit_row, side="right")) - 1
        chunk_end = max(chunk_end, chunk_start + 1)
        chunk_end = min(chunk_end, index.n_docs)
        bounds.append((chunk_start, chunk_end))
        chunk_start = chunk_end
    return bounds


def maxsim_block(
    query_block: np.ndarray,
    query_mask_block: np.ndarray,
    doc_vectors: np.ndarray,
    index: KeptIndex,
    chunk: tuple[int, int],
) -> np.ndarray:
    """MaxSim of a block of queries against a chunk of documents.

    `query_block` is (n_queries, query_len, dim) float32 and
    `query_mask_block` is (n_queries, query_len) boolean. Returns a
    (n_queries, n_docs_in_chunk) float32 array. Masked-out query positions
    contribute nothing to the sum.
    """
    chunk_start, chunk_end = chunk
    row_start = int(index.starts[chunk_start])
    row_end = int(index.starts[chunk_end])
    chunk_vectors = np.asarray(doc_vectors[index.rows[row_start:row_end]], dtype=np.float32)

    n_queries, query_len, dim = query_block.shape
    flat_queries = query_block.reshape(n_queries * query_len, dim)
    similarities = flat_queries @ chunk_vectors.T

    segment_starts = index.starts[chunk_start:chunk_end] - row_start
    per_token_max = np.maximum.reduceat(similarities, segment_starts, axis=1)

    per_token_max = per_token_max.reshape(n_queries, query_len, chunk_end - chunk_start)
    per_token_max *= query_mask_block[:, :, None]
    return per_token_max.sum(axis=1)


def score_queries(
    embeddings: Embeddings,
    keeps: Mapping[str, Sequence[int]],
    test_query_ids: Sequence[str],
    candidates: Mapping[str, set[str]] | None,
    scoring_config: ScoringConfig,
) -> Iterator[QueryScores]:
    """Score every test query against the pruned index, one query at a time.

    When `candidates` is given, a query is only ranked over its own candidate
    documents; the index itself is restricted to the union of all candidate
    pools so documents nobody asked for are never multiplied. When it is None,
    scoring is exhaustive. Yields results in `test_query_ids` order.
    """
    unknown_queries = [q for q in test_query_ids if q not in embeddings.query_index]
    if unknown_queries:
        raise ScoringError(
            f"{len(unknown_queries)} test query ID(s) are not in the embeddings, "
            f"e.g. {unknown_queries[:5]}"
        )

    scored_doc_ids = _documents_to_score(embeddings, candidates, test_query_ids)
    index = build_kept_index(embeddings, keeps, scored_doc_ids)
    doc_position = {doc_id: position for position, doc_id in enumerate(index.doc_ids)}

    query_len = int(embeddings.query_vectors.shape[1])
    max_rows = max(
        1,
        (scoring_config.sim_block_mb * BYTES_PER_MB)
        // (scoring_config.batch_size * query_len * BYTES_PER_FLOAT32),
    )
    chunks = _doc_chunk_bounds(index, max_rows)
    LOGGER.info(
        "scoring %d queries over %d documents (%d kept vectors) in %d document chunk(s)",
        len(test_query_ids),
        index.n_docs,
        index.n_vectors,
        len(chunks),
    )

    for batch_start in range(0, len(test_query_ids), scoring_config.batch_size):
        batch_query_ids = list(
            test_query_ids[batch_start : batch_start + scoring_config.batch_size]
        )
        rows = [embeddings.query_index[query_id] for query_id in batch_query_ids]
        query_block = np.asarray(embeddings.query_vectors[rows], dtype=np.float32)
        mask_block = np.asarray(embeddings.query_mask[rows], dtype=np.float32)

        batch_scores = np.empty((len(batch_query_ids), index.n_docs), dtype=np.float32)
        for chunk in chunks:
            batch_scores[:, chunk[0] : chunk[1]] = maxsim_block(
                query_block, mask_block, embeddings.doc_vectors, index, chunk
            )

        for row, query_id in enumerate(batch_query_ids):
            yield _rank_one_query(
                query_id, batch_scores[row], index.doc_ids, doc_position, candidates
            )


def _documents_to_score(
    embeddings: Embeddings,
    candidates: Mapping[str, set[str]] | None,
    test_query_ids: Sequence[str],
) -> list[str]:
    """Documents the index must cover: all of them, or the candidate union.

    Returned in corpus storage order so that reads stay sequential.
    """
    if candidates is None:
        return list(embeddings.doc_ids)
    empty = [query_id for query_id in test_query_ids if not candidates.get(query_id)]
    if empty:
        raise ScoringError(
            f"{len(empty)} test query/queries have an empty candidate pool, e.g. {empty[:5]}; "
            "every test query needs candidates to rank"
        )
    wanted: set[str] = set()
    for query_id in test_query_ids:
        wanted.update(candidates[query_id])
    unknown = sorted(wanted - set(embeddings.doc_index))
    if unknown:
        raise ScoringError(
            f"{len(unknown)} candidate document ID(s) are not in the corpus, e.g. {unknown[:5]}"
        )
    return [doc_id for doc_id in embeddings.doc_ids if doc_id in wanted]


def _rank_one_query(
    query_id: str,
    scores: np.ndarray,
    index_doc_ids: list[str],
    doc_position: Mapping[str, int],
    candidates: Mapping[str, set[str]] | None,
) -> QueryScores:
    """Restrict one query's scores to its candidates and rank them."""
    if candidates is None:
        doc_ids = index_doc_ids
        query_scores = scores
    else:
        pool = candidates[query_id]
        positions = np.array(sorted(doc_position[doc_id] for doc_id in pool), dtype=np.int64)
        doc_ids = [index_doc_ids[position] for position in positions]
        query_scores = scores[positions]

    order = rank_order(doc_ids, query_scores)
    return QueryScores(
        query_id=query_id,
        doc_ids=[doc_ids[position] for position in order],
        scores=query_scores[order],
    )
