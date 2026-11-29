"""Per-query metric definitions.

Three metrics come from `ir_measures` (nDCG@10, MRR@10, recall@100) and three
compare a pruned run against the full model's ranking (top-10 overlap, pair
reversal rate, unjudged fraction).

`ir_measures` re-ranks a run by score and breaks ties its own way, which would
disagree with this pipeline's "ties go to the lower document ID" rule. To keep
one tie-break everywhere, the run handed to `ir_measures` carries
rank-derived scores (`-rank`) rather than raw MaxSim scores.
"""

import logging
from collections.abc import Mapping, Sequence

import ir_measures
from ir_measures import RR, R, nDCG

LOGGER = logging.getLogger(__name__)

OVERLAP_CUTOFF = 10
NDCG_CUTOFF = 10
MRR_CUTOFF = 10
RECALL_CUTOFF = 100

# Relevance threshold for the binary measures: a label of 1 or more is
# relevant, a label of 0 is judged non-relevant.
RELEVANT_LABEL = 1

NDCG_MEASURE = nDCG @ NDCG_CUTOFF
MRR_MEASURE = RR(rel=RELEVANT_LABEL) @ MRR_CUTOFF
RECALL_MEASURE = R(rel=RELEVANT_LABEL) @ RECALL_CUTOFF

IR_MEASURES = (NDCG_MEASURE, MRR_MEASURE, RECALL_MEASURE)
IR_MEASURE_COLUMNS = {
    NDCG_MEASURE: "ndcg@10",
    MRR_MEASURE: "mrr@10",
    RECALL_MEASURE: "recall@100",
}


class MetricsError(Exception):
    """Raised when a metric cannot be computed from the inputs given."""


def top_k_overlap(full_top: Sequence[str], run_top: Sequence[str]) -> float:
    """Fraction of the full model's top 10 that this run also puts in its top 10.

    The denominator is the number of documents the full model actually
    retrieved, capped at 10. That is 10 for any real corpus; on a corpus with
    fewer than 10 candidates it keeps a run that reproduces the full model at
    1.0 instead of penalising it for a short list.
    """
    reference = list(full_top)[:OVERLAP_CUTOFF]
    if not reference:
        raise MetricsError("cannot compute top-10 overlap: the full model retrieved nothing")
    shared = set(reference) & set(list(run_top)[:OVERLAP_CUTOFF])
    return len(shared) / len(reference)


def pair_reversal_rate(full_top: Sequence[str], run_rank: Mapping[str, int]) -> float:
    """Fraction of the full model's top-10 ordered pairs this run flips.

    Takes every pair (i, j) the full model ranks i above j -- 45 pairs for a
    full top 10 -- and counts the pairs where this run ranks j above i.
    `run_rank` maps document ID to this run's rank (1 is best), which already
    encodes the shared doc-ID tie-break, so equal MaxSim scores never count as
    a reversal. Returns 0.0 when there are fewer than two documents to pair.
    """
    reference = list(full_top)[:OVERLAP_CUTOFF]
    missing = [doc_id for doc_id in reference if doc_id not in run_rank]
    if missing:
        raise MetricsError(
            f"the run is missing {len(missing)} of the full model's top-10 documents "
            f"(e.g. {missing[:3]}); score.py must always include them"
        )
    reversals = 0
    pairs = 0
    for i in range(len(reference)):
        for j in range(i + 1, len(reference)):
            pairs += 1
            if run_rank[reference[j]] < run_rank[reference[i]]:
                reversals += 1
    if pairs == 0:
        return 0.0
    return reversals / pairs


def unjudged_fraction(run_top: Sequence[str], judged_docs: Mapping[str, int]) -> float:
    """Fraction of this run's top 10 with no qrels entry at all.

    A label of 0 counts as judged. Returns 0.0 for an empty result list.
    """
    top = list(run_top)[:OVERLAP_CUTOFF]
    if not top:
        return 0.0
    unjudged = sum(1 for doc_id in top if doc_id not in judged_docs)
    return unjudged / len(top)


def ranks_from_order(ranked_doc_ids: Sequence[str]) -> dict[str, int]:
    """Map each document to its 1-based position in a ranked list."""
    return {doc_id: position + 1 for position, doc_id in enumerate(ranked_doc_ids)}


def ir_measures_per_query(
    qrels: Mapping[str, Mapping[str, int]],
    ranked_docs: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, float]]:
    """Compute nDCG@10, MRR@10 and recall@100 per query with `ir_measures`.

    `ranked_docs` maps a query to its documents best-first. Scores are derived
    from rank so that `ir_measures` reproduces this pipeline's ordering exactly
    instead of re-sorting by MaxSim and breaking ties its own way. Returns
    {query_id: {column_name: value}} for the queries present in both inputs.
    """
    run = {
        query_id: {doc_id: float(-rank) for doc_id, rank in ranks_from_order(docs).items()}
        for query_id, docs in ranked_docs.items()
        if query_id in qrels
    }
    graded_qrels = {
        query_id: {doc_id: int(label) for doc_id, label in labels.items()}
        for query_id, labels in qrels.items()
        if query_id in run
    }

    results: dict[str, dict[str, float]] = {query_id: {} for query_id in run}
    for metric in ir_measures.iter_calc(list(IR_MEASURES), graded_qrels, run):
        column = IR_MEASURE_COLUMNS.get(metric.measure)
        if column is not None:
            results[metric.query_id][column] = float(metric.value)
    return results
