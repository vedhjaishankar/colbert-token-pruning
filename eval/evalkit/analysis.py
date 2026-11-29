"""Summary statistics: retention, paired bootstrap CIs and win/loss/tie counts.

All comparisons are paired over queries: a method is only ever compared with
the reference on the queries both of them have. Datasets are never pooled.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

LOGGER = logging.getLogger(__name__)

FULL_METHOD = "full"
FULL_BUDGET = "1.0"

CI_LOWER_PERCENTILE = 2.5
CI_UPPER_PERCENTILE = 97.5
# Resample in blocks so a large bootstrap does not allocate one huge index array.
BOOTSTRAP_BLOCK = 1000

# Compared metrics where a smaller value is the better outcome, so that the
# summary can label the direction next to the win/loss counts.
LOWER_IS_BETTER = frozenset({"pair_reversal_rate"})


@dataclass(frozen=True)
class PairedComparison:
    """One method-versus-reference comparison on one metric at one budget."""

    metric: str
    n_queries: int
    mean_difference: float
    ci_low: float
    ci_high: float
    wins: int
    losses: int
    ties: int


def paired_bootstrap_ci(
    differences: Sequence[float] | np.ndarray,
    n_samples: int,
    seed: int,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of paired per-query differences.

    Resamples queries with replacement `n_samples` times from a generator
    seeded with `seed`, so the interval is reproducible. Returns
    (2.5th, 97.5th) percentile of the resampled means. An empty input gives
    (nan, nan); a single query gives its own difference as both bounds.
    """
    values = np.asarray(differences, dtype=np.float64)
    n = values.shape[0]
    if n == 0:
        return (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    means = np.empty(n_samples, dtype=np.float64)
    for block_start in range(0, n_samples, BOOTSTRAP_BLOCK):
        block_size = min(BOOTSTRAP_BLOCK, n_samples - block_start)
        indices = rng.integers(0, n, size=(block_size, n))
        means[block_start : block_start + block_size] = values[indices].mean(axis=1)

    low, high = np.percentile(means, [CI_LOWER_PERCENTILE, CI_UPPER_PERCENTILE])
    return (float(low), float(high))


def win_loss_tie(
    differences: Sequence[float] | np.ndarray,
    tie_tolerance: float,
    *,
    higher_is_better: bool,
) -> tuple[int, int, int]:
    """Count the queries this method wins, loses and ties against the reference.

    `differences` are raw method-minus-reference values. A **win is always the
    better outcome**: when `higher_is_better` is False the sign is flipped
    first, so for a metric like pair_reversal_rate a query where the method
    scores lower than the reference counts as a win. Ties are decided on
    magnitude alone and so do not depend on the direction.
    """
    values = np.asarray(differences, dtype=np.float64)
    ties = int(np.sum(np.abs(values) <= tie_tolerance))
    gains = values if higher_is_better else -values
    wins = int(np.sum(gains > tie_tolerance))
    losses = int(np.sum(gains < -tie_tolerance))
    return (wins, losses, ties)


def compare_paired(
    metric: str,
    method_values: dict[str, float],
    reference_values: dict[str, float],
    n_samples: int,
    seed: int,
    tie_tolerance: float,
) -> PairedComparison:
    """Compare a method with a reference on the queries they share.

    Queries are paired by ID and sorted, so the bootstrap draws from the same
    ordered sample on every run.

    `mean_difference` and the CI stay *raw* method-minus-reference values, so
    for a metric in LOWER_IS_BETTER a negative difference is the good result.
    The win/loss counts are direction-aware instead: a win is always the
    better outcome. Read the two together with `<prefix>_higher_is_better`.
    """
    shared = sorted(set(method_values) & set(reference_values))
    differences = np.array(
        [method_values[query_id] - reference_values[query_id] for query_id in shared],
        dtype=np.float64,
    )
    low, high = paired_bootstrap_ci(differences, n_samples, seed)
    wins, losses, ties = win_loss_tie(
        differences, tie_tolerance, higher_is_better=metric not in LOWER_IS_BETTER
    )
    return PairedComparison(
        metric=metric,
        n_queries=len(shared),
        mean_difference=float(differences.mean()) if differences.size else float("nan"),
        ci_low=low,
        ci_high=high,
        wins=wins,
        losses=losses,
        ties=ties,
    )


def retention(method_values: dict[str, float], full_values: dict[str, float]) -> tuple[float, int]:
    """Mean pruned nDCG@10 divided by mean full nDCG@10 over shared queries.

    This is a ratio of means, never a mean of per-query ratios: a query where
    the full model scores 0 would make the latter undefined. Returns
    (retention, n_shared_queries); retention is nan if the full mean is 0.
    """
    shared = sorted(set(method_values) & set(full_values))
    if not shared:
        return (float("nan"), 0)
    method_mean = float(np.mean([method_values[q] for q in shared]))
    full_mean = float(np.mean([full_values[q] for q in shared]))
    if full_mean == 0.0:
        return (float("nan"), len(shared))
    return (method_mean / full_mean, len(shared))
