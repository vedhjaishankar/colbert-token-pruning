"""Paired bootstrap confidence intervals, win/loss/tie counts and retention."""

import numpy as np
import pytest

from evalkit.analysis import (
    compare_paired,
    paired_bootstrap_ci,
    retention,
    win_loss_tie,
)
from evalkit.summaries import comparison_note

SAMPLES = 2000
SEED = 0
TIE_TOLERANCE = 1e-9


def constant_values(value: float, n: int = 20) -> dict[str, float]:
    """n queries all holding the same metric value."""
    return {f"q{i}": value for i in range(n)}


def test_identical_method_and_reference_give_zero_difference_and_a_ci_containing_zero() -> None:
    values = {f"q{i}": 0.1 * i for i in range(20)}
    comparison = compare_paired("ndcg@10", values, values, SAMPLES, SEED, TIE_TOLERANCE)

    assert comparison.mean_difference == pytest.approx(0.0)
    assert comparison.ci_low <= 0.0 <= comparison.ci_high
    assert (comparison.wins, comparison.losses) == (0, 0)
    assert comparison.ties == 20


def test_a_constant_shift_gives_a_degenerate_ci_at_the_shift() -> None:
    """Every resample has the same mean, so both CI bounds land on +0.1."""
    method = constant_values(0.5)
    reference = constant_values(0.4)
    comparison = compare_paired("ndcg@10", method, reference, SAMPLES, SEED, TIE_TOLERANCE)

    assert comparison.mean_difference == pytest.approx(0.1)
    assert comparison.ci_low == pytest.approx(0.1)
    assert comparison.ci_high == pytest.approx(0.1)
    assert (comparison.wins, comparison.losses, comparison.ties) == (20, 0, 0)


def test_the_ci_brackets_the_mean_of_a_noisy_difference() -> None:
    rng = np.random.default_rng(7)
    differences = rng.normal(0.05, 0.1, size=200)
    low, high = paired_bootstrap_ci(differences, SAMPLES, SEED)

    assert low < differences.mean() < high
    assert low > differences.mean() - 0.1


def test_the_bootstrap_is_reproducible_from_the_seed() -> None:
    rng = np.random.default_rng(1)
    differences = rng.normal(0.0, 1.0, size=50)

    assert paired_bootstrap_ci(differences, SAMPLES, SEED) == paired_bootstrap_ci(
        differences, SAMPLES, SEED
    )
    assert paired_bootstrap_ci(differences, SAMPLES, SEED) != paired_bootstrap_ci(
        differences, SAMPLES, SEED + 1
    )


def test_an_empty_comparison_gives_nan_bounds() -> None:
    low, high = paired_bootstrap_ci([], SAMPLES, SEED)
    assert np.isnan(low) and np.isnan(high)


def test_only_shared_queries_are_paired() -> None:
    method = {"q1": 0.5, "q2": 0.5, "q3": 0.9}
    reference = {"q1": 0.4, "q2": 0.4}
    comparison = compare_paired("ndcg@10", method, reference, SAMPLES, SEED, TIE_TOLERANCE)

    assert comparison.n_queries == 2
    assert comparison.mean_difference == pytest.approx(0.1)


def test_win_loss_tie_uses_the_tolerance() -> None:
    differences = [0.2, -0.2, 1e-12, 0.0]
    assert win_loss_tie(differences, TIE_TOLERANCE, higher_is_better=True) == (1, 1, 2)


def test_win_loss_tie_counts_a_smaller_value_as_a_win_when_lower_is_better() -> None:
    """The same differences, read the other way round: wins and losses swap."""
    differences = [0.2, -0.2, 1e-12, 0.0]
    assert win_loss_tie(differences, TIE_TOLERANCE, higher_is_better=False) == (1, 1, 2)

    differences = [-0.3, -0.2, 0.4]
    assert win_loss_tie(differences, TIE_TOLERANCE, higher_is_better=False) == (2, 1, 0)
    assert win_loss_tie(differences, TIE_TOLERANCE, higher_is_better=True) == (1, 2, 0)


def test_ties_do_not_depend_on_the_metric_direction() -> None:
    differences = [0.0, 1e-12, -1e-12, 0.5]
    _, _, ties_up = win_loss_tie(differences, TIE_TOLERANCE, higher_is_better=True)
    _, _, ties_down = win_loss_tie(differences, TIE_TOLERANCE, higher_is_better=False)
    assert ties_up == ties_down == 3


def test_fewer_reversals_than_the_reference_counts_as_a_win() -> None:
    """pair_reversal_rate is lower-is-better, so the method with fewer wins.

    The mean difference stays a raw method-minus-reference value, so it is
    negative here even though every query is a win.
    """
    method = {"q1": 0.1, "q2": 0.2, "q3": 0.3}
    reference = {"q1": 0.4, "q2": 0.5, "q3": 0.6}
    comparison = compare_paired(
        "pair_reversal_rate", method, reference, SAMPLES, SEED, TIE_TOLERANCE
    )

    assert (comparison.wins, comparison.losses, comparison.ties) == (3, 0, 0)
    assert comparison.mean_difference == pytest.approx(-0.3)


def test_more_reversals_than_the_reference_counts_as_a_loss() -> None:
    method = {"q1": 0.6, "q2": 0.7}
    reference = {"q1": 0.2, "q2": 0.3}
    comparison = compare_paired(
        "pair_reversal_rate", method, reference, SAMPLES, SEED, TIE_TOLERANCE
    )

    assert (comparison.wins, comparison.losses, comparison.ties) == (0, 2, 0)
    assert comparison.mean_difference == pytest.approx(0.4)


def test_the_same_differences_flip_between_a_higher_and_a_lower_is_better_metric() -> None:
    """One sample, two metrics: ndcg@10 sees losses where reversals see wins."""
    method = {"q1": 0.1, "q2": 0.2}
    reference = {"q1": 0.4, "q2": 0.5}

    higher = compare_paired("ndcg@10", method, reference, SAMPLES, SEED, TIE_TOLERANCE)
    lower = compare_paired("pair_reversal_rate", method, reference, SAMPLES, SEED, TIE_TOLERANCE)

    assert (higher.wins, higher.losses) == (0, 2)
    assert (lower.wins, lower.losses) == (2, 0)
    assert higher.mean_difference == pytest.approx(lower.mean_difference)


def test_retention_is_a_ratio_of_means_not_a_mean_of_ratios() -> None:
    """Means are 0.25 and 0.5, so retention is 0.5; the mean of ratios would be 0.25."""
    pruned = {"q1": 0.0, "q2": 0.5}
    full = {"q1": 0.5, "q2": 0.5}
    ratio, n_shared = retention(pruned, full)

    assert ratio == pytest.approx(0.5)
    assert n_shared == 2


def test_retention_of_the_full_model_against_itself_is_one() -> None:
    full = {"q1": 0.3, "q2": 0.8, "q3": 0.0}
    ratio, _ = retention(full, full)
    assert ratio == pytest.approx(1.0)


def test_retention_uses_only_shared_queries() -> None:
    pruned = {"q1": 0.4}
    full = {"q1": 0.8, "q2": 0.0}
    ratio, n_shared = retention(pruned, full)

    assert ratio == pytest.approx(0.5)
    assert n_shared == 1


def test_retention_is_nan_when_the_full_model_scores_zero() -> None:
    ratio, _ = retention({"q1": 0.0}, {"q1": 0.0})
    assert np.isnan(ratio)


def test_the_comparison_note_gives_the_good_sign_of_the_difference() -> None:
    """Wins read the same either way, so the note must pin the mean_diff sign.

    `mean_diff` stays a raw method-minus-reference value, so without this a
    reader could take a negative reversal-rate difference for a bad result.
    """
    assert "**positive** difference" in comparison_note("ndcg@10")
    assert "**negative** difference" in comparison_note("pair_reversal_rate")
    for metric in ("ndcg@10", "pair_reversal_rate"):
        assert "A win is a query where this method beats the reference" in comparison_note(metric)
