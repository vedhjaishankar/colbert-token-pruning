"""The budget rule: the one definition of how many vectors a document keeps."""

import pytest

from evalkit.budgets import BudgetRule, canonical_budget, required_keep_count


def rule(rounding: str = "ceil", min_keep: int = 1) -> BudgetRule:
    """A per-document-fraction rule with the given rounding and floor."""
    return BudgetRule(type="per_doc_fraction", rounding=rounding, min_keep=min_keep)


@pytest.mark.parametrize(
    ("n_tokens", "budget", "rounding", "expected"),
    [
        (100, "0.25", "ceil", 25),
        (10, "0.25", "ceil", 3),  # 2.5 rounds up
        (10, "0.25", "floor", 2),
        (10, "0.25", "round", 3),  # 2.5 rounds half up, not to even
        (10, "0.15", "round", 2),  # 1.5 rounds half up, not to even
        (4, "0.5", "ceil", 2),
        (1, "0.125", "ceil", 1),  # min_keep floor applies
    ],
)
def test_required_keep_count(n_tokens: int, budget: str, rounding: str, expected: int) -> None:
    assert required_keep_count(n_tokens, budget, rule(rounding=rounding)) == expected


def test_min_keep_raises_the_count() -> None:
    assert required_keep_count(10, "0.05", rule(min_keep=3)) == 3


def test_count_is_capped_at_the_document_length() -> None:
    assert required_keep_count(2, "1.0", rule(min_keep=5)) == 2


def test_full_budget_keeps_everything() -> None:
    assert required_keep_count(7, "1.0", rule()) == 7


def test_unknown_rule_type_is_rejected() -> None:
    bad = BudgetRule(type="per_corpus_quota", rounding="ceil", min_keep=1)
    with pytest.raises(ValueError, match="unknown budget_rule.type"):
        required_keep_count(10, "0.5", bad)


def test_unknown_rounding_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown budget_rule.rounding"):
        required_keep_count(10, "0.5", rule(rounding="nearest"))


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.25, "0.25"), ("0.25", "0.25"), ("0.250", "0.25"), (1, "1.0"), (0.125, "0.125")],
)
def test_canonical_budget(value: float | str, expected: str) -> None:
    assert canonical_budget(value) == expected
