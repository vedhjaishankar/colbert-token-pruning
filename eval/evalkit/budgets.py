"""The token budget rule.

Every stage that needs to know how many vectors a document should keep calls
`required_keep_count`, so the baseline generator and the keep-file validator
can never drift apart. The rule itself is config, never hard-coded.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BudgetRule:
    """How many vectors a document of a given length must keep."""

    type: str
    rounding: str
    min_keep: int


_ROUNDING_FUNCTIONS = {
    "ceil": math.ceil,
    "floor": math.floor,
    # Round half *up* rather than Python's round-half-to-even, so the rule is
    # the one a reader would compute by hand and does not depend on parity.
    "round": lambda value: math.floor(value + 0.5),
}


def canonical_budget(budget: float | str) -> str:
    """Return the canonical string label for a budget.

    Budgets appear in file names (`keeps/<dataset>/<method>/0.25.jsonl`) and as
    a column value, so one spelling has to win: `str(float(budget))`. That maps
    0.25, "0.25" and "0.250" all to "0.25", and 1 to "1.0".
    """
    return str(float(budget))


def required_keep_count(n_tokens: int, budget: float | str, rule: BudgetRule) -> int:
    """Number of vectors a document of `n_tokens` tokens must keep.

    For `per_doc_fraction` the count is
    `max(min_keep, rounding(fraction * n_tokens))`, capped at `n_tokens`.
    Raises ValueError for an unknown rule type or rounding mode.
    """
    if rule.type != "per_doc_fraction":
        raise ValueError(
            f"unknown budget_rule.type {rule.type!r}; supported types: 'per_doc_fraction'"
        )
    try:
        round_fn = _ROUNDING_FUNCTIONS[rule.rounding]
    except KeyError:
        raise ValueError(
            f"unknown budget_rule.rounding {rule.rounding!r}; "
            f"supported: {sorted(_ROUNDING_FUNCTIONS)}"
        ) from None

    fraction = float(budget)
    target = round_fn(fraction * n_tokens)
    return min(n_tokens, max(rule.min_keep, target))
