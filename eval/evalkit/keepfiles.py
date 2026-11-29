"""Keep-files: the one artifact every pruning method hands over.

Format: JSON Lines, one object per document,
`{"doc_id": "1234", "keep": [0, 3, 7, 15]}`. Positions index into that
document's own stored vectors, so 0 is its first vector.
"""

import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from evalkit.budgets import BudgetRule, required_keep_count
from evalkit.embeddings import Embeddings
from evalkit.io_utils import atomic_write_text

LOGGER = logging.getLogger(__name__)

# A malformed keep-file usually has the same mistake on many lines; listing
# every one buries the useful part of the message.
MAX_REPORTED_PROBLEMS = 10


class KeepFileError(Exception):
    """Raised when a keep-file is missing, malformed or breaks the budget rule."""


def read_keep_file(path: Path) -> dict[str, list[int]]:
    """Read a keep-file into {doc_id: positions}.

    Positions are returned exactly as written; `validate_keeps` is what decides
    whether they are acceptable. Raises KeepFileError naming the line number
    for malformed JSON, a missing field or a repeated document.
    """
    if not path.is_file():
        raise KeepFileError(f"keep-file not found: {path}")
    keeps: dict[str, list[int]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise KeepFileError(f"{path} line {line_number}: invalid JSON ({error})") from None
            if not isinstance(record, dict) or "doc_id" not in record or "keep" not in record:
                raise KeepFileError(
                    f"{path} line {line_number}: expected an object with 'doc_id' and 'keep'"
                )
            doc_id = record["doc_id"]
            if not isinstance(doc_id, str):
                raise KeepFileError(
                    f"{path} line {line_number}: 'doc_id' must be a string, "
                    f"got {type(doc_id).__name__}"
                )
            if doc_id in keeps:
                raise KeepFileError(f"{path} line {line_number}: document {doc_id!r} appears twice")
            positions = record["keep"]
            if not isinstance(positions, list):
                raise KeepFileError(
                    f"{path} line {line_number}: 'keep' must be a list, "
                    f"got {type(positions).__name__}"
                )
            keeps[doc_id] = positions
    LOGGER.info("read %d keep-file entries from %s", len(keeps), path)
    return keeps


def write_keep_file(
    path: Path, keeps: Mapping[str, Sequence[int]], doc_order: Iterable[str]
) -> None:
    """Write a keep-file, one line per document in `doc_order`.

    Writing in a fixed document order (storage order, in practice) keeps the
    output byte-identical across runs.
    """
    with atomic_write_text(path) as handle:
        for doc_id in doc_order:
            positions = [int(position) for position in keeps[doc_id]]
            handle.write(json.dumps({"doc_id": doc_id, "keep": positions}, sort_keys=True) + "\n")


def validate_keeps(
    keeps: Mapping[str, Sequence[int]],
    embeddings: Embeddings,
    budget: float | str,
    rule: BudgetRule,
    *,
    allow_budget_mismatch: bool = False,
    source: str = "keep-file",
) -> None:
    """Check a keep-file against the corpus and the budget rule.

    Structural problems always fail: a document missing from the keep-file, an
    unknown document ID, and positions that are not unique in-range integers.
    The two count problems -- fewer than `rule.min_keep` positions, and a count
    that differs from the budget rule -- are downgraded to a warning when
    `allow_budget_mismatch` is set. Raises KeepFileError listing the problems.
    """
    structural: list[str] = []
    count_problems: list[str] = []

    unknown = sorted(set(keeps) - set(embeddings.doc_index))
    for doc_id in unknown[:MAX_REPORTED_PROBLEMS]:
        structural.append(f"document {doc_id!r} is not in the corpus")
    if len(unknown) > MAX_REPORTED_PROBLEMS:
        structural.append(f"...and {len(unknown) - MAX_REPORTED_PROBLEMS} more unknown documents")

    missing = [doc_id for doc_id in embeddings.doc_ids if doc_id not in keeps]
    for doc_id in missing[:MAX_REPORTED_PROBLEMS]:
        structural.append(f"document {doc_id!r} is missing from the keep-file")
    if len(missing) > MAX_REPORTED_PROBLEMS:
        structural.append(f"...and {len(missing) - MAX_REPORTED_PROBLEMS} more missing documents")

    for doc_id, positions in keeps.items():
        doc_index = embeddings.doc_index.get(doc_id)
        if doc_index is None:
            continue
        n_tokens = embeddings.doc_token_count(doc_index)

        non_integers = [p for p in positions if not isinstance(p, int) or isinstance(p, bool)]
        if non_integers:
            structural.append(
                f"document {doc_id!r}: positions must be integers, got {non_integers[:3]!r}"
            )
            continue
        out_of_range = [p for p in positions if p < 0 or p >= n_tokens]
        if out_of_range:
            structural.append(
                f"document {doc_id!r}: positions {sorted(set(out_of_range))[:3]!r} are outside "
                f"its range 0..{n_tokens - 1}"
            )
        counts = Counter(positions)
        duplicates = sorted(position for position, n in counts.items() if n > 1)
        if duplicates:
            structural.append(f"document {doc_id!r}: duplicate positions {duplicates[:3]!r}")

        kept = len(set(positions))
        if kept < rule.min_keep:
            count_problems.append(
                f"document {doc_id!r}: keeps {kept} vectors, below budget_rule.min_keep "
                f"({rule.min_keep})"
            )
            continue
        expected = required_keep_count(n_tokens, budget, rule)
        if kept != expected:
            count_problems.append(
                f"document {doc_id!r}: keeps {kept} vectors, budget rule requires {expected} "
                f"(document has {n_tokens} tokens, budget {budget})"
            )

    problems = list(structural)
    if count_problems and not allow_budget_mismatch:
        problems.extend(count_problems)
    elif count_problems:
        LOGGER.warning(
            "%s: %d document(s) do not match the budget rule; continuing because "
            "--allow-budget-mismatch was set. First: %s",
            source,
            len(count_problems),
            count_problems[0],
        )

    if problems:
        shown = problems[:MAX_REPORTED_PROBLEMS]
        suffix = (
            f"\n  ...and {len(problems) - MAX_REPORTED_PROBLEMS} more problems"
            if len(problems) > MAX_REPORTED_PROBLEMS
            else ""
        )
        raise KeepFileError(
            f"{source} failed validation ({len(problems)} problem(s)):\n  "
            + "\n  ".join(shown)
            + suffix
        )
