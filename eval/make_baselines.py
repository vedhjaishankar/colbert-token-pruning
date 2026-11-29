"""Write keep-files for the trivial baselines.

    python make_baselines.py --config configs/scifact.yaml

Produces `full` (budget 1.0, every position) plus `random_s0..s2`, `first_k`
and `idf` at every budget in the config. All of them obey the same budget rule
the validator enforces, so these files double as fixtures and smoke tests.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

from evalkit.analysis import FULL_BUDGET, FULL_METHOD
from evalkit.budgets import required_keep_count
from evalkit.config import Config, load_config_or_exit
from evalkit.embeddings import Embeddings, load_embeddings
from evalkit.keepfiles import write_keep_file
from evalkit.logging_utils import setup_logging

LOGGER = logging.getLogger(__name__)

RANDOM_SEEDS = (0, 1, 2)
FIRST_K_METHOD = "first_k"
IDF_METHOD = "idf"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the baseline-generator command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="dataset config YAML")
    parser.add_argument("--verbose", action="store_true", help="log debug detail")
    return parser.parse_args(argv)


def keep_counts(embeddings: Embeddings, budget: str, config: Config) -> list[int]:
    """How many vectors each document keeps at this budget, in storage order."""
    return [
        required_keep_count(int(n_tokens), budget, config.budget_rule)
        for n_tokens in embeddings.doc_token_counts()
    ]


def full_keeps(embeddings: Embeddings) -> dict[str, list[int]]:
    """Every stored position of every document."""
    return {
        doc_id: list(range(embeddings.doc_token_count(index)))
        for index, doc_id in enumerate(embeddings.doc_ids)
    }


def first_k_keeps(embeddings: Embeddings, counts: list[int]) -> dict[str, list[int]]:
    """The first `k` positions in storage order."""
    return {doc_id: list(range(counts[index])) for index, doc_id in enumerate(embeddings.doc_ids)}


def random_keeps(embeddings: Embeddings, counts: list[int], seed: int) -> dict[str, list[int]]:
    """A seeded uniform sample of `k` positions, sorted ascending.

    Documents are drawn in storage order from one generator, so the whole file
    is reproducible from the seed alone.
    """
    rng = np.random.default_rng(seed)
    keeps = {}
    for index, doc_id in enumerate(embeddings.doc_ids):
        n_tokens = embeddings.doc_token_count(index)
        chosen = rng.choice(n_tokens, size=counts[index], replace=False)
        keeps[doc_id] = sorted(int(position) for position in chosen)
    return keeps


def token_idf(embeddings: Embeddings) -> dict[int, float]:
    """Inverse document frequency of every token ID in this corpus.

    Document frequency counts a token ID once per document that contains it;
    idf is log(n_docs / df), so a token in every document gets 0.
    """
    document_frequency: dict[int, int] = {}
    for index in range(embeddings.n_docs):
        for token_id in np.unique(embeddings.doc_token_ids_for(index)):
            document_frequency[int(token_id)] = document_frequency.get(int(token_id), 0) + 1
    n_docs = embeddings.n_docs
    return {token_id: float(np.log(n_docs / df)) for token_id, df in document_frequency.items()}


def idf_keeps(
    embeddings: Embeddings, counts: list[int], idf: dict[int, float]
) -> dict[str, list[int]]:
    """The `k` positions whose token IDs have the highest idf.

    Equal idf values -- including repeats of one token inside a document --
    are broken by position ascending, so the result is deterministic.
    """
    keeps = {}
    for index, doc_id in enumerate(embeddings.doc_ids):
        token_ids = embeddings.doc_token_ids_for(index)
        ordered = sorted(
            range(len(token_ids)),
            key=lambda position: (-idf[int(token_ids[position])], position),
        )
        keeps[doc_id] = sorted(ordered[: counts[index]])
    return keeps


def main(argv: list[str] | None = None) -> int:
    """Write every baseline keep-file for the dataset in the config."""
    args = parse_args(argv)
    setup_logging(args.verbose)
    config = load_config_or_exit(args.config)
    started = time.perf_counter()

    embeddings = load_embeddings(config.paths.embeddings)
    written: list[Path] = []

    full_path = config.keep_file(FULL_METHOD, FULL_BUDGET)
    write_keep_file(full_path, full_keeps(embeddings), embeddings.doc_ids)
    written.append(full_path)

    idf = token_idf(embeddings)
    for budget in config.budgets:
        counts = keep_counts(embeddings, budget, config)
        by_method = {
            FIRST_K_METHOD: first_k_keeps(embeddings, counts),
            IDF_METHOD: idf_keeps(embeddings, counts, idf),
        }
        for seed in RANDOM_SEEDS:
            by_method[f"random_s{seed}"] = random_keeps(embeddings, counts, seed)
        for method, keeps in sorted(by_method.items()):
            path = config.keep_file(method, budget)
            write_keep_file(path, keeps, embeddings.doc_ids)
            written.append(path)

    LOGGER.info(
        "done: wrote %d keep-file(s) for %d budget(s) in %.1fs under %s",
        len(written),
        len(config.budgets),
        time.perf_counter() - started,
        config.paths.keeps_root,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
