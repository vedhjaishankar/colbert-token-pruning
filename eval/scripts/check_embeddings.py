"""Validate an embeddings directory against the documented format.

    python scripts/check_embeddings.py --config configs/scifact.yaml
    python scripts/check_embeddings.py --dir embeddings/scifact

Checks shapes, dtypes, offset monotonicity, unique IDs and unit norms, then
prints a summary. Exits non-zero if anything is wrong.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Allow running the script directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evalkit.config import load_config_or_exit  # noqa: E402
from evalkit.embeddings import Embeddings, EmbeddingsError, load_embeddings  # noqa: E402
from evalkit.logging_utils import setup_logging  # noqa: E402

LOGGER = logging.getLogger(__name__)

EXPECTED_VECTOR_DTYPE = np.float16
EXPECTED_OFFSET_DTYPE = np.int64
EXPECTED_TOKEN_ID_DTYPE = np.int32

# Norms are checked on a sample: a full pass over a large corpus is slow and
# a systematic normalisation bug shows up in any sample.
NORM_SAMPLE_SIZE = 10_000
NORM_TOLERANCE = 1e-2
NORM_SEED = 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line; exactly one of --config or --dir is required."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="dataset config YAML")
    source.add_argument("--dir", type=Path, help="embeddings directory")
    parser.add_argument("--verbose", action="store_true", help="log debug detail")
    return parser.parse_args(argv)


def check_dtypes(embeddings: Embeddings) -> list[str]:
    """Report any array whose dtype differs from the documented one."""
    problems = []
    for name, array, expected in (
        ("doc_vectors.npy", embeddings.doc_vectors, EXPECTED_VECTOR_DTYPE),
        ("query_vectors.npy", embeddings.query_vectors, EXPECTED_VECTOR_DTYPE),
        ("doc_offsets.npy", embeddings.doc_offsets, EXPECTED_OFFSET_DTYPE),
        ("doc_token_ids.npy", embeddings.doc_token_ids, EXPECTED_TOKEN_ID_DTYPE),
    ):
        if array.dtype != expected:
            problems.append(f"{name}: expected dtype {expected.__name__}, got {array.dtype}")
    return problems


def check_norms(embeddings: Embeddings) -> list[str]:
    """Report vectors that are not L2-normalised, from a fixed random sample."""
    problems = []
    rng = np.random.default_rng(NORM_SEED)

    n_doc_vectors = embeddings.doc_vectors.shape[0]
    if n_doc_vectors:
        sample = rng.choice(n_doc_vectors, size=min(NORM_SAMPLE_SIZE, n_doc_vectors), replace=False)
        norms = np.linalg.norm(
            np.asarray(embeddings.doc_vectors[np.sort(sample)], dtype=np.float32), axis=1
        )
        off = int(np.sum(np.abs(norms - 1.0) > NORM_TOLERANCE))
        if off:
            problems.append(
                f"doc_vectors.npy: {off}/{len(norms)} sampled vectors are not unit-norm "
                f"(min {norms.min():.4f}, max {norms.max():.4f})"
            )

    used = np.asarray(embeddings.query_mask)
    query_vectors = np.asarray(embeddings.query_vectors, dtype=np.float32)
    if used.any():
        norms = np.linalg.norm(query_vectors[used], axis=1)
        off = int(np.sum(np.abs(norms - 1.0) > NORM_TOLERANCE))
        if off:
            problems.append(
                f"query_vectors.npy: {off}/{len(norms)} used query vectors are not unit-norm "
                f"(min {norms.min():.4f}, max {norms.max():.4f})"
            )
    return problems


def check_contents(embeddings: Embeddings) -> list[str]:
    """Report empty documents and queries with no used positions."""
    problems = []
    counts = embeddings.doc_token_counts()
    empty = int(np.sum(counts == 0))
    if empty:
        first = embeddings.doc_ids[int(np.argmin(counts))]
        problems.append(f"{empty} document(s) have no stored vectors, e.g. {first!r}")
    unused = np.flatnonzero(~np.asarray(embeddings.query_mask).any(axis=1))
    if unused.size:
        problems.append(
            f"{unused.size} query/queries have no used positions in query_mask.npy, "
            f"e.g. {embeddings.query_ids[int(unused[0])]!r}"
        )
    return problems


def summarise(embeddings: Embeddings) -> str:
    """Human-readable description of a valid embeddings directory."""
    counts = embeddings.doc_token_counts()
    used_per_query = np.asarray(embeddings.query_mask).sum(axis=1)
    total_bytes = embeddings.doc_vectors.nbytes
    return "\n".join(
        [
            f"embeddings: {embeddings.directory}",
            f"  documents:       {embeddings.n_docs}",
            f"  stored vectors:  {embeddings.doc_vectors.shape[0]} "
            f"({total_bytes / (1024 * 1024):.1f} MB on disk)",
            f"  vectors per doc: mean {counts.mean():.1f}, min {counts.min()}, max {counts.max()}",
            f"  dimension:       {embeddings.dim}",
            f"  queries:         {len(embeddings.query_ids)} "
            f"(query_len {embeddings.query_vectors.shape[1]})",
            f"  used query positions: mean {used_per_query.mean():.1f}, "
            f"min {used_per_query.min()}, max {used_per_query.max()}",
            f"  distinct token IDs:   {len(np.unique(embeddings.doc_token_ids))}",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    """Validate an embeddings directory and print a summary."""
    args = parse_args(argv)
    setup_logging(args.verbose)
    directory = args.dir if args.dir else load_config_or_exit(args.config).paths.embeddings

    try:
        embeddings = load_embeddings(directory)
    except EmbeddingsError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1

    problems = check_dtypes(embeddings) + check_contents(embeddings) + check_norms(embeddings)
    print(summarise(embeddings))
    if problems:
        print("\nFAILED:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print("\nOK: embeddings match the documented format.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
