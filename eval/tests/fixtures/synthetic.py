"""A tiny hand-checkable dataset: 6 documents, 4 queries, dimension 4.

Every token vector is a standard basis vector, so the dot product of two
tokens is 1 when they are the same token and 0 otherwise. MaxSim then reduces
to "how many of the query's used token types does this document contain",
which makes every expected score in the tests something a reader can count.

The deliberate design points:
  * ties everywhere, so the doc-ID tie-break is exercised;
  * q2 has a masked-out position, so the query mask matters;
  * q4 has only non-relevant judgments, so the drop rule is exercised;
  * d3 and d5 are unjudged for q1, so unjudged_frac@10 is non-zero.
"""

import json
from pathlib import Path

import numpy as np
import yaml

DATASET = "tiny"
DIM = 4
# Token IDs are arbitrary but distinct; the basis index identifies the vector.
TOKEN_ID_BASE = 1000

# doc_id -> basis index of each stored token, in storage order.
DOC_TOKENS: dict[str, list[int]] = {
    "d1": [0, 1, 2],
    "d2": [0, 0, 1],
    "d3": [1, 2, 3, 3],
    "d4": [3],
    "d5": [0, 2],
    "d6": [1, 3, 0, 2],
}

# query_id -> (basis index per position, whether the position is used).
QUERY_TOKENS: dict[str, tuple[list[int], list[bool]]] = {
    "q1": ([0, 1, 2], [True, True, True]),
    "q2": ([3, 0, 2], [True, True, False]),
    "q3": ([2, 2, 3], [True, True, True]),
    "q4": ([0, 0, 0], [True, False, False]),
}

QRELS: dict[str, dict[str, int]] = {
    "q1": {"d1": 2, "d6": 1, "d2": 0, "d4": 1},
    "q2": {"d6": 2, "d3": 1, "d1": 0},
    "q3": {"d3": 2, "d5": 1, "d6": 0},
    "q4": {"d1": 0},  # no relevant document: q4 is dropped from evaluation
}

TEST_QUERIES = ["q1", "q2", "q3", "q4"]
TRAIN_QUERIES = ["t1", "t2"]

DOC_IDS = list(DOC_TOKENS)
QUERY_IDS = list(QUERY_TOKENS)

# MaxSim score of every (query, document) pair, counted by hand from the token
# lists above: the number of distinct used query token types the document has.
EXPECTED_SCORES: dict[str, dict[str, float]] = {
    "q1": {"d1": 3.0, "d2": 2.0, "d3": 2.0, "d4": 0.0, "d5": 2.0, "d6": 3.0},
    "q2": {"d1": 1.0, "d2": 1.0, "d3": 1.0, "d4": 1.0, "d5": 1.0, "d6": 2.0},
    "q3": {"d1": 2.0, "d2": 0.0, "d3": 3.0, "d4": 1.0, "d5": 2.0, "d6": 3.0},
    "q4": {"d1": 1.0, "d2": 1.0, "d3": 0.0, "d4": 0.0, "d5": 1.0, "d6": 1.0},
}

# The resulting full-model rankings: score descending, ties by doc ID ascending.
EXPECTED_FULL_RANKING: dict[str, list[str]] = {
    "q1": ["d1", "d6", "d2", "d3", "d5", "d4"],
    "q2": ["d6", "d1", "d2", "d3", "d4", "d5"],
    "q3": ["d3", "d6", "d1", "d5", "d4", "d2"],
    "q4": ["d1", "d2", "d5", "d6", "d3", "d4"],
}

DEFAULT_CONFIG: dict = {
    "dataset": DATASET,
    "paths": {
        "embeddings": f"embeddings/{DATASET}",
        "qrels": f"data/{DATASET}/qrels/test.tsv",
        "test_queries": f"data/{DATASET}/splits/test_queries.txt",
        "train_queries": f"data/{DATASET}/splits/train_queries.txt",
        "candidates": None,
    },
    "budgets": [0.5],
    "budget_rule": {"type": "per_doc_fraction", "rounding": "ceil", "min_keep": 1},
    "scoring": {
        "run_depth": 100,
        "batch_size": 2,
        "bytes_per_value": 2,
        "sim_block_mb": 1,
    },
    "analysis": {
        "reference_method": "first_k",
        "primary": {
            "method": "idf",
            "reference": "first_k",
            "budget": 0.5,
            "metric": "ndcg@10",
        },
        "bootstrap_samples": 200,
        "seed": 0,
        "tie_tolerance": 1.0e-9,
    },
}


def basis_vector(index: int) -> np.ndarray:
    """A unit basis vector of dimension DIM."""
    vector = np.zeros(DIM, dtype=np.float16)
    vector[index] = 1.0
    return vector


def write_embeddings(directory: Path) -> None:
    """Write the synthetic embeddings directory in the documented format."""
    directory.mkdir(parents=True, exist_ok=True)

    doc_vectors = []
    doc_token_ids = []
    offsets = [0]
    for doc_id in DOC_IDS:
        for basis in DOC_TOKENS[doc_id]:
            doc_vectors.append(basis_vector(basis))
            doc_token_ids.append(TOKEN_ID_BASE + basis)
        offsets.append(len(doc_vectors))

    query_len = max(len(tokens) for tokens, _ in QUERY_TOKENS.values())
    query_vectors = np.zeros((len(QUERY_IDS), query_len, DIM), dtype=np.float16)
    query_mask = np.zeros((len(QUERY_IDS), query_len), dtype=np.bool_)
    for row, query_id in enumerate(QUERY_IDS):
        tokens, used = QUERY_TOKENS[query_id]
        for position, (basis, is_used) in enumerate(zip(tokens, used, strict=True)):
            query_vectors[row, position] = basis_vector(basis)
            query_mask[row, position] = is_used

    (directory / "doc_ids.json").write_text(json.dumps(DOC_IDS), encoding="utf-8")
    (directory / "query_ids.json").write_text(json.dumps(QUERY_IDS), encoding="utf-8")
    np.save(directory / "doc_offsets.npy", np.array(offsets, dtype=np.int64))
    np.save(directory / "doc_vectors.npy", np.stack(doc_vectors).astype(np.float16))
    np.save(directory / "doc_token_ids.npy", np.array(doc_token_ids, dtype=np.int32))
    np.save(directory / "query_vectors.npy", query_vectors)
    np.save(directory / "query_mask.npy", query_mask)


def write_qrels(path: Path, qrels: dict[str, dict[str, int]] = QRELS) -> None:
    """Write BEIR-format qrels, sorted so the file is reproducible."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["query-id\tcorpus-id\tscore"]
    for query_id in sorted(qrels):
        for doc_id in sorted(qrels[query_id]):
            lines.append(f"{query_id}\t{doc_id}\t{qrels[query_id][doc_id]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_query_split(path: Path, query_ids: list[str]) -> None:
    """Write a one-ID-per-line query split."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{query_id}\n" for query_id in query_ids), encoding="utf-8")


def _deep_update(base: dict, overrides: dict) -> dict:
    """Recursively merge `overrides` into a copy of `base`."""
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def build_dataset(
    root: Path,
    config_overrides: dict | None = None,
    train_queries: list[str] = TRAIN_QUERIES,
) -> Path:
    """Materialise the whole synthetic dataset under `root`.

    Writes the embeddings, qrels, query splits and a config, and returns the
    config path. Paths inside the config are relative, so tests must chdir to
    `root` before running any pipeline stage.
    """
    write_embeddings(root / "embeddings" / DATASET)
    write_qrels(root / "data" / DATASET / "qrels" / "test.tsv")
    write_query_split(root / "data" / DATASET / "splits" / "test_queries.txt", TEST_QUERIES)
    write_query_split(root / "data" / DATASET / "splits" / "train_queries.txt", train_queries)

    config = _deep_update(DEFAULT_CONFIG, config_overrides or {})
    config_path = root / "configs" / f"{DATASET}.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path
