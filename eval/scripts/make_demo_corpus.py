"""Build a deterministic stand-in corpus for validating the whole pipeline.

    python scripts/make_demo_corpus.py --beir-dir data/beir/scifact --dataset scifact_demo

THIS IS NOT A ColBERT ENCODER AND ITS SCORES ARE NOT A RESEARCH RESULT.

It exists for one purpose: to let `score.py`, `evaluate.py` and `analyze.py`
be run end to end, at the real scale of a BEIR dataset and against real
relevance judgments, before any teammate has produced real ColBERT
embeddings. Numbers it produces validate the evaluation pipeline, never a
pruning method.

What it writes is a *lexical* stand-in for ColBERT's token embeddings: every
distinct word type in the corpus gets one fixed random unit vector, and a
document stores one vector per word occurrence. Because two vectors have dot
product 1.0 exactly when they are the same word and roughly 0 otherwise,
MaxSim over these vectors degenerates to a coordination match -- "how many of
the query's words does this document contain". That is a weak retrieval model,
but it is a real one: it ranks relevant SciFact documents above irrelevant
ones, so retention and overlap move in directions a reader can sanity-check,
which random vectors could never do.

Outputs, all in the formats documented in the top-level README:

    embeddings/<dataset>/            the seven embedding arrays
    data/<dataset>/qrels/test.tsv    BEIR qrels, re-emitted sorted
    data/<dataset>/splits/test_queries.txt
    data/<dataset>/splits/train_queries.txt

Rerunning with the same inputs and seed rewrites byte-identical files: a word
type's vector is drawn from a generator seeded by the word itself, so it does
not depend on corpus order or on which other words are present.
"""

import argparse
import hashlib
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np

# Allow running the script directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evalkit.datasets import check_no_leakage  # noqa: E402
from evalkit.io_utils import atomic_write_text  # noqa: E402
from evalkit.logging_utils import setup_logging  # noqa: E402

LOGGER = logging.getLogger(__name__)

# ColBERTv2's own defaults, so the generated shapes match what the real
# embeddings will look like.
DEFAULT_DIM = 128
DEFAULT_MAX_DOC_TOKENS = 180
DEFAULT_QUERY_LEN = 32
DEFAULT_SEED = 0

WORD_PATTERN = re.compile(r"[a-z0-9]+")


class DemoCorpusError(Exception):
    """Raised when the BEIR input directory is missing or unusable."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--beir-dir",
        required=True,
        type=Path,
        help="extracted BEIR dataset (corpus.jsonl, queries.jsonl, qrels/)",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="name of the dataset to write, e.g. scifact_demo",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("."),
        help="repository root to write embeddings/ and data/ under (default: .)",
    )
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM, help="embedding dimension")
    parser.add_argument(
        "--max-doc-tokens",
        type=int,
        default=DEFAULT_MAX_DOC_TOKENS,
        help="truncate each document to this many word occurrences",
    )
    parser.add_argument(
        "--query-len",
        type=int,
        default=DEFAULT_QUERY_LEN,
        help="padded width of the query vector array",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="vector generation seed")
    parser.add_argument("--verbose", action="store_true", help="log debug detail")
    return parser.parse_args(argv)


def tokenize(text: str, limit: int) -> list[str]:
    """Lowercase word types in order of occurrence, truncated to `limit`."""
    return WORD_PATTERN.findall(text.lower())[:limit]


def read_jsonl_field(path: Path, field: str, limit: int) -> dict[str, list[str]]:
    """Read a BEIR JSONL file into {id: tokens}, joining `title` with `field`.

    BEIR puts a document's identifier in `_id` and, for a corpus, its heading
    in `title`; the heading is prepended because it is part of the text a
    retrieval model sees.
    """
    if not path.is_file():
        raise DemoCorpusError(f"BEIR file not found: {path}")
    tokens_by_id: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise DemoCorpusError(f"{path} line {line_number}: invalid JSON: {error}") from None
            record_id = record.get("_id")
            if not isinstance(record_id, str) or not record_id:
                raise DemoCorpusError(f"{path} line {line_number}: missing or non-string '_id'")
            if record_id in tokens_by_id:
                raise DemoCorpusError(f"{path} line {line_number}: duplicate _id {record_id!r}")
            text = " ".join(part for part in (record.get("title"), record.get(field)) if part)
            tokens = tokenize(text, limit)
            if not tokens:
                raise DemoCorpusError(
                    f"{path} line {line_number}: {record_id!r} has no word characters, "
                    f"so it would store zero vectors"
                )
            tokens_by_id[record_id] = tokens
    LOGGER.info("read %d records from %s", len(tokens_by_id), path)
    return tokens_by_id


def read_qrels_tsv(path: Path) -> list[tuple[str, str, int]]:
    """Read a BEIR qrels TSV into (query_id, doc_id, label) triples."""
    if not path.is_file():
        raise DemoCorpusError(f"BEIR qrels file not found: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].split("\t") != ["query-id", "corpus-id", "score"]:
        raise DemoCorpusError(f"{path}: expected header 'query-id\\tcorpus-id\\tscore'")
    triples = []
    for line_number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 3:
            raise DemoCorpusError(f"{path} line {line_number}: expected 3 tab-separated fields")
        try:
            label = int(fields[2])
        except ValueError:
            raise DemoCorpusError(
                f"{path} line {line_number}: score {fields[2]!r} is not an integer"
            ) from None
        triples.append((fields[0], fields[1], label))
    return triples


def build_vocabulary(token_lists: list[list[str]]) -> dict[str, int]:
    """Map every word type to an int32 ID, assigned in sorted order.

    Sorting rather than first-seen order keeps the IDs independent of the
    order documents happen to appear in, which the IDF baseline reads.
    """
    vocabulary = sorted({token for tokens in token_lists for token in tokens})
    return {term: index for index, term in enumerate(vocabulary)}


def word_vectors(vocabulary: dict[str, int], dim: int, seed: int) -> np.ndarray:
    """One fixed unit vector per word type, as a (n_terms, dim) float16 array.

    Each vector is drawn from a generator seeded by the word itself, so the
    same word always gets the same vector no matter what else is in the
    corpus. Distinct words are near-orthogonal in high dimensions, which is
    what makes MaxSim over these vectors behave as a word-overlap match.
    """
    table = np.zeros((len(vocabulary), dim), dtype=np.float16)
    for term, index in vocabulary.items():
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
        rng = np.random.default_rng([seed, int.from_bytes(digest, "big")])
        vector = rng.standard_normal(dim)
        table[index] = (vector / np.linalg.norm(vector)).astype(np.float16)
    return table


def write_embeddings(
    directory: Path,
    doc_tokens: dict[str, list[str]],
    query_tokens: dict[str, list[str]],
    vocabulary: dict[str, int],
    table: np.ndarray,
    query_len: int,
) -> None:
    """Write the seven embedding arrays in the documented format."""
    directory.mkdir(parents=True, exist_ok=True)
    dim = table.shape[1]

    doc_ids = list(doc_tokens)
    token_ids: list[int] = []
    offsets = [0]
    for doc_id in doc_ids:
        token_ids.extend(vocabulary[token] for token in doc_tokens[doc_id])
        offsets.append(len(token_ids))
    doc_token_ids = np.array(token_ids, dtype=np.int32)

    query_ids = list(query_tokens)
    query_vectors = np.zeros((len(query_ids), query_len, dim), dtype=np.float16)
    query_mask = np.zeros((len(query_ids), query_len), dtype=np.bool_)
    for row, query_id in enumerate(query_ids):
        tokens = query_tokens[query_id][:query_len]
        for position, token in enumerate(tokens):
            query_vectors[row, position] = table[vocabulary[token]]
            query_mask[row, position] = True

    (directory / "doc_ids.json").write_text(json.dumps(doc_ids), encoding="utf-8")
    (directory / "query_ids.json").write_text(json.dumps(query_ids), encoding="utf-8")
    np.save(directory / "doc_offsets.npy", np.array(offsets, dtype=np.int64))
    np.save(directory / "doc_vectors.npy", table[doc_token_ids])
    np.save(directory / "doc_token_ids.npy", doc_token_ids)
    np.save(directory / "query_vectors.npy", query_vectors)
    np.save(directory / "query_mask.npy", query_mask)


def write_qrels(path: Path, triples: list[tuple[str, str, int]]) -> None:
    """Write BEIR-format qrels, sorted so the file is reproducible."""
    with atomic_write_text(path) as handle:
        handle.write("query-id\tcorpus-id\tscore\n")
        for query_id, doc_id, label in sorted(triples):
            handle.write(f"{query_id}\t{doc_id}\t{label}\n")


def write_query_split(path: Path, query_ids: list[str]) -> None:
    """Write a one-ID-per-line query split."""
    with atomic_write_text(path) as handle:
        for query_id in query_ids:
            handle.write(f"{query_id}\n")


def main(argv: list[str] | None = None) -> int:
    """Convert an extracted BEIR dataset into a stand-in embeddings corpus."""
    args = parse_args(argv)
    setup_logging(args.verbose)

    try:
        doc_tokens = read_jsonl_field(args.beir_dir / "corpus.jsonl", "text", args.max_doc_tokens)
        query_tokens = read_jsonl_field(args.beir_dir / "queries.jsonl", "text", args.query_len)
        test_qrels = read_qrels_tsv(args.beir_dir / "qrels" / "test.tsv")
        train_qrels = read_qrels_tsv(args.beir_dir / "qrels" / "train.tsv")
    except DemoCorpusError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1

    test_queries = sorted({query_id for query_id, _, _ in test_qrels})
    train_queries = sorted({query_id for query_id, _, _ in train_qrels})
    check_no_leakage(test_queries, train_queries)

    missing = sorted({query_id for query_id in test_queries if query_id not in query_tokens})
    if missing:
        print(
            f"FAILED: {len(missing)} test query/queries are judged but absent from "
            f"queries.jsonl, e.g. {missing[:5]}",
            file=sys.stderr,
        )
        return 1

    vocabulary = build_vocabulary(list(doc_tokens.values()) + list(query_tokens.values()))
    LOGGER.info("building %d word vectors of dimension %d", len(vocabulary), args.dim)
    table = word_vectors(vocabulary, args.dim, args.seed)

    embeddings_dir = args.out_root / "embeddings" / args.dataset
    data_dir = args.out_root / "data" / args.dataset
    write_embeddings(embeddings_dir, doc_tokens, query_tokens, vocabulary, table, args.query_len)
    write_qrels(data_dir / "qrels" / "test.tsv", test_qrels)
    write_query_split(data_dir / "splits" / "test_queries.txt", test_queries)
    write_query_split(data_dir / "splits" / "train_queries.txt", train_queries)

    total_vectors = sum(len(tokens) for tokens in doc_tokens.values())
    LOGGER.info(
        "wrote %s and %s: %d docs, %d stored vectors (%.1f per doc), %d word types, "
        "%d queries (%d test, %d train)",
        embeddings_dir,
        data_dir,
        len(doc_tokens),
        total_vectors,
        total_vectors / len(doc_tokens),
        len(vocabulary),
        len(query_tokens),
        len(test_queries),
        len(train_queries),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
