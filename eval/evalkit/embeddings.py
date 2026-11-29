"""Reading the shared, pre-computed ColBERT embeddings.

Document vectors are memory-mapped and only ever cast to float32 one block at
a time, so a corpus far larger than RAM still scores on a small laptop.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger(__name__)

DOC_IDS_FILE = "doc_ids.json"
DOC_OFFSETS_FILE = "doc_offsets.npy"
DOC_VECTORS_FILE = "doc_vectors.npy"
DOC_TOKEN_IDS_FILE = "doc_token_ids.npy"
QUERY_IDS_FILE = "query_ids.json"
QUERY_VECTORS_FILE = "query_vectors.npy"
QUERY_MASK_FILE = "query_mask.npy"

REQUIRED_FILES = (
    DOC_IDS_FILE,
    DOC_OFFSETS_FILE,
    DOC_VECTORS_FILE,
    DOC_TOKEN_IDS_FILE,
    QUERY_IDS_FILE,
    QUERY_VECTORS_FILE,
    QUERY_MASK_FILE,
)


class EmbeddingsError(Exception):
    """Raised when an embeddings directory is missing or malformed."""


@dataclass(frozen=True)
class Embeddings:
    """A loaded embeddings directory.

    `doc_vectors` and `query_vectors` are memory-mapped float16 arrays; callers
    slice them and cast the slice to float32. Document `i` owns rows
    `doc_offsets[i] : doc_offsets[i + 1]` of `doc_vectors`.
    """

    directory: Path
    doc_ids: list[str]
    doc_offsets: np.ndarray
    doc_vectors: np.ndarray
    doc_token_ids: np.ndarray
    query_ids: list[str]
    query_vectors: np.ndarray
    query_mask: np.ndarray
    doc_index: dict[str, int]
    query_index: dict[str, int]

    @property
    def n_docs(self) -> int:
        """Number of documents in storage order."""
        return len(self.doc_ids)

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        return int(self.doc_vectors.shape[1])

    def doc_token_count(self, doc_index: int) -> int:
        """Number of stored token vectors for the document at `doc_index`."""
        return int(self.doc_offsets[doc_index + 1] - self.doc_offsets[doc_index])

    def doc_token_counts(self) -> np.ndarray:
        """Stored token count for every document, in storage order."""
        return np.diff(self.doc_offsets).astype(np.int64)

    def doc_token_ids_for(self, doc_index: int) -> np.ndarray:
        """Tokenizer IDs of the stored vectors for one document."""
        start = int(self.doc_offsets[doc_index])
        end = int(self.doc_offsets[doc_index + 1])
        return self.doc_token_ids[start:end]


def _load_id_list(path: Path, what: str) -> list[str]:
    """Load a JSON list of string IDs, rejecting duplicates and wrong types."""
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise EmbeddingsError(f"missing {what} file: {path}") from None
    except json.JSONDecodeError as error:
        raise EmbeddingsError(f"{path} is not valid JSON: {error}") from None
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise EmbeddingsError(f"{path} must be a JSON list of strings")
    duplicates = len(values) - len(set(values))
    if duplicates:
        raise EmbeddingsError(f"{path} contains {duplicates} duplicate {what}")
    return values


def load_embeddings(directory: Path | str) -> Embeddings:
    """Memory-map an embeddings directory and check its internal consistency.

    Validates presence, shapes and offset monotonicity. It deliberately does
    *not* check unit norms, which costs a full pass over the vectors;
    `scripts/check_embeddings.py` does that.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise EmbeddingsError(f"embeddings directory not found: {directory}")
    missing = [name for name in REQUIRED_FILES if not (directory / name).is_file()]
    if missing:
        raise EmbeddingsError(f"embeddings directory {directory} is missing: {', '.join(missing)}")

    doc_ids = _load_id_list(directory / DOC_IDS_FILE, "document ID")
    query_ids = _load_id_list(directory / QUERY_IDS_FILE, "query ID")

    doc_offsets = np.load(directory / DOC_OFFSETS_FILE)
    doc_vectors = np.load(directory / DOC_VECTORS_FILE, mmap_mode="r")
    doc_token_ids = np.load(directory / DOC_TOKEN_IDS_FILE)
    query_vectors = np.load(directory / QUERY_VECTORS_FILE, mmap_mode="r")
    query_mask = np.load(directory / QUERY_MASK_FILE)

    if doc_offsets.ndim != 1 or doc_offsets.shape[0] != len(doc_ids) + 1:
        raise EmbeddingsError(
            f"{DOC_OFFSETS_FILE} must have length n_docs + 1 = {len(doc_ids) + 1}, "
            f"got shape {doc_offsets.shape}"
        )
    if np.any(np.diff(doc_offsets) < 0):
        raise EmbeddingsError(f"{DOC_OFFSETS_FILE} is not monotonically non-decreasing")
    if doc_vectors.ndim != 2:
        raise EmbeddingsError(f"{DOC_VECTORS_FILE} must be 2-D, got shape {doc_vectors.shape}")
    if int(doc_offsets[-1]) != doc_vectors.shape[0]:
        raise EmbeddingsError(
            f"last offset {int(doc_offsets[-1])} does not match "
            f"{DOC_VECTORS_FILE} row count {doc_vectors.shape[0]}"
        )
    if doc_token_ids.shape != (doc_vectors.shape[0],):
        raise EmbeddingsError(
            f"{DOC_TOKEN_IDS_FILE} must have one entry per stored vector "
            f"({doc_vectors.shape[0]}), got shape {doc_token_ids.shape}"
        )
    if query_vectors.ndim != 3 or query_vectors.shape[0] != len(query_ids):
        raise EmbeddingsError(
            f"{QUERY_VECTORS_FILE} must have shape (n_queries, query_len, dim) with "
            f"n_queries = {len(query_ids)}, got shape {query_vectors.shape}"
        )
    if query_vectors.shape[2] != doc_vectors.shape[1]:
        raise EmbeddingsError(
            f"query dim {query_vectors.shape[2]} does not match doc dim {doc_vectors.shape[1]}"
        )
    if query_mask.shape != query_vectors.shape[:2]:
        raise EmbeddingsError(
            f"{QUERY_MASK_FILE} must have shape {query_vectors.shape[:2]}, got {query_mask.shape}"
        )
    if query_mask.dtype != np.bool_:
        raise EmbeddingsError(f"{QUERY_MASK_FILE} must be boolean, got dtype {query_mask.dtype}")

    LOGGER.info(
        "loaded embeddings from %s: %d docs, %d stored vectors, dim %d, %d queries",
        directory,
        len(doc_ids),
        doc_vectors.shape[0],
        doc_vectors.shape[1],
        len(query_ids),
    )
    return Embeddings(
        directory=directory,
        doc_ids=doc_ids,
        doc_offsets=doc_offsets.astype(np.int64),
        doc_vectors=doc_vectors,
        doc_token_ids=doc_token_ids,
        query_ids=query_ids,
        query_vectors=query_vectors,
        query_mask=query_mask,
        doc_index={doc_id: i for i, doc_id in enumerate(doc_ids)},
        query_index={query_id: i for i, query_id in enumerate(query_ids)},
    )
