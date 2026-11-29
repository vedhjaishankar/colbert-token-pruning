"""Convert apvp_project's embedding caches into this pipeline's embeddings format.

    python adapters/export_apvp.py --cache-dir <apvp cache dir> --out embeddings/nfcorpus

apvp_project (PyLate, lightonai/colbertv2.0) caches its encodings as
`docs_<key>.npz` (keys `embs`, `ids`, `offsets`) and `queries_<key>.npy`. The
caches carry no document or query IDs, so pruning/apvp/run.py also writes
`doc_ids.json` and `query_ids.json` into the same directory to give their row
order. This script pairs the two and writes the seven files described in the
top-level README ("File formats").

Every query position is marked as used in `query_mask.npy`: apvp_project
scores with all 32 query tokens, [MASK] padding included, so the same mask
keeps both pipelines scoring the same thing.

Document positions are not reordered or filtered, so a keep-file position
written by apvp_project indexes the same vector here.
"""

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# Allow running the script directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evalkit import embeddings as layout  # noqa: E402
from evalkit.io_utils import read_json, write_json  # noqa: E402
from evalkit.logging_utils import setup_logging  # noqa: E402

LOGGER = logging.getLogger(__name__)

DOC_CACHE_PATTERN = "docs_*.npz"
QUERY_CACHE_PATTERN = "queries_*.npy"
APVP_DOC_IDS_FILE = "doc_ids.json"
APVP_QUERY_IDS_FILE = "query_ids.json"
NPZ_KEYS = ("embs", "ids", "offsets")
INT32_MAX = np.iinfo(np.int32).max


class AdapterError(Exception):
    """Raised when the apvp cache directory is incomplete or inconsistent."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the adapter command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", required=True, type=Path, help="apvp_project's --cache-dir")
    parser.add_argument("--out", required=True, type=Path, help="embeddings directory to write")
    parser.add_argument(
        "--docs-cache",
        type=Path,
        help="document cache to use when the cache dir holds more than one docs_*.npz",
    )
    parser.add_argument(
        "--queries-cache",
        type=Path,
        help="query cache to use when the cache dir holds more than one queries_*.npy",
    )
    parser.add_argument("--verbose", action="store_true", help="log debug detail")
    return parser.parse_args(argv)


def find_cache_file(cache_dir: Path, pattern: str, explicit: Path | None) -> Path:
    """Return the explicit cache file, or the only file in `cache_dir` matching `pattern`.

    apvp_project names caches by a hash of the model and the input texts, so
    a directory reused across corpora can hold several. Picking one by date
    could silently pair IDs with the wrong rows, so more than one is an error.
    """
    if explicit is not None:
        if not explicit.is_file():
            raise AdapterError(f"cache file not found: {explicit}")
        return explicit
    matches = sorted(cache_dir.glob(pattern))
    if not matches:
        raise AdapterError(f"no {pattern} in {cache_dir}")
    if len(matches) > 1:
        names = ", ".join(path.name for path in matches)
        raise AdapterError(
            f"{cache_dir} holds {len(matches)} files matching {pattern} ({names}); "
            "choose one with --docs-cache / --queries-cache"
        )
    return matches[0]


def load_id_list(path: Path) -> list[str]:
    """Load one of the ID lists the patched apvp run.py writes."""
    if not path.is_file():
        raise AdapterError(
            f"missing {path}; rerun pruning/apvp/run.py with this --cache-dir "
            "so it saves the row order of its caches"
        )
    values = read_json(path)
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise AdapterError(f"{path} must be a JSON list of strings")
    return values


def load_doc_cache(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (embs, ids, offsets) from an apvp document cache."""
    with np.load(path) as archive:
        missing = [key for key in NPZ_KEYS if key not in archive.files]
        if missing:
            raise AdapterError(f"{path} is missing key(s) {missing}; expected {list(NPZ_KEYS)}")
        return archive["embs"], archive["ids"], archive["offsets"]


def check_doc_cache(
    embs: np.ndarray, token_ids: np.ndarray, offsets: np.ndarray, n_doc_ids: int, source: Path
) -> None:
    """Check that the document cache is internally consistent and matches the ID list."""
    if embs.ndim != 2:
        raise AdapterError(f"{source}: embs must be 2-D, got shape {embs.shape}")
    if offsets.ndim != 1 or offsets.shape[0] != n_doc_ids + 1:
        raise AdapterError(
            f"{source}: offsets has shape {offsets.shape} but {APVP_DOC_IDS_FILE} lists "
            f"{n_doc_ids} documents (expected {n_doc_ids + 1} offsets); the ID list and "
            "the cache come from different runs"
        )
    if offsets[0] != 0 or int(offsets[-1]) != embs.shape[0]:
        raise AdapterError(
            f"{source}: offsets must run from 0 to {embs.shape[0]}, "
            f"got {int(offsets[0])}..{int(offsets[-1])}"
        )
    if np.any(np.diff(offsets) < 0):
        raise AdapterError(f"{source}: offsets are not non-decreasing")
    if token_ids.shape != (embs.shape[0],):
        raise AdapterError(
            f"{source}: ids has shape {token_ids.shape}, expected ({embs.shape[0]},)"
        )
    if token_ids.size and (token_ids.min() < 0 or token_ids.max() > INT32_MAX):
        raise AdapterError(f"{source}: token ids fall outside the int32 range")


def check_query_cache(queries: np.ndarray, n_query_ids: int, dim: int, source: Path) -> None:
    """Check that the query cache matches the ID list and the document dimension."""
    if queries.ndim != 3:
        raise AdapterError(
            f"{source}: expected shape (n_queries, query_len, dim), got {queries.shape}"
        )
    if queries.shape[0] != n_query_ids:
        raise AdapterError(
            f"{source} has {queries.shape[0]} queries but {APVP_QUERY_IDS_FILE} lists "
            f"{n_query_ids}; the ID list and the cache come from different runs"
        )
    if queries.shape[2] != dim:
        raise AdapterError(f"{source}: query dim {queries.shape[2]} != document dim {dim}")


def save_array_atomic(path: Path, array: np.ndarray) -> None:
    """np.save via a temp file in the same directory, renamed on success."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, array)
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def export(
    cache_dir: Path,
    out_dir: Path,
    docs_cache: Path | None = None,
    queries_cache: Path | None = None,
) -> None:
    """Write the seven embeddings files into `out_dir` from an apvp cache directory.

    Raises AdapterError, naming the file, if anything is missing or the ID
    lists do not match the caches.
    """
    doc_ids = load_id_list(cache_dir / APVP_DOC_IDS_FILE)
    query_ids = load_id_list(cache_dir / APVP_QUERY_IDS_FILE)
    doc_path = find_cache_file(cache_dir, DOC_CACHE_PATTERN, docs_cache)
    query_path = find_cache_file(cache_dir, QUERY_CACHE_PATTERN, queries_cache)
    LOGGER.info("reading %s and %s", doc_path, query_path)

    embs, token_ids, offsets = load_doc_cache(doc_path)
    check_doc_cache(embs, token_ids, offsets, len(doc_ids), doc_path)
    queries = np.load(query_path)
    check_query_cache(queries, len(query_ids), embs.shape[1], query_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_array_atomic(out_dir / layout.DOC_VECTORS_FILE, embs.astype(np.float16, copy=False))
    save_array_atomic(out_dir / layout.DOC_OFFSETS_FILE, offsets.astype(np.int64))
    save_array_atomic(out_dir / layout.DOC_TOKEN_IDS_FILE, token_ids.astype(np.int32))
    save_array_atomic(out_dir / layout.QUERY_VECTORS_FILE, queries.astype(np.float16, copy=False))
    save_array_atomic(out_dir / layout.QUERY_MASK_FILE, np.ones(queries.shape[:2], dtype=bool))
    write_json(out_dir / layout.DOC_IDS_FILE, doc_ids)
    write_json(out_dir / layout.QUERY_IDS_FILE, query_ids)

    LOGGER.info(
        "wrote %s: %d docs, %d vectors, dim %d, %d queries x %d positions (all used)",
        out_dir,
        len(doc_ids),
        embs.shape[0],
        embs.shape[1],
        queries.shape[0],
        queries.shape[1],
    )


def main(argv: list[str] | None = None) -> int:
    """Run the export, printing a one-line failure on bad input."""
    args = parse_args(argv)
    setup_logging(args.verbose)
    try:
        export(args.cache_dir, args.out, args.docs_cache, args.queries_cache)
    except AdapterError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
