"""scripts/check_embeddings.py and the embeddings loader's format checks."""

import json
from pathlib import Path

import numpy as np
import pytest

from evalkit.embeddings import EmbeddingsError, load_embeddings
from scripts import check_embeddings
from tests.fixtures import synthetic

EMBEDDINGS_DIR = Path("embeddings") / synthetic.DATASET


def test_a_valid_directory_passes(synthetic_dataset: Path, capsys) -> None:
    assert check_embeddings.main(["--dir", str(EMBEDDINGS_DIR)]) == 0
    output = capsys.readouterr().out
    assert "OK: embeddings match the documented format." in output
    assert "documents:       6" in output


def test_it_can_take_a_config_instead_of_a_directory(synthetic_dataset: Path) -> None:
    assert check_embeddings.main(["--config", str(synthetic_dataset)]) == 0


def test_non_unit_vectors_are_reported(synthetic_dataset: Path, capsys) -> None:
    vectors = np.load(EMBEDDINGS_DIR / "doc_vectors.npy")
    vectors[0] *= 3.0
    np.save(EMBEDDINGS_DIR / "doc_vectors.npy", vectors)

    assert check_embeddings.main(["--dir", str(EMBEDDINGS_DIR)]) == 1
    assert "not unit-norm" in capsys.readouterr().err


def test_wrong_dtype_is_reported(synthetic_dataset: Path, capsys) -> None:
    vectors = np.load(EMBEDDINGS_DIR / "doc_vectors.npy")
    np.save(EMBEDDINGS_DIR / "doc_vectors.npy", vectors.astype(np.float32))

    assert check_embeddings.main(["--dir", str(EMBEDDINGS_DIR)]) == 1
    assert "expected dtype float16" in capsys.readouterr().err


def test_a_missing_file_is_reported(synthetic_dataset: Path, capsys) -> None:
    (EMBEDDINGS_DIR / "doc_token_ids.npy").unlink()

    assert check_embeddings.main(["--dir", str(EMBEDDINGS_DIR)]) == 1
    assert "is missing: doc_token_ids.npy" in capsys.readouterr().err


def test_duplicate_document_ids_are_rejected(synthetic_dataset: Path) -> None:
    path = EMBEDDINGS_DIR / "doc_ids.json"
    path.write_text(json.dumps(["d1", "d1", "d3", "d4", "d5", "d6"]))

    with pytest.raises(EmbeddingsError, match="duplicate document ID"):
        load_embeddings(EMBEDDINGS_DIR)


def test_non_monotonic_offsets_are_rejected(synthetic_dataset: Path) -> None:
    offsets = np.load(EMBEDDINGS_DIR / "doc_offsets.npy")
    offsets[2], offsets[3] = offsets[3], offsets[2]
    np.save(EMBEDDINGS_DIR / "doc_offsets.npy", offsets)

    with pytest.raises(EmbeddingsError, match="not monotonically non-decreasing"):
        load_embeddings(EMBEDDINGS_DIR)


def test_offsets_that_disagree_with_the_vector_count_are_rejected(
    synthetic_dataset: Path,
) -> None:
    offsets = np.load(EMBEDDINGS_DIR / "doc_offsets.npy")
    offsets[-1] += 5
    np.save(EMBEDDINGS_DIR / "doc_offsets.npy", offsets)

    with pytest.raises(EmbeddingsError, match="does not match"):
        load_embeddings(EMBEDDINGS_DIR)


def test_a_query_with_no_used_positions_is_reported(synthetic_dataset: Path, capsys) -> None:
    mask = np.load(EMBEDDINGS_DIR / "query_mask.npy")
    mask[1, :] = False
    np.save(EMBEDDINGS_DIR / "query_mask.npy", mask)

    assert check_embeddings.main(["--dir", str(EMBEDDINGS_DIR)]) == 1
    assert "no used positions" in capsys.readouterr().err
