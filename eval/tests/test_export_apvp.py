"""adapters/export_apvp.py, against a tiny fake apvp_project cache."""

import json
from pathlib import Path

import numpy as np
import pytest

from adapters import export_apvp
from evalkit.embeddings import load_embeddings
from scripts import check_embeddings

DIM = 4
QUERY_LEN = 3
# Two documents of 2 and 3 tokens; every vector a basis vector so norms are exact.
DOC_VECTORS = np.eye(DIM, dtype=np.float16)[[0, 1, 2, 3, 0]]
DOC_TOKEN_IDS = np.array([101, 2, 101, 2, 7592], dtype=np.int64)
DOC_OFFSETS = np.array([0, 2, 5], dtype=np.int64)
QUERY_VECTORS = np.stack([np.eye(DIM, dtype=np.float16)[:QUERY_LEN]] * 2)
DOC_IDS = ["MED-10", "MED-2"]
QUERY_IDS = ["PLAIN-1", "PLAIN-10"]


def write_fake_cache(cache_dir: Path, key: str = "0123456789abcdef") -> None:
    """Write files in the layout apvp_project's encode.py and patched run.py produce."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_dir / f"docs_{key}.npz", embs=DOC_VECTORS, ids=DOC_TOKEN_IDS, offsets=DOC_OFFSETS
    )
    np.save(cache_dir / f"queries_{key}.npy", QUERY_VECTORS)
    (cache_dir / "doc_ids.json").write_text(json.dumps(DOC_IDS))
    (cache_dir / "query_ids.json").write_text(json.dumps(QUERY_IDS))


def test_export_writes_the_documented_format(tmp_path: Path) -> None:
    write_fake_cache(tmp_path / "cache")
    out = tmp_path / "embeddings"

    assert export_apvp.main(["--cache-dir", str(tmp_path / "cache"), "--out", str(out)]) == 0

    embeddings = load_embeddings(out)
    assert embeddings.doc_ids == DOC_IDS
    assert embeddings.query_ids == QUERY_IDS
    assert embeddings.doc_vectors.dtype == np.float16
    assert embeddings.doc_offsets.tolist() == [0, 2, 5]
    assert np.load(out / "doc_offsets.npy").dtype == np.int64
    assert embeddings.doc_token_ids.dtype == np.int32
    assert embeddings.doc_token_ids.tolist() == DOC_TOKEN_IDS.tolist()
    np.testing.assert_array_equal(embeddings.doc_vectors, DOC_VECTORS)
    np.testing.assert_array_equal(embeddings.query_vectors, QUERY_VECTORS)
    assert embeddings.query_mask.shape == (2, QUERY_LEN)
    assert embeddings.query_mask.all()


def test_exported_directory_passes_check_embeddings(tmp_path: Path) -> None:
    write_fake_cache(tmp_path / "cache")
    out = tmp_path / "embeddings"
    export_apvp.export(tmp_path / "cache", out)

    assert check_embeddings.main(["--dir", str(out)]) == 0


def test_document_positions_are_not_reordered(tmp_path: Path) -> None:
    # A keep-file position from apvp_project must index the same vector here.
    write_fake_cache(tmp_path / "cache")
    out = tmp_path / "embeddings"
    export_apvp.export(tmp_path / "cache", out)

    embeddings = load_embeddings(out)
    second_doc = embeddings.doc_index["MED-2"]
    start = int(embeddings.doc_offsets[second_doc])
    np.testing.assert_array_equal(embeddings.doc_vectors[start + 2], np.eye(DIM)[0])


def test_missing_id_list_names_the_patch(tmp_path: Path, capsys) -> None:
    write_fake_cache(tmp_path / "cache")
    (tmp_path / "cache" / "query_ids.json").unlink()

    assert export_apvp.main(["--cache-dir", str(tmp_path / "cache"), "--out", "x"]) == 1
    error = capsys.readouterr().err
    assert "query_ids.json" in error
    assert "pruning/apvp/run.py" in error


def test_doc_count_mismatch_is_rejected(tmp_path: Path) -> None:
    write_fake_cache(tmp_path / "cache")
    (tmp_path / "cache" / "doc_ids.json").write_text(json.dumps(["MED-10", "MED-2", "MED-3"]))

    with pytest.raises(export_apvp.AdapterError, match="different runs"):
        export_apvp.export(tmp_path / "cache", tmp_path / "embeddings")


def test_query_count_mismatch_is_rejected(tmp_path: Path) -> None:
    write_fake_cache(tmp_path / "cache")
    (tmp_path / "cache" / "query_ids.json").write_text(json.dumps(["PLAIN-1"]))

    with pytest.raises(export_apvp.AdapterError, match="2 queries but query_ids.json lists 1"):
        export_apvp.export(tmp_path / "cache", tmp_path / "embeddings")


def test_several_caches_need_an_explicit_choice(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    write_fake_cache(cache, key="aaaaaaaaaaaaaaaa")
    write_fake_cache(cache, key="bbbbbbbbbbbbbbbb")

    with pytest.raises(export_apvp.AdapterError, match="choose one with --docs-cache"):
        export_apvp.export(cache, tmp_path / "embeddings")

    export_apvp.export(
        cache,
        tmp_path / "embeddings",
        docs_cache=cache / "docs_bbbbbbbbbbbbbbbb.npz",
        queries_cache=cache / "queries_bbbbbbbbbbbbbbbb.npy",
    )
    assert load_embeddings(tmp_path / "embeddings").n_docs == 2


def test_a_cache_missing_a_key_is_rejected(tmp_path: Path) -> None:
    write_fake_cache(tmp_path / "cache")
    path = next((tmp_path / "cache").glob("docs_*.npz"))
    np.savez(path, embs=DOC_VECTORS, offsets=DOC_OFFSETS)

    with pytest.raises(export_apvp.AdapterError, match=r"missing key\(s\) \['ids'\]"):
        export_apvp.export(tmp_path / "cache", tmp_path / "embeddings")
