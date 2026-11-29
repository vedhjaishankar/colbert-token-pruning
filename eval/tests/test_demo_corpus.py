"""The stand-in corpus generator: format, determinism and input validation.

The generator is validation tooling, not part of the pipeline, but the
pipeline is only as trustworthy as the corpus it is validated on, so the
output format and the determinism claim are tested like anything else. A
five-document BEIR directory is written by hand here; nothing is downloaded.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from evalkit.datasets import LeakageError
from evalkit.embeddings import load_embeddings
from scripts import make_demo_corpus

# Word overlap is what the stand-in model scores, so the documents differ only
# in which of these words they contain.
CORPUS = {
    "c1": ("Alpha study", "alpha beta gamma"),
    "c2": ("Beta study", "beta gamma delta"),
    "c3": ("Gamma study", "gamma delta epsilon"),
    "c4": ("Delta study", "delta epsilon zeta"),
    "c5": ("Epsilon study", "epsilon zeta eta"),
}
QUERIES = {"q1": "alpha beta", "q2": "delta epsilon", "q3": "zeta eta", "q4": "gamma"}
TEST_QRELS = [("q1", "c1", 1), ("q2", "c3", 1)]
TRAIN_QRELS = [("q3", "c5", 1), ("q4", "c2", 1)]


def write_beir_dir(
    root: Path,
    test_qrels: list[tuple[str, str, int]] = TEST_QRELS,
    train_qrels: list[tuple[str, str, int]] = TRAIN_QRELS,
) -> Path:
    """Write a tiny extracted-BEIR directory and return its path."""
    beir_dir = root / "beir" / "mini"
    (beir_dir / "qrels").mkdir(parents=True, exist_ok=True)

    corpus_lines = [
        json.dumps({"_id": doc_id, "title": title, "text": text})
        for doc_id, (title, text) in CORPUS.items()
    ]
    (beir_dir / "corpus.jsonl").write_text("\n".join(corpus_lines) + "\n", encoding="utf-8")

    query_lines = [
        json.dumps({"_id": query_id, "text": text}) for query_id, text in QUERIES.items()
    ]
    (beir_dir / "queries.jsonl").write_text("\n".join(query_lines) + "\n", encoding="utf-8")

    for name, triples in (("test", test_qrels), ("train", train_qrels)):
        lines = ["query-id\tcorpus-id\tscore"]
        lines += [f"{q}\t{d}\t{label}" for q, d, label in triples]
        (beir_dir / "qrels" / f"{name}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return beir_dir


def generate(root: Path, beir_dir: Path, **overrides: object) -> int:
    """Run the generator into `root`, returning its exit code."""
    argv = [
        "--beir-dir",
        str(beir_dir),
        "--dataset",
        "mini",
        "--out-root",
        str(root),
        "--dim",
        str(overrides.get("dim", 16)),
        "--query-len",
        str(overrides.get("query_len", 4)),
    ]
    return make_demo_corpus.main(argv)


def test_output_loads_as_a_valid_embeddings_directory(tmp_path: Path) -> None:
    beir_dir = write_beir_dir(tmp_path)
    assert generate(tmp_path, beir_dir) == 0

    embeddings = load_embeddings(tmp_path / "embeddings" / "mini")
    assert embeddings.n_docs == 5
    assert embeddings.dim == 16
    # Each document is a 2-word title plus a 3-word body.
    assert list(embeddings.doc_token_counts()) == [5] * 5
    assert embeddings.doc_vectors.dtype == np.float16
    assert embeddings.doc_token_ids.dtype == np.int32


def test_vectors_are_unit_norm_and_shared_by_equal_words(tmp_path: Path) -> None:
    """The same word always gets the same vector; different words are distinct.

    This is the property that turns MaxSim into a word-overlap match, so it is
    what makes the stand-in corpus a meaningful test of the pipeline.
    """
    beir_dir = write_beir_dir(tmp_path)
    generate(tmp_path, beir_dir)
    embeddings = load_embeddings(tmp_path / "embeddings" / "mini")

    vectors = np.asarray(embeddings.doc_vectors, dtype=np.float32)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-2)

    # "gamma" is the last body word of c1 and the first of c3.
    c1_gamma = vectors[embeddings.doc_offsets[0] + 4]
    c3_gamma = vectors[embeddings.doc_offsets[2] + 2]
    assert np.array_equal(c1_gamma, c3_gamma)
    assert (
        embeddings.doc_token_ids[embeddings.doc_offsets[0] + 4]
        == (embeddings.doc_token_ids[embeddings.doc_offsets[2] + 2])
    )

    c1_alpha = vectors[embeddings.doc_offsets[0] + 2]
    assert not np.array_equal(c1_alpha, c1_gamma)


def test_rerunning_rewrites_byte_identical_files(tmp_path: Path) -> None:
    beir_dir = write_beir_dir(tmp_path)
    generate(tmp_path, beir_dir)
    paths = sorted((tmp_path / "embeddings" / "mini").iterdir())
    first = [path.read_bytes() for path in paths]

    generate(tmp_path, beir_dir)
    assert [path.read_bytes() for path in paths] == first


def test_a_word_keeps_its_vector_when_the_corpus_around_it_changes(tmp_path: Path) -> None:
    """Seeding from the word itself, not its position, is what makes this hold."""
    beir_dir = write_beir_dir(tmp_path)
    generate(tmp_path, beir_dir)
    original = np.load(tmp_path / "embeddings" / "mini" / "doc_vectors.npy")
    alpha_vector = original[2].copy()  # c1's first body word

    extra = dict(CORPUS)
    lines = [
        json.dumps({"_id": doc_id, "title": title, "text": text})
        for doc_id, (title, text) in {**extra, "c6": ("Aardvark study", "aardvark")}.items()
    ]
    (beir_dir / "corpus.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    generate(tmp_path, beir_dir)

    regenerated = np.load(tmp_path / "embeddings" / "mini" / "doc_vectors.npy")
    assert np.array_equal(regenerated[2], alpha_vector)


def test_splits_come_from_the_qrels_and_do_not_overlap(tmp_path: Path) -> None:
    beir_dir = write_beir_dir(tmp_path)
    generate(tmp_path, beir_dir)

    splits = tmp_path / "data" / "mini" / "splits"
    assert splits.joinpath("test_queries.txt").read_text() == "q1\nq2\n"
    assert splits.joinpath("train_queries.txt").read_text() == "q3\nq4\n"


def test_qrels_are_re_emitted_sorted_with_the_beir_header(tmp_path: Path) -> None:
    beir_dir = write_beir_dir(tmp_path, test_qrels=[("q2", "c3", 1), ("q1", "c1", 1)])
    generate(tmp_path, beir_dir)

    qrels = (tmp_path / "data" / "mini" / "qrels" / "test.tsv").read_text()
    assert qrels == "query-id\tcorpus-id\tscore\nq1\tc1\t1\nq2\tc3\t1\n"


def test_a_query_in_both_splits_is_rejected(tmp_path: Path) -> None:
    beir_dir = write_beir_dir(tmp_path, train_qrels=[("q1", "c5", 1)])
    with pytest.raises(LeakageError, match="both the test and training splits"):
        generate(tmp_path, beir_dir)


def test_a_judged_query_missing_from_queries_jsonl_fails(tmp_path: Path, capsys) -> None:
    beir_dir = write_beir_dir(tmp_path, test_qrels=[("q9", "c1", 1)])
    assert generate(tmp_path, beir_dir) == 1
    assert "judged but absent from queries.jsonl" in capsys.readouterr().err


def test_a_document_with_no_word_characters_fails(tmp_path: Path, capsys) -> None:
    beir_dir = write_beir_dir(tmp_path)
    lines = (beir_dir / "corpus.jsonl").read_text().splitlines()
    lines.append(json.dumps({"_id": "c9", "title": "", "text": "--- ???"}))
    (beir_dir / "corpus.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert generate(tmp_path, beir_dir) == 1
    assert "has no word characters" in capsys.readouterr().err


def test_a_duplicate_document_id_fails(tmp_path: Path, capsys) -> None:
    beir_dir = write_beir_dir(tmp_path)
    lines = (beir_dir / "corpus.jsonl").read_text().splitlines()
    lines.append(json.dumps({"_id": "c1", "title": "Repeat", "text": "alpha"}))
    (beir_dir / "corpus.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert generate(tmp_path, beir_dir) == 1
    assert "duplicate _id 'c1'" in capsys.readouterr().err


def test_a_missing_beir_directory_fails_with_the_path(tmp_path: Path, capsys) -> None:
    assert generate(tmp_path, tmp_path / "absent") == 1
    assert "BEIR file not found" in capsys.readouterr().err


def test_queries_are_truncated_and_padded_to_the_configured_width(tmp_path: Path) -> None:
    """q1 uses 2 of 4 positions; the unused ones are masked off."""
    beir_dir = write_beir_dir(tmp_path)
    generate(tmp_path, beir_dir)
    embeddings = load_embeddings(tmp_path / "embeddings" / "mini")

    mask = np.asarray(embeddings.query_mask)
    assert mask.shape == (4, 4)
    row = embeddings.query_index["q1"]
    assert list(mask[row]) == [True, True, False, False]
