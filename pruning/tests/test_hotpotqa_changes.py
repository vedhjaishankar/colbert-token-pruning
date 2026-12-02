"""Tests for the HotpotQA-subset changes: packed MaxSim scorer, voronoi reuse in APVP, subset builder."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import apvp.evaluate as ev
from apvp import run as runmod
from apvp.data import make_synthetic

REPO = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- scorer
def _naive_scores(Q, docs):
    return np.array([[float((q @ d.T).max(axis=1).sum()) for d in docs] for q in Q], dtype=np.float64)


def _random_docs(seed, n=37, dim=16):
    rng = np.random.default_rng(seed)
    lens = rng.integers(1, 40, size=n)
    lens[5] = 120  # one long document: the old scorer padded every document to this
    docs = [rng.standard_normal((m, dim)).astype(np.float32) for m in lens]
    Q = rng.standard_normal((9, 7, dim)).astype(np.float32)
    return Q, docs


@pytest.mark.parametrize("chunk", [1, 4, 256])
def test_packed_scorer_matches_naive_torch_cpu(chunk):
    if ev.torch is None:
        pytest.skip("torch not installed")
    Q, docs = _random_docs(0)
    got = ev.MaxSimScorer(docs, device="cpu", doc_chunk=chunk).score(Q, q_batch=4)
    np.testing.assert_allclose(got, _naive_scores(Q, docs), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("chunk", [1, 5, 256])
def test_packed_scorer_matches_naive_numpy(monkeypatch, chunk):
    monkeypatch.setattr(ev, "torch", None)
    Q, docs = _random_docs(1)
    got = ev.MaxSimScorer(docs, doc_chunk=chunk).score(Q, q_batch=3)
    np.testing.assert_allclose(got, _naive_scores(Q, docs), rtol=1e-5, atol=1e-4)


def test_packed_scorer_does_not_pad_to_longest():
    if ev.torch is None:
        pytest.skip("torch not installed")
    Q, docs = _random_docs(2)
    s = ev.MaxSimScorer(docs, device="cpu")
    assert s.D.shape[0] == sum(len(d) for d in docs) + 1  # flat tokens + one zero pad row


# --------------------------------------------------------------------------- voronoi reuse
def _run_synthetic(out: Path, extra):
    runmod._G.clear()
    runmod.main(["--synthetic", "--out", str(out), "--cache-dir", str(out / "cache"),
                 "--keep-ratios", "0.1", "0.25", "0.5", "--methods", "voronoi", "apvp",
                 "--eps", "0.1", "--n-dirs", "300", "--n-jobs", "1",
                 "--train-eval-sample", "0", "--device", "cpu", *extra])
    keeps = out / "keeps" / "synthetic"
    return {p.relative_to(keeps).as_posix(): p.read_text() for p in sorted(keeps.rglob("*.jsonl"))}


def test_apvp_reuses_voronoi_without_changing_keep_files(tmp_path):
    reused = _run_synthetic(tmp_path / "reuse", [])
    full = _run_synthetic(tmp_path / "full", ["--no-reuse-voronoi"])
    assert reused.keys() == full.keys() and any(k.startswith("apvp/") for k in reused)
    assert reused == full
    # sanity: the synthetic data has documents both with and without evidence
    ds = make_synthetic(seed=0)
    from apvp.data import relevant_train_queries

    ev_docs = relevant_train_queries(ds)
    assert 0 < len(ev_docs) < len(ds.doc_ids)


# --------------------------------------------------------------------------- subset builder
def _load_builder():
    spec = importlib.util.spec_from_file_location("build_subset", REPO / "scripts" / "build_hotpotqa_subset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_beir(path: Path, seed=0):
    ds = make_synthetic(n_docs=400, n_queries=320, seed=seed)
    path.mkdir(parents=True)
    with (path / "corpus.jsonl").open("w") as f:
        for d, t in zip(ds.doc_ids, ds.doc_texts):
            f.write(json.dumps({"_id": d, "title": "", "text": t}) + "\n")
    with (path / "queries.jsonl").open("w") as f:
        for q, t in ds.queries.items():
            f.write(json.dumps({"_id": q, "text": t}) + "\n")
    (path / "qrels").mkdir()
    for split, qr in ds.qrels.items():
        with (path / "qrels" / f"{split}.tsv").open("w", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["query-id", "corpus-id", "score"])
            for q, docs in qr.items():
                for d, r in docs.items():
                    w.writerow([q, d, r])
    return ds


def _train_map(path: Path):
    b = _load_builder()
    out = {}
    for q, docs in b.read_qrels(path / "qrels" / "train.tsv").items():
        for d in b.relevant(docs):
            out.setdefault(d, set()).add(q)
    return out


def test_builder_subset_is_nested_stratified_and_keeps_evidence(tmp_path):
    src = tmp_path / "full"
    _write_beir(src)
    b = _load_builder()
    small, big = tmp_path / "small", tmp_path / "big"
    tol = ["--ev-tol", "25"]  # tiny synthetic corpus: sampling noise, not the rule, sets the bar
    assert b.main([str(src), str(small), "--n-test", "20", "--n-dev", "10", "--n-docs", "150", *tol]) == 0
    assert b.main([str(src), str(big), "--n-test", "20", "--n-dev", "10", "--n-docs", "250", *tol]) == 0

    docs_small = set((small / "ids" / "docs.txt").read_text().split())
    docs_big = set((big / "ids" / "docs.txt").read_text().split())
    assert len(docs_small) == 150 and len(docs_big) == 250
    assert docs_small < docs_big  # nested
    assert (small / "ids" / "test.txt").read_text() == (big / "ids" / "test.txt").read_text()

    full_train, sub_train = _train_map(src), _train_map(big)
    for d in docs_big:
        assert sub_train.get(d, set()) == full_train.get(d, set())

    full_qrels = b.read_qrels(src / "qrels" / "test.tsv")
    for q in (big / "ids" / "test.txt").read_text().split():
        assert set(b.relevant(full_qrels[q])) <= docs_big

    m = json.loads((big / "manifest.json").read_text())
    assert m["sizes"]["test"] == 20 and m["sizes"]["dev"] == 10 and m["sizes"]["docs"] == 250
    for rep in m["strata"].values():
        assert sum(v["sampled"] for v in rep.values()) in (20, 10)
        assert all(abs(v["sampled"] - v["exact_share"]) < 1 for v in rep.values())
    corpus_ids = [json.loads(l)["_id"] for l in (big / "corpus.jsonl").read_text().splitlines()]
    assert set(corpus_ids) == docs_big


def test_builder_refuses_more_queries_than_exist(tmp_path):
    src = tmp_path / "full"
    _write_beir(src)
    b = _load_builder()
    with pytest.raises(SystemExit):
        b.main([str(src), str(tmp_path / "x"), "--n-test", "10000", "--n-dev", "1", "--n-docs", "100"])
