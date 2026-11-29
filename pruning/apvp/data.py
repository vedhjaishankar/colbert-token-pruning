"""BEIR dataset loading (NFCorpus by default) and training-evidence statistics."""
from __future__ import annotations

import csv
import json
import os
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


@dataclass
class Dataset:
    doc_ids: list[str]
    doc_texts: list[str]
    queries: dict[str, str]  # qid -> text
    qrels: dict[str, dict[str, dict[str, int]]]  # split -> qid -> did -> rel


def download_beir(name: str, data_dir: str) -> str:
    target = os.path.join(data_dir, name)
    if os.path.isdir(target) and os.path.exists(os.path.join(target, "corpus.jsonl")):
        return target
    os.makedirs(data_dir, exist_ok=True)
    zpath = os.path.join(data_dir, f"{name}.zip")
    if not os.path.exists(zpath):
        print(f"Downloading {BEIR_URL.format(name=name)} ...")
        urllib.request.urlretrieve(BEIR_URL.format(name=name), zpath)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(data_dir)
    return target


def load_beir(path: str) -> Dataset:
    doc_ids, doc_texts = [], []
    with open(os.path.join(path, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(str(d["_id"]))
            title = (d.get("title") or "").strip()
            doc_texts.append((title + " " + d.get("text", "")).strip() if title else d.get("text", ""))
    queries = {}
    with open(os.path.join(path, "queries.jsonl"), encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            queries[str(q["_id"])] = q["text"]
    qrels: dict = {}
    qdir = os.path.join(path, "qrels")
    for fn in sorted(os.listdir(qdir)):
        if not fn.endswith(".tsv"):
            continue
        split = fn[:-4]
        qrels[split] = defaultdict(dict)
        with open(os.path.join(qdir, fn), encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader)  # header
            for qid, did, rel in reader:
                qrels[split][str(qid)][str(did)] = int(rel)
        qrels[split] = dict(qrels[split])
    return Dataset(doc_ids, doc_texts, queries, qrels)


def relevant_train_queries(ds: Dataset, split: str = "train", min_rel: int = 1) -> dict[str, list[tuple[str, int]]]:
    """doc_id -> list of (train qid, relevance) with relevance >= min_rel."""
    out: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for qid, docs in ds.qrels.get(split, {}).items():
        if qid not in ds.queries:
            continue
        for did, rel in docs.items():
            if rel >= min_rel:
                out[did].append((qid, rel))
    return dict(out)


def evidence_stats(ds: Dataset, evidence: dict, eval_split: str, min_rel: int = 1) -> dict:
    """How much of the evaluation signal can protection possibly affect?"""
    qrels = ds.qrels[eval_split]
    rel_docs = {d for q in qrels.values() for d, r in q.items() if r >= min_rel}
    with_ev = {d for d in rel_docs if d in evidence}
    per_query = []
    for q, docs in qrels.items():
        rd = [d for d, r in docs.items() if r >= min_rel]
        if rd:
            per_query.append(np.mean([d in evidence for d in rd]))
    return {
        "split": eval_split,
        "n_queries": len(qrels),
        "n_docs_corpus": len(ds.doc_ids),
        "n_docs_with_train_evidence": len(evidence),
        "frac_corpus_with_evidence": len(evidence) / max(len(ds.doc_ids), 1),
        "n_relevant_docs": len(rel_docs),
        "frac_relevant_docs_with_evidence": len(with_ev) / max(len(rel_docs), 1),
        "mean_frac_per_query": float(np.mean(per_query)) if per_query else 0.0,
        "frac_queries_majority_evidence": float(np.mean(np.array(per_query) >= 0.5)) if per_query else 0.0,
    }


def make_synthetic(n_docs: int = 300, n_queries: int = 240, vocab: int = 400, seed: int = 0) -> Dataset:
    """Tiny synthetic BEIR-like dataset for smoke tests (no downloads)."""
    rng = np.random.default_rng(seed)
    words = [f"w{i}" for i in range(vocab)]
    zipf = 1.0 / np.arange(1, vocab + 1) ** 1.1
    zipf /= zipf.sum()
    doc_ids, doc_texts = [], []
    for i in range(n_docs):
        L = rng.integers(30, 90)
        doc_ids.append(f"D{i}")
        doc_texts.append(" ".join(rng.choice(words, size=L, p=zipf)))
    queries, qrels = {}, {"train": {}, "dev": {}, "test": {}}
    splits = ["train"] * (n_queries // 2) + ["dev"] * (n_queries // 4) + ["test"] * (n_queries - n_queries // 2 - n_queries // 4)
    for j, split in enumerate(splits):
        qid = f"Q{j}"
        rel = rng.choice(n_docs, size=rng.integers(1, 6), replace=False)
        toks = doc_texts[rel[0]].split()
        queries[qid] = " ".join(rng.choice(toks, size=min(6, len(toks)), replace=False))
        qrels[split][qid] = {f"D{d}": int(rng.integers(1, 3)) for d in rel}
    return Dataset(doc_ids, doc_texts, queries, qrels)
