"""Build a stratified, evidence-preserving subset of a BEIR dataset (made for HotpotQA).

    python scripts/build_hotpotqa_subset.py <full BEIR dir> <out BEIR dir> \
        --n-test 1900 --n-dev 1000 --n-docs 1000000 --seed 0

The output is an ordinary BEIR folder (corpus.jsonl, queries.jsonl, qrels/{train,dev,test}.tsv),
so pruning/apvp/run.py loads it by name like any other dataset.

How the subset is drawn
-----------------------
* Evidence: a document "has evidence" when at least one train query (present in
  queries.jsonl) marks it relevant (score >= 1), the same rule as apvp.data.relevant_train_queries.
* Test and dev queries are sampled separately, stratified by how many of a query's relevant
  documents have evidence (0, 1, 2, ...). Each stratum gets its proportional share, rounded by
  largest remainder so the total is exact.
* Documents: every relevant document of the sampled test and dev queries ("required"), then the
  remaining documents in ONE fixed seeded random order until --n-docs is reached. The order does
  not depend on the sizes, so for the same queries a smaller subset is a prefix of a larger one.
* Train queries: every train query with at least one relevant document in the subset, with its
  qrels restricted to kept documents. A kept document therefore has exactly the same train
  queries as in the full dataset.

Checks (the build fails if any does not hold)
---------------------------------------------
1. every kept document's train-query list equals the full dataset's;
2. each test and dev stratum is within one query of its exact proportional share;
3. the evidence share of the randomly drawn (non-required) documents is within --ev-tol
   percentage points of the full dataset's non-required evidence share;
4. every sampled test and dev query keeps all of its relevant documents.

Also written: manifest.json (seed, sizes, strata, evidence statistics, full vs subset),
ids/{test,dev,train,docs}.txt, and splits/{test_queries,train_queries}.txt for eval/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(dict)
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            if not row:
                continue
            qid, did, rel = (x.strip() for x in row[:3])
            out[qid][did] = int(rel)
    return dict(out)


def write_qrels(path: Path, qrels: dict[str, dict[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["query-id", "corpus-id", "score"])
        for qid in sorted(qrels):
            for did in sorted(qrels[qid]):
                w.writerow([qid, did, qrels[qid][did]])


def relevant(docs: dict[str, int]) -> list[str]:
    return [d for d, r in docs.items() if r >= 1]


def stratified_sample(
    qids: list[str], stratum: dict[str, int], n: int, rng
) -> tuple[list[str], dict]:
    """Proportional stratified sample of n qids; largest-remainder rounding."""
    groups: dict[int, list[str]] = defaultdict(list)
    for q in sorted(qids):
        groups[stratum[q]].append(q)
    total = len(qids)
    if n > total:
        raise SystemExit(f"asked for {n} queries but only {total} exist")
    keys = sorted(groups)
    exact = {k: n * len(groups[k]) / total for k in keys}
    alloc = {k: int(np.floor(exact[k])) for k in keys}
    short = n - sum(alloc.values())
    for k in sorted(keys, key=lambda k: (-(exact[k] - alloc[k]), k))[:short]:
        alloc[k] += 1
    chosen = []
    for k in keys:
        chosen += rng.choice(groups[k], size=alloc[k], replace=False).tolist()
    report = {
        str(k): {"population": len(groups[k]), "exact_share": exact[k], "sampled": alloc[k]}
        for k in keys
    }
    return sorted(chosen), report


def digest(ids) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-test", type=int, required=True)
    ap.add_argument("--n-dev", type=int, required=True)
    ap.add_argument("--n-docs", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--ev-tol", type=float, default=0.5, help="check 3 tolerance, percentage points"
    )
    args = ap.parse_args(argv)

    src, out = args.src, args.out
    print(f"reading {src}")
    doc_ids: list[str] = []
    with (src / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            doc_ids.append(str(json.loads(line)["_id"]))
    doc_set = set(doc_ids)
    queries: dict[str, str] = {}
    with (src / "queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            queries[str(q["_id"])] = line
    qrels = {s: read_qrels(src / "qrels" / f"{s}.tsv") for s in ("train", "dev", "test")}
    print(
        f"docs={len(doc_ids)} queries={len(queries)} "
        + " ".join(f"{s}={len(v)}" for s, v in qrels.items())
    )

    # evidence, by apvp's rule
    train_of: dict[str, list[str]] = defaultdict(list)
    for qid, docs in qrels["train"].items():
        if qid not in queries:
            continue
        for did in relevant(docs):
            train_of[did].append(qid)
    evidence = set(train_of)

    rng = np.random.default_rng(args.seed)
    sampled, strata_report = {}, {}
    for split, n in (("test", args.n_test), ("dev", args.n_dev)):
        pool = [q for q, docs in qrels[split].items() if q in queries and relevant(docs)]
        stratum = {q: sum(d in evidence for d in relevant(qrels[split][q])) for q in pool}
        sampled[split], strata_report[split] = stratified_sample(pool, stratum, n, rng)

    required = {d for s in ("test", "dev") for q in sampled[s] for d in relevant(qrels[s][q])}
    missing = required - doc_set
    if missing:
        raise SystemExit(
            f"{len(missing)} relevant documents of sampled queries are not in the corpus"
        )
    if len(required) > args.n_docs:
        raise SystemExit(f"{len(required)} required documents exceed --n-docs {args.n_docs}")

    # one fixed order over the whole corpus, independent of the sizes asked for
    order = np.random.default_rng(args.seed + 1).permutation(len(doc_ids))
    filler, need = [], args.n_docs - len(required)
    for i in order:
        if need == 0:
            break
        d = doc_ids[i]
        if d not in required:
            filler.append(d)
            need -= 1
    keep = required | set(filler)

    train_q = {}
    for qid, docs in qrels["train"].items():
        if qid not in queries:
            continue
        kept = {d: r for d, r in docs.items() if d in keep}
        if any(r >= 1 for r in kept.values()):
            train_q[qid] = kept
    sub = {
        "train": train_q,
        "dev": {q: qrels["dev"][q] for q in sampled["dev"]},
        "test": {q: qrels["test"][q] for q in sampled["test"]},
    }

    # ---------------- checks
    problems = []
    sub_train_of: dict[str, list[str]] = defaultdict(list)
    for qid, docs in train_q.items():
        for did in relevant(docs):
            sub_train_of[did].append(qid)
    bad = [d for d in keep if sorted(sub_train_of.get(d, [])) != sorted(train_of.get(d, []))]
    if bad:
        problems.append(f"check 1: {len(bad)} kept documents lost or gained train queries")
    for split, rep in strata_report.items():
        for k, v in rep.items():
            if abs(v["sampled"] - v["exact_share"]) >= 1:
                problems.append(
                    f"check 2: {split} stratum {k} sampled {v['sampled']}"
                    f" vs exact {v['exact_share']:.2f}"
                )
    non_req_full = [d for d in doc_ids if d not in required]
    full_nr_share = 100 * sum(d in evidence for d in non_req_full) / max(len(non_req_full), 1)
    sub_nr_share = 100 * sum(d in evidence for d in filler) / max(len(filler), 1)
    if abs(sub_nr_share - full_nr_share) > args.ev_tol:
        problems.append(
            f"check 3: filler evidence share {sub_nr_share:.3f}%"
            f" vs full {full_nr_share:.3f}% (tol {args.ev_tol})"
        )
    for s in ("test", "dev"):
        for q in sampled[s]:
            if not set(relevant(qrels[s][q])) <= keep:
                problems.append(f"check 4: {s} query {q} lost a relevant document")
                break
    if problems:
        raise SystemExit("subset checks failed:\n  " + "\n  ".join(problems))

    # ---------------- write
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "corpus.jsonl.tmp"
    n_written = 0
    with (src / "corpus.jsonl").open(encoding="utf-8") as f, tmp.open("w", encoding="utf-8") as g:
        for line in f:
            if str(json.loads(line)["_id"]) in keep:
                g.write(line)
                n_written += 1
    os.replace(tmp, out / "corpus.jsonl")
    keep_q = set(train_q) | set(sampled["dev"]) | set(sampled["test"])
    with (out / "queries.jsonl").open("w", encoding="utf-8") as g:
        for qid in sorted(keep_q):
            g.write(queries[qid] if queries[qid].endswith("\n") else queries[qid] + "\n")
    for s, qr in sub.items():
        write_qrels(out / "qrels" / f"{s}.tsv", qr)
    ids_dir, splits_dir = out / "ids", out / "splits"
    ids_dir.mkdir(exist_ok=True)
    splits_dir.mkdir(exist_ok=True)
    kept_docs_in_order = [d for d in doc_ids if d in keep]
    for name, ids in (
        ("test", sampled["test"]),
        ("dev", sampled["dev"]),
        ("train", sorted(train_q)),
        ("docs", kept_docs_in_order),
    ):
        (ids_dir / f"{name}.txt").write_text("".join(f"{i}\n" for i in ids))
    (splits_dir / "test_queries.txt").write_text("".join(f"{q}\n" for q in sampled["test"]))
    (splits_dir / "train_queries.txt").write_text(
        "".join(f"{q}\n" for q in sorted(set(train_q) | set(sampled["dev"])))
    )

    def ev_stats(docs_list, split_qrels):
        rel = {d for docs in split_qrels.values() for d in relevant(docs)}
        return {
            "n_docs": len(docs_list),
            "docs_with_evidence": sum(d in evidence for d in docs_list),
            "share_with_evidence_pct": 100
            * sum(d in evidence for d in docs_list)
            / max(len(docs_list), 1),
            "test_relevant_docs": len(rel),
            "test_relevant_with_evidence_pct": 100
            * sum(d in evidence for d in rel)
            / max(len(rel), 1),
        }

    manifest = {
        "source": src.name,  # folder name only, so the manifest has no machine paths
        "seed": args.seed,
        "sizes": {
            "test": len(sampled["test"]),
            "dev": len(sampled["dev"]),
            "train": len(train_q),
            "docs": n_written,
            "required_docs": len(required),
            "filler_docs": len(filler),
        },
        "strata": strata_report,
        "evidence": {
            "full": ev_stats(doc_ids, qrels["test"]),
            "subset": ev_stats(kept_docs_in_order, sub["test"]),
            "filler_share_pct": sub_nr_share,
            "full_non_required_share_pct": full_nr_share,
        },
        "id_digests": {
            k: digest(v)
            for k, v in (
                ("test", sampled["test"]),
                ("dev", sampled["dev"]),
                ("train", sorted(train_q)),
                ("docs", kept_docs_in_order),
            )
        },
        "test_stratum_counts_subset": dict(
            Counter(sum(d in evidence for d in relevant(sub["test"][q])) for q in sampled["test"])
        ),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(json.dumps(manifest, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
