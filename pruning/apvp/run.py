"""Experiment runner: Adaptive Protection for Voronoi Pruning vs. baselines.

Example (Colab / GPU):
    python -m apvp.run --dataset nfcorpus --out results/nfcorpus
Smoke test (no downloads, CPU):
    python -m apvp.run --synthetic --out results/smoke --n-dirs 2000
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from collections import defaultdict

import numpy as np
from scipy import stats

from .baselines import compute_idf, first_k, idf_top_k, random_k, token_pool
from .core import adaptive_protection_prune, build_contexts, sample_unit_directions, voronoi_prune
from .data import Dataset, download_beir, evidence_stats, load_beir, make_synthetic, relevant_train_queries
from .encode import FakeEncoder, cached_encode_docs, cached_encode_queries
from .evaluate import MaxSimScorer, evaluate_run, pair_intrinsics

_G: dict = {}  # shared with forked workers (copy-on-write)


# --------------------------------------------------------------------------- pruning workers
def _targets(m: int, ratios) -> dict[float, int]:
    return {r: max(1, math.ceil(r * m)) for r in ratios}


def _prune_one(i: int):
    g = _G
    D, method, p, ratios = g["embs"][i], g["method"], g["params"], g["ratios"]
    m = len(D)
    tmap = _targets(m, ratios)
    out, st = {}, {}
    if method == "first":
        out = {r: first_k(m, t) for r, t in tmap.items()}
    elif method == "random":
        rng = np.random.default_rng(g["seed"] * 7919 + i)
        out = {r: random_k(m, t, rng) for r, t in tmap.items()}
    elif method == "idf":
        out = {r: idf_top_k(g["token_ids"][i], g["idf"], t) for r, t in tmap.items()}
    elif method == "pool":
        out = {r: token_pool(D.astype(np.float64), t).astype(np.float32) for r, t in tmap.items()}
    elif method == "voronoi":
        res = voronoi_prune(D, list(tmap.values()), g["Z"])
        out = {r: res[t] for r, t in tmap.items()}
    elif method == "apvp":
        ctx = g["contexts"][i]
        vk = g.get("voronoi_kept")
        if ctx is None and vk is not None:
            # No training evidence -> P = {} -> Algorithm 1 is plain Voronoi pruning, so the
            # keep-set is identical to the voronoi run's; reuse it instead of recomputing.
            return i, {r: vk[i][r] for r in tmap}, st
        res = adaptive_protection_prune(D, list(tmap.values()), g["Z"], ctx, eps=p["eps"], k=p["k"], delta=p["delta"])
        for r, t in tmap.items():
            out[r] = res[t].kept
            if ctx is not None:
                st[r] = (len(res[t].protected), t, res[t].coverage, bool(res[t].reached))
    else:
        raise ValueError(method)
    return i, out, st


def prune_corpus(method: str, params: dict, ratios, n_jobs: int):
    _G.update(method=method, params=params, ratios=ratios)
    n = len(_G["embs"])
    kept = [None] * n
    pstats = defaultdict(list)
    if n_jobs > 1:
        with mp.get_context("fork").Pool(n_jobs, initializer=_limit_threads) as pool:
            it = pool.imap_unordered(_prune_one, range(n), chunksize=16)
            for i, out, st in it:
                kept[i] = out
                for r, s in st.items():
                    pstats[r].append(s)
    else:
        for i in range(n):
            _, out, st = _prune_one(i)
            kept[i] = out
            for r, s in st.items():
                pstats[r].append(s)
    return kept, pstats


def _limit_threads():
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except ImportError:
        pass


# --------------------------------------------------------------------------- helpers
def _write_atomic(path: str, text: str) -> None:
    """Write via a temp file and rename, so a crash never leaves a half-written file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def subsample(ds: Dataset, max_docs: int, eval_splits, seed: int) -> Dataset:
    must = {d for s in eval_splits for q in ds.qrels.get(s, {}).values() for d in q}
    idx = [i for i, d in enumerate(ds.doc_ids) if d in must]
    rest = [i for i, d in enumerate(ds.doc_ids) if d not in must]
    rng = np.random.default_rng(seed)
    extra = rng.choice(rest, size=max(0, min(len(rest), max_docs - len(idx))), replace=False).tolist()
    keep = sorted(idx + extra)
    keep_ids = {ds.doc_ids[i] for i in keep}
    qrels = {
        s: {q: {d: r for d, r in docs.items() if d in keep_ids} for q, docs in qr.items()} for s, qr in ds.qrels.items()
    }
    qrels = {s: {q: docs for q, docs in qr.items() if docs} for s, qr in qrels.items()}
    return Dataset([ds.doc_ids[i] for i in keep], [ds.doc_texts[i] for i in keep], ds.queries, qrels)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="nfcorpus")
    ap.add_argument("--synthetic", action="store_true", help="tiny synthetic data + fake encoder (smoke test)")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--model", default="lightonai/colbertv2.0")
    ap.add_argument("--doc-len", type=int, default=300)
    ap.add_argument("--query-len", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-docs", type=int, default=0, help="subsample corpus (0 = all)")
    ap.add_argument("--keep-ratios", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--methods", nargs="+", default=["first", "idf", "random", "pool", "voronoi", "apvp"])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.05])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n-dirs", type=int, default=10_000)
    ap.add_argument("--min-rel", type=int, default=1)
    ap.add_argument("--eval-splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--train-eval-sample", type=int, default=300, help="in-sample train queries to evaluate (0=off)")
    ap.add_argument("--n-jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-reuse-voronoi", action="store_true",
                    help="recompute APVP on documents without evidence instead of reusing voronoi's keep-sets")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    # ---------------- data
    if args.synthetic:
        ds, encoder = make_synthetic(seed=args.seed), FakeEncoder(seed=args.seed)
    else:
        ds = load_beir(download_beir(args.dataset, args.data_dir))
        from .encode import PyLateEncoder

        encoder = PyLateEncoder(args.model, args.doc_len, args.query_len, args.device, args.batch_size)
    eval_splits = [s for s in args.eval_splits if s in ds.qrels]
    if args.max_docs:
        ds = subsample(ds, args.max_docs, eval_splits, args.seed)
    evidence = relevant_train_queries(ds, "train", args.min_rel)
    ev_stats = [evidence_stats(ds, evidence, s, args.min_rel) for s in eval_splits]
    print(json.dumps(ev_stats, indent=1))

    # ---------------- encode
    corpus = cached_encode_docs(encoder, ds.doc_texts, args.cache_dir)
    rng = np.random.default_rng(args.seed)
    train_qids = sorted({q for lst in evidence.values() for q, _ in lst})
    train_eval = sorted(rng.choice(train_qids, size=min(args.train_eval_sample, len(train_qids)), replace=False).tolist()) if args.train_eval_sample and train_qids else []
    eval_sets = {s: sorted(q for q in ds.qrels[s] if q in ds.queries) for s in eval_splits}
    if train_eval:
        eval_sets["train(in-sample)"] = train_eval
    all_qids = sorted(set(train_qids) | {q for qs in eval_sets.values() for q in qs})
    Qall = cached_encode_queries(encoder, [ds.queries[q] for q in all_qids], args.cache_dir)
    # The caches hold no IDs; these give the row order of docs_*.npz and queries_*.npy.
    for fname, ids in (("doc_ids.json", ds.doc_ids), ("query_ids.json", all_qids)):
        _write_atomic(os.path.join(args.cache_dir, fname), json.dumps(list(ids)))
    print(f"wrote doc_ids.json ({len(ds.doc_ids)}) and query_ids.json ({len(all_qids)}) to {args.cache_dir}")
    qpos = {q: i for i, q in enumerate(all_qids)}
    did2i = {d: i for i, d in enumerate(ds.doc_ids)}

    contexts = [None] * len(ds.doc_ids)
    for did, lst in evidence.items():
        if did in did2i:
            contexts[did2i[did]] = build_contexts([Qall[qpos[q]].astype(np.float64) for q, _ in lst])
    n_tok = np.array([len(e) for e in corpus.embs])
    print(f"docs={len(n_tok)} tokens/doc mean={n_tok.mean():.1f} max={n_tok.max()} | docs with evidence={sum(c is not None for c in contexts)}")

    qrels_for = lambda s: ds.qrels["train"] if s == "train(in-sample)" else ds.qrels[s]
    ev_frac = {}  # per eval query: fraction of its relevant docs that have training evidence
    for s, qs in eval_sets.items():
        ev_frac[s] = np.array([np.mean([d in evidence for d, r in qrels_for(s)[q].items() if r >= args.min_rel] or [0]) for q in qs])

    test_split = "test" if "test" in eval_sets else eval_splits[-1]
    test_pairs = [(qpos[q], did2i[d]) for q in eval_sets[test_split] for d, r in qrels_for(test_split)[q].items() if r >= args.min_rel and d in did2i]

    _G.update(
        embs=corpus.embs,
        token_ids=corpus.token_ids,
        idf=compute_idf(corpus.token_ids),
        Z=sample_unit_directions(args.n_dirs, corpus.embs[0].shape[1], seed=args.seed),
        contexts=contexts,
        seed=args.seed,
    )

    rows, per_query = [], {}

    def run_eval(name, params, ratio, docs, kept, prune_s, pst):
        scorer = MaxSimScorer(docs, device=args.device)
        row = {"method": name, **{f"param_{k}": v for k, v in params.items()}, "keep_ratio": ratio,
               "kept_frac": float(sum(len(d) for d in docs) / n_tok.sum()), "prune_seconds": prune_s}
        for s, qs in eval_sets.items():
            Q = Qall[[qpos[q] for q in qs]]
            res = evaluate_run(scorer.score(Q), qs, ds.doc_ids, qrels_for(s))
            for mname, arr in res.items():
                row[f"{s}/{mname}"] = float(arr.mean())
                per_query[f"{name}|{json.dumps(params, sort_keys=True)}|{ratio}|{s}|{mname}"] = arr
        row.update(pair_intrinsics(test_pairs, Qall, corpus.embs, kept, docs, args.k, args.deltas[0]))
        if pst:
            P, T, C, R = map(np.array, zip(*pst))
            row.update(evid_docs=len(P), mean_P=float(P.mean()), frac_P_eq_t=float(np.mean(P == T)),
                       mean_coverage=float(C.mean()), frac_reached=float(R.mean()))
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    # ---------------- unpruned
    run_eval("unpruned", {}, 1.0, corpus.embs, [np.arange(len(e)) for e in corpus.embs], 0.0, None)

    # ---------------- methods
    configs = []
    for mth in args.methods:
        if mth == "apvp":
            configs += [("apvp", {"eps": e, "delta": d, "k": args.k}) for d in args.deltas for e in args.eps]
        else:
            configs.append((mth, {}))
    n_apvp = sum(name == "apvp" for name, _ in configs)
    keeps_root = os.path.join(args.out, "keeps", "synthetic" if args.synthetic else args.dataset)
    for name, params in configs:
        t0 = time.time()
        kept_all, pstats = prune_corpus(name, params, args.keep_ratios, args.n_jobs)
        prune_s = time.time() - t0
        print(f"[{name} {params}] pruned in {prune_s:.1f}s")
        if name == "voronoi" and not args.no_reuse_voronoi:
            _G["voronoi_kept"] = kept_all
        # A sweep has several apvp configs; name each so their keep-files don't overwrite.
        keep_name = f"apvp_eps{params['eps']}_delta{params['delta']}" if name == "apvp" and n_apvp > 1 else name
        if name == "pool":
            print("[pool] keep-files skipped: token pooling merges vectors, so it has no kept indices")
        for r in args.keep_ratios:
            if name == "pool":
                docs, kept = [k[r] for k in kept_all], None
            else:
                kept = [k[r] for k in kept_all]
                docs = [e[k] for e, k in zip(corpus.embs, kept)]
                path = os.path.join(keeps_root, keep_name, f"{float(r)}.jsonl")
                _write_atomic(path, "".join(json.dumps({"doc_id": d, "keep": sorted(int(i) for i in k)}) + "\n"
                                            for d, k in zip(ds.doc_ids, kept)))
                print(f"wrote {path}")
            run_eval(name, params, r, docs, kept, prune_s, pstats.get(r))

    # ---------------- save
    import csv

    keys = sorted({k for r in rows for k in r}, key=lambda k: (not k.startswith(("method", "param", "keep")), k))
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(args.out, "per_query.npz"), **per_query, **{f"evfrac|{s}": v for s, v in ev_frac.items()})
    with open(os.path.join(args.out, "evidence_stats.json"), "w") as f:
        json.dump(ev_stats, f, indent=1)
    summary = make_summary(rows, per_query, ev_frac, args, eval_splits, test_split, time.time() - t_start)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(summary)
    print(summary)


# --------------------------------------------------------------------------- summary
def make_summary(rows, per_query, ev_frac, args, eval_splits, test_split, secs) -> str:
    dev = "dev" if "dev" in eval_splits else test_split
    L = [f"# APVP results ({'synthetic' if args.synthetic else args.dataset})", "",
         f"k={args.k}, N={args.n_dirs} directions, ratios={args.keep_ratios}, runtime {secs/60:.1f} min", ""]
    cols = ["method", "params", "keep", "kept_frac", f"{dev} nDCG@10", f"{test_split} nDCG@10", f"{test_split} R@100",
            "train(in-sample) nDCG@10", "test_coverage", "maxsim_ret", "coverage(P)", "|P|=t"]
    L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        params = ",".join(f"{k[6:]}={v}" for k, v in r.items() if k.startswith("param_") and k != "param_k")
        f = lambda k, d=3: (f"{r[k]:.{d}f}" if isinstance(r.get(k), float) and not math.isnan(r[k]) else "")
        L.append("| " + " | ".join([r["method"], params, str(r["keep_ratio"]), f("kept_frac", 3), f(f"{dev}/ndcg@10"),
                                    f(f"{test_split}/ndcg@10"), f(f"{test_split}/recall@100"), f("train(in-sample)/ndcg@10"),
                                    f("test_coverage"), f("maxsim_retention"), f("mean_coverage"), f("frac_P_eq_t", 2)]) + " |")

    # APVP (eps/delta chosen on dev) vs Voronoi on test, paired t-test
    L += ["", f"## APVP vs. Voronoi on {test_split} (APVP params selected on {dev})", "",
          "| keep | best params | Voronoi | APVP | diff | p (paired t) | diff, high-evidence q | diff, low-evidence q | n_hi/n_lo |",
          "|---|---|---|---|---|---|---|---|---|"]
    key = lambda name, p, r, s: f"{name}|{json.dumps(p, sort_keys=True)}|{r}|{s}|ndcg@10"
    for r in args.keep_ratios:
        cands = [(e, d) for d in args.deltas for e in args.eps]
        if not cands or key("voronoi", {}, r, test_split) not in per_query:
            continue
        best = max(cands, key=lambda c: per_query.get(key("apvp", {"eps": c[0], "delta": c[1], "k": args.k}, r, dev), np.array([-1])).mean())
        bp = {"eps": best[0], "delta": best[1], "k": args.k}
        a = per_query.get(key("apvp", bp, r, test_split))
        v = per_query[key("voronoi", {}, r, test_split)]
        if a is None:
            continue
        diff = a - v
        p = stats.ttest_rel(a, v).pvalue if np.any(diff != 0) else 1.0
        hi = ev_frac[test_split] >= 0.5
        dh = diff[hi].mean() if hi.any() else float("nan")
        dl = diff[~hi].mean() if (~hi).any() else float("nan")
        L.append(f"| {r} | eps={best[0]}, delta={best[1]} | {v.mean():.4f} | {a.mean():.4f} | {diff.mean():+.4f} | {p:.3g} | {dh:+.4f} | {dl:+.4f} | {hi.sum()}/{(~hi).sum()} |")
    L += ["", "Notes: test_coverage = share of test-query tokens whose original best-match set B_a survives pruning "
          "(F_hat measured on unseen queries). maxsim_ret = MaxSim(q, D')/MaxSim(q, D) on relevant test pairs. "
          "train(in-sample) uses training queries that built P, so it is an upper bound, not a generalisation result.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
