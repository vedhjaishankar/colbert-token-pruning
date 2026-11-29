# pruning/: Adaptive Protection for Voronoi Pruning (APVP)

Python implementation and evaluation harness for **Algorithm 1: Adaptive Protection for
Voronoi Pruning**. Base model: ColBERTv2. Dataset: BEIR NFCorpus.

## Layout

| File | What it does |
|---|---|
| `apvp/core.py` | Algorithm 1. Phase 1 builds the protection set by greedy weighted max-coverage. Phase 2 runs iterative Voronoi removal over S \ P. It also holds `best_match_sets` (B_a), `build_contexts` (α_a) and the placeholder `gap_weighted_reward` (H). |
| `apvp/reference.py` | A slow, line-by-line transcription of the PDF. The tests check that `core.py` matches it exactly. |
| `apvp/baselines.py` | First-k, IDF top-k, random, and Token Pooling (Ward clustering, as in PyLate). |
| `apvp/data.py` | BEIR download and parsing, the training-evidence map, overlap statistics, and a synthetic dataset. |
| `apvp/encode.py` | ColBERTv2 token embeddings via PyLate, with token ids aligned to the embeddings. Results are cached on disk. Also has a fake encoder for smoke tests. |
| `apvp/evaluate.py` | Exact brute-force MaxSim over the whole corpus (no PLAID), nDCG@10, Recall@100, and intrinsic metrics. |
| `apvp/run.py` | Experiment runner. Writes `results.csv`, `summary.md`, `per_query.npz`, `evidence_stats.json`, one keep-file per method and keep ratio (`keeps/<dataset>/<method>/<ratio>.jsonl`), and `doc_ids.json` / `query_ids.json` next to the encoding caches so other tools know their row order. |

## How the PDF maps to the code

- **Contexts a.** Every token of every *training* query labeled relevant to the document (qrels relevance ≥ 1). Each query gets equal weight, split evenly across its tokens, so the α_a sum to 1 per document. Documents with no relevant training query get P = ∅, which is plain Voronoi pruning.
- **B_a.** The document's top-k vectors for query token a whose similarity is within δ of the best match (`best_match_sets`).
- **F̂(P)** = Σ_a α_a · 1{P ∩ B_a ≠ ∅}. Phase 1 is a greedy loop. Ties go to the larger H(d), then the lower token id. The loop stops when F̂ ≥ 1 − ε, when |P| = t, or when the gain is 0.
- **Ĝ(d; S)** uses N fixed unit directions shared by all documents. On a direction, removing d costs (best − second best) only if d is that direction's best match, and 0 otherwise. The code keeps the top-2 matches per direction and updates only the directions that were affected, so each step is cheap. The result is identical to recomputing Ĝ from its definition, which is tested.
- **Many targets at once.** P_t is a prefix of a single greedy sequence, and Phase 2 is prefix-consistent for a fixed P. One run per document therefore answers every keep ratio. The tests check that this equals running Algorithm 1 separately for each t.
- **H(d) is a placeholder** because the PDF doesn't define it: H(d) = Σ_a α_a · 1{d ∈ B_a} · (1 − gap_a(d)/δ). It only breaks ties. To use the real formula, pass `reward_fn=` to `adaptive_protection_prune`.

## Run

Install from the repository root (see the top-level README), then from this folder:

```bash
python -m pytest -q tests                                        # 51 tests
python -m apvp.run --synthetic --out results/smoke --n-dirs 2000  # CPU smoke test, ~10 s
python -m apvp.run --dataset nfcorpus --max-docs 1000 --eps 0.1 --out results/quick   # quick real run
```

The full NFCorpus run used for the results is the `prune` stage of
`scripts/reproduce_nfcorpus.sh`; the top-level README gives its exact command.

Useful flags: `--keep-ratios 0.25 0.5 0.75`, `--eps 0.05 0.1 0.2`, `--deltas 0.02 0.05 0.1`, `--k 3`,
`--n-dirs 10000`, `--methods first idf random pool voronoi apvp`, `--n-jobs` (pruning
processes), `--doc-len 300`, `--data-dir`, `--cache-dir`, `--out`.

Token pooling (`pool`) merges vectors rather than keeping a subset, so it writes no keep-file
and the eval pipeline cannot grade it; its numbers appear only in this runner's own outputs.

## Reading the results (`summary.md`)

- **dev / test nDCG@10.** The tuning protocol is: choose ε and δ on **dev**, then report on **test**. The second table compares APVP with plain Voronoi pruning at the same keep ratio, with a paired t-test over test queries.
- **High- vs. low-evidence queries.** These split test queries by whether at least half of their relevant documents have training evidence. Protection can only help where evidence exists.
- **train(in-sample).** Retrieval for training queries that were used to build P. It shows whether the mechanism does what it should. It is an upper bound, not a generalization result.
- **test_coverage.** F̂ measured on *unseen* test queries: the share of test-query tokens whose original best-match set B_a survives pruning. It is the most direct check of whether protection transfers to new queries.
- **maxsim_ret.** MaxSim(q, D′) / MaxSim(q, D) over relevant test pairs.
- **coverage(P), |P|=t.** The coverage that protection achieved, and how often protection used up the whole budget. If |P|=t is high at small keep ratios, Phase 2 has no room left to act.

`evidence_stats.json` reports how many relevant test documents have training evidence at all. Check it first: if the number is small, no protection method can move test nDCG.
