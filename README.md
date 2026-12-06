# Relevance-informed token pruning for ColBERT

This project was completed for [CSCE 670: Information Storage and Retrieval](https://yuzhang-teaching.github.io/CSCE670-F26.html) at Texas A&M University, Fall 2026.

We prune ColBERTv2's per-token document vectors and ask whether
using training queries to decide *which* tokens to keep beats a strong query-agnostic
method, Voronoi Pruning, at the same storage budget. Everything here (the pruning code,
the evaluation pipeline, the exact commands, and the results) reproduces the reported
numbers on BEIR NFCorpus, a 1M-document subset of BEIR HotpotQA, and BEIR FiQA.

**Results in three lines,** APVP − Voronoi at 25% of tokens, nDCG@10:
- **NFCorpus** (323 test queries, 98.8% of documents have training queries):
  **+0.0024, 95% CI [−0.0016, +0.0064]**. Inconclusive; both match full ColBERT.
- **HotpotQA 1M** (1,900 test queries, 2.2% of documents have training queries):
  **+0.0311, 95% CI [+0.0239, +0.0380]**. APVP is better, at every budget, but the gain
  comes entirely from queries whose relevant documents had training queries, and queries
  without them get slightly worse.
- **FiQA** (648 test queries, 24.6% of documents have training queries but none of the
  test-relevant ones): **−0.0119, 95% CI [−0.0158, −0.0083]**. APVP is worse, at every
  budget: protecting documents that test queries don't need pushes the right answers
  down. See [Results](#results).

## Contents

- [Research question](#research-question)
- [Method](#method)
- [Repository layout](#repository-layout)
- [Install](#install)
- [Reproduce](#reproduce): one script, or stage by stage
- [Configuration](#configuration)
- [File formats](#file-formats)
- [Results](#results)
- [Limitations](#limitations)
- [Tests](#tests)
- [Team contributions](#team-contributions)
- [AI use](#ai-use)

## Research question

ColBERT stores one vector per document token, so its index is large. Pruning keeps only
some of each document's vectors.

- **Voronoi Pruning** keeps the vectors that matter most for MaxSim scoring in general,
  without looking at any queries.
- **Our question:** if we also know which training queries a document is relevant to,
  does protecting the tokens those queries rely on keep retrieval quality higher than
  Voronoi Pruning alone, at the same number of kept vectors?

**Pre-registered test:** APVP vs Voronoi at a keep ratio of 0.25, on nDCG@10, with a
paired bootstrap 95% CI and a ±0.003 equivalence margin. Every other budget and metric
is exploratory.

## Method

All methods keep exactly `max(1, ceil(ratio × n_tokens))` vectors per document. Scoring
is always exact brute-force MaxSim over the whole corpus, with no approximate index.

**Voronoi Pruning** (`pruning/apvp/core.py`, `voronoi_prune`):
- Draw N = 10,000 fixed random unit directions.
- For each document token d, estimate how much MaxSim would drop over those directions
  if d were removed: on each direction where d is the best match, the loss is the gap to
  the second-best token.
- Repeatedly remove the token with the smallest estimated loss until the budget is
  reached.
- It uses no queries.

**APVP: Adaptive Protection for Voronoi Pruning** (`adaptive_protection_prune`). APVP is
relevance-informed protection layered on top of Voronoi Pruning.

1. **Evidence.** Take the training queries judged relevant to the document (qrels ≥ 1).
   Each query gets equal weight, split evenly over its tokens. A document with no
   relevant training query gets no protection, which makes it plain Voronoi Pruning.
2. **Best-match sets.** For each training-query token, find the document tokens that
   are among its top k = 3 matches *and* within δ = 0.05 of the best match.
3. **Protection set P.** Greedy weighted max-coverage adds tokens to P until a fraction
   1 − ε of the evidence is covered, or P fills the budget.
   - Ties in coverage gain go to the larger **H(d)**, then the lower token ID.
   - H, the gap-weighted reward, is **only a tie-breaker**. Its formula is a placeholder,
     because the proposal does not define it (`gap_weighted_reward`).
4. **Prune the rest.** Voronoi removal runs over the unprotected tokens. Tokens in P are
   never removed.

**Choosing ε.** ε ∈ {0.05, 0.1, 0.2} is chosen per keep ratio by **dev** nDCG@10 only,
before any test evaluation (`scripts/select_epsilon.py`,
[`docs/epsilon_selection.md`](docs/epsilon_selection.md)). δ = 0.05 and k = 3 are fixed.

**Baselines:**
- full ColBERT (every vector);
- first-k (the first tokens);
- IDF (the highest-IDF tokens);
- random (three seeds);
- token pooling (merges vectors). The pruning code runs it, but it can't be graded by
  the eval pipeline, which scores kept subsets.

**Data.** BEIR NFCorpus: 3,633 documents.
- **Test:** 323 queries, the only ones scored.
- **Dev:** 324 queries, used only to choose ε.
- **Train:** 2,590 queries, which supply APVP's evidence.

The splits don't overlap.

**Second dataset.** A 1,000,000-document subset of BEIR HotpotQA (5.2M documents), with
1,900 test and 1,000 dev queries stratified by how many of their relevant documents have
training queries, and all 34,752 training queries that touch the subset. Only APVP,
Voronoi and full ColBERT are scored, and ε is chosen once, on dev at 0.25. Details:
[`results/hotpotqa_1m/RESULTS.md`](results/hotpotqa_1m/RESULTS.md).

**Third dataset.** The full BEIR FiQA corpus (57,638 documents; 648 test, 500 dev, 5,500
training queries). No test-relevant document has a training query, so it measures what
APVP's protection costs when it cannot help. Same settings and methods as HotpotQA.
Details, and why we did not use SciFact: [`results/fiqa/RESULTS.md`](results/fiqa/RESULTS.md).

Model: `lightonai/colbertv2.0` through PyLate 1.6.0, with
32-token queries (with `[MASK]` augmentation) and documents of up to 300 tokens.

## Repository layout

```
pruning/                  APVP, Voronoi and baseline pruning; encoding; its own scoring
  apvp/                   core.py (the algorithm), run.py (experiment runner), ...
  tests/                  61 tests, including a line-by-line reference implementation check
  README.md               how the proposal's notation maps to the code
eval/                     method-agnostic evaluation pipeline
  evalkit/                shared library: config, validation, scoring, metrics, analysis
  adapters/export_apvp.py converts pruning/'s encoding caches to eval's embeddings format
  make_baselines.py, score.py, evaluate.py, analyze.py
  scripts/                check_embeddings.py, make_demo_corpus.py (lexical stand-in corpus)
  configs/                nfcorpus.yaml, hotpotqa_1m.yaml, hotpotqa_pilot.yaml, fiqa.yaml (used); scifact.yaml (template)
  tests/                  140 tests on a tiny synthetic dataset
scripts/
  reproduce_nfcorpus.sh   download → prune → select ε → import → eval → cross-check → figures
  reproduce_hotpotqa.sh   download → build subset → prune → select ε → prune → import → score → ...
  submit_hotpotqa_grace.sh  the HotpotQA run as chained Slurm jobs on Grace
  reproduce_fiqa.sh       download → prune → select ε → prune → import → score → evaluate → ...
  build_hotpotqa_subset.py  stratified, evidence-preserving, nested subset of a BEIR dataset
  make_splits.py          query split files from BEIR qrels
  select_epsilon.py       dev-only ε choice
  crosscheck_apvp.py      eval vs pruning/'s own test nDCG@10
  make_report.py          figures and the evidence-coverage table
results/nfcorpus/         summary.csv, per_query.csv, RESULTS.md, figures/
results/hotpotqa_1m/      the same, plus the subset manifest, sampled query IDs, ε choice, cross-check
results/fiqa/             the same, without a subset
docs/                     epsilon_selection.md, running_on_grace.md
requirements.txt          every package, pinned
```

## Install

The code needs Python 3.11 on Linux x86_64. A GPU is advised for encoding; everything
else runs on CPU.

```bash
git clone https://github.com/vedhjaishankar/colbert-token-pruning.git
cd colbert-token-pruning
conda create -y -n colbert-pruning -c conda-forge python=3.11
conda activate colbert-pruning
pip install --no-deps -r requirements.txt
```

`--no-deps` is required: `requirements.txt` is a complete pinned list, and it
deliberately leaves out PyLate's PLAID dependencies (the comment at its top explains
why). On Grace, follow [`docs/running_on_grace.md`](docs/running_on_grace.md) instead.

## Reproduce

### One script

```bash
bash scripts/reproduce_nfcorpus.sh
```

This runs every stage in order and writes everything under `work/`. The final tables
and figures land in `work/results/nfcorpus/`.

You can also run only some stages, in order: `bash scripts/reproduce_nfcorpus.sh prune
select`. Settings come from environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `WORK_DIR` | `<repo>/work` | where all data and outputs go; use a fresh one per reproduction |
| `KEEP_RATIOS` | `0.03 0.05 0.1 0.15 0.25 0.5 0.75` | keep ratios to run; e.g. `KEEP_RATIOS=0.25` for the primary budget only |
| `PYTHON` | `python` | the interpreter with `requirements.txt` installed |
| `DEVICE` | apvp's choice (`cuda` if available) | torch device for encoding |
| `N_JOBS` | `8` | parallel pruning processes |

Set `HF_HOME` to choose where the model weights are cached (Hugging Face's default is
`~/.cache/huggingface`).

**Running a subset of keep ratios.** A run with `KEEP_RATIOS=0.25` reproduces the
committed numbers exactly for every method except `apvp_random`, the pruning code's own
random baseline.
- That baseline draws each document's samples for all requested ratios from one random
  generator, in order. So a ratio's sample depends on which other ratios ran in the same
  call.
- Only the full ratio list reproduces its committed numbers.
- The primary comparison doesn't involve it.

### Stage by stage

These are exactly the commands the script runs, with `WORK_DIR` exported as an absolute
path and `RATIOS` holding the keep ratios.

```bash
export WORK_DIR=$PWD/work
RATIOS="0.03 0.05 0.1 0.15 0.25 0.5 0.75"
```

**1. download** (needs internet): BEIR NFCorpus, the model weights, and the query
splits.

```bash
cd pruning
python -c "import sys; from apvp.data import download_beir; print(download_beir('nfcorpus', sys.argv[1]))" $WORK_DIR/data
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('lightonai/colbertv2.0'))"
python ../scripts/make_splits.py $WORK_DIR/data/nfcorpus $WORK_DIR/splits/nfcorpus
cd ..
```

**2. prune** (GPU advised). This step:
- encodes the corpus and queries;
- runs every method at every ratio and all three ε values;
- scores dev and test;
- writes keep-files, `results.csv`, `summary.md` and `per_query.npz` to
  `$WORK_DIR/apvp_out`.

```bash
cd pruning
python -m apvp.run --dataset nfcorpus --data-dir $WORK_DIR/data --cache-dir $WORK_DIR/cache \
    --out $WORK_DIR/apvp_out --keep-ratios $RATIOS --methods first idf random pool voronoi apvp \
    --eps 0.05 0.1 0.2 --deltas 0.05 --k 3 --n-dirs 10000 --seed 0 --eval-splits dev test --n-jobs 8
cd ..
```

**3. select**: ε per ratio from dev nDCG@10 only. This must run before any eval stage.

```bash
python scripts/select_epsilon.py $WORK_DIR/apvp_out $WORK_DIR/epsilon_choices.json $WORK_DIR/epsilon_selection.md
```

**4. import**: copy the keep-files into eval's layout, then convert the encoding caches
to eval's embeddings format.
- Voronoi's keep-files keep their name.
- APVP gets the keep-file for the ε chosen at each ratio.
- The pruning code's own first/idf/random baselines become `apvp_first`, `apvp_idf` and
  `apvp_random`, because eval writes its own `idf`.

```bash
K=$WORK_DIR/keeps/nfcorpus; A=$WORK_DIR/apvp_out/keeps/nfcorpus
for b in $RATIOS; do
  mkdir -p $K/voronoi $K/apvp $K/apvp_first $K/apvp_idf $K/apvp_random
  cp $A/voronoi/$b.jsonl $K/voronoi/
  for m in first idf random; do cp $A/$m/$b.jsonl $K/apvp_$m/; done
  eps=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]['eps'])" $WORK_DIR/epsilon_choices.json $b)
  cp $A/apvp_eps${eps}_delta0.05/$b.jsonl $K/apvp/
done
cd eval
python adapters/export_apvp.py --cache-dir $WORK_DIR/cache --out $WORK_DIR/embeddings/nfcorpus
python scripts/check_embeddings.py --config configs/nfcorpus.yaml
```

**5. eval** (CPU): baselines, scoring, per-query metrics, and the paired analysis.

```bash
python make_baselines.py --config configs/nfcorpus.yaml
python score.py --config configs/nfcorpus.yaml --method full --budget 1.0
for b in $RATIOS; do
  for m in voronoi apvp apvp_first apvp_idf apvp_random first_k idf random_s0 random_s1 random_s2; do
    python score.py --config configs/nfcorpus.yaml --method $m --budget $b
  done
done
python evaluate.py --config configs/nfcorpus.yaml
python analyze.py --config configs/nfcorpus.yaml
cd ..
```

**6. crosscheck**: eval's test nDCG@10 against the pruning code's own, flagging any gap
over 0.002.

```bash
python scripts/crosscheck_apvp.py $WORK_DIR/apvp_out $WORK_DIR/results/nfcorpus \
    $WORK_DIR/splits/nfcorpus/test_queries.txt $WORK_DIR/epsilon_choices.json $WORK_DIR/crosscheck.md
```

**7. figures**

```bash
python scripts/make_report.py --config eval/configs/nfcorpus.yaml \
    --apvp-per-query $WORK_DIR/apvp_out/per_query.npz --out-dir $WORK_DIR/results/nfcorpus
```

**How long it takes.** On one A100 plus 8 CPU cores, pruning all seven ratios took about
15 minutes once encoding was cached, and stage 5 about 15 minutes on 4 CPU cores. See
[`docs/running_on_grace.md`](docs/running_on_grace.md) for a full timing breakdown.

### HotpotQA

`scripts/reproduce_hotpotqa.sh` runs the same pipeline on a HotpotQA subset. `SUBSET=1m`
is the reported run (1,900 test, 1,000 dev, 1M documents); `SUBSET=pilot` (200 test, 100
dev, 20K documents) runs end to end in under 30 minutes on one GPU.

```bash
SUBSET=pilot bash scripts/reproduce_hotpotqa.sh                      # every stage
SUBSET=1m bash scripts/reproduce_hotpotqa.sh download build          # named stages only
```

Stages: `download`, `build` (the subset), `prune-select` (Voronoi and APVP at 0.25 with
ε ∈ {0.05, 0.1, 0.2}, dev only), `select`, `prune-final` (the chosen ε, every ratio, dev
and test), `import`, `score`, `evaluate`, `crosscheck`, `figures`. Outputs go under
`$WORK_DIR` (default `$SCRATCH/hotpotqa-work`).

The 1M run takes about 13 hours, most of it exact CPU scoring, so on Grace use
`scripts/submit_hotpotqa_grace.sh`, which submits the stages as chained Slurm jobs with
the scoring split into parallel jobs ([`docs/running_on_grace.md`](docs/running_on_grace.md)).
Scoring the unpruned model must finish before any pruned method is scored.

**The subset** (`scripts/build_hotpotqa_subset.py`, seed 0) is deterministic:
- Test and dev queries are sampled separately, stratified by how many of their relevant
  documents have training evidence.
- The documents are every relevant document of those queries, then the rest of the corpus
  in one fixed random order until the size is reached, so a smaller subset is a prefix of
  a larger one.
- Every training query with a relevant document in the subset is kept, so each kept
  document has exactly the training queries it has in the full dataset.
- The build stops unless that holds, the strata are within one query of their shares,
  the random documents' evidence share is within 0.5 points of the full corpus's, and no
  sampled query lost a relevant document.

A rebuilt subset must match the ID digests in
[`results/hotpotqa_1m/subset_manifest.json`](results/hotpotqa_1m/subset_manifest.json).

### FiQA

`scripts/reproduce_fiqa.sh` runs the HotpotQA pipeline on the full FiQA corpus (no subset
to build). Stages: `download`, `prune-select`, `select`, `prune-final`, `import`, `score`,
`evaluate`, `crosscheck`, `figures`. Outputs go under `$WORK_DIR` (default
`$SCRATCH/fiqa-work`).

```bash
bash scripts/reproduce_fiqa.sh download        # on a machine with internet
bash scripts/reproduce_fiqa.sh prune-select select prune-final import    # GPU, ~20 min on an A100
bash scripts/reproduce_fiqa.sh score evaluate crosscheck figures         # CPU, ~1 h on 16 cores
```

The committed FiQA results were produced with these commands and settings, laid out under
different paths. From a fresh clone, the CPU stages `select`, `evaluate`, `crosscheck`
and `figures` were re-run on the saved outputs and reproduce `results/fiqa/` exactly. The
GPU and scoring stages were not re-run.

## Configuration

`eval/configs/nfcorpus.yaml` holds every setting the eval pipeline uses.

- **Paths.** Every path is written as `${WORK_DIR}/...`.
  - `$VAR`, `${VAR}` and `~` expand when the config loads.
  - An unset variable is an error rather than a silent literal path.
  - `WORK_DIR` has no default inside the config. `scripts/reproduce_nfcorpus.sh`
    defaults it to `<repo>/work`. When running eval commands by hand, export it yourself.
- **Budget rule.** `budgets` lists the keep ratios. `budget_rule` is the ceil rule above
  (minimum 1).
- **Primary comparison.** `analysis.primary` names the one pre-registered comparison:
  apvp vs voronoi, 0.25, nDCG@10.
- **Statistics.** `analysis.bootstrap_samples` (10,000), `seed` (0) and `tie_tolerance`
  (1e-9) control the paired bootstrap and win/loss/tie counts.
- **Scoring.** `scoring.run_depth` (100) is how many documents each run file keeps per
  query. `sim_block_mb` changes only memory use and speed.

## File formats

All paths below are under `$WORK_DIR`.

### Inputs

| What | Where | Format |
|---|---|---|
| BEIR NFCorpus | `data/nfcorpus/` | `corpus.jsonl`, `queries.jsonl`, `qrels/{train,dev,test}.tsv` (header `query-id corpus-id score`; graded labels, 0 = judged non-relevant) |
| Query splits | `splits/nfcorpus/{test,train}_queries.txt` | one query ID per line. Test is the only set ever scored by eval; train is train ∪ dev, and eval fails if any ID is in both |

### pruning/ outputs (`apvp_out/`, `cache/`)

| File | Format |
|---|---|
| `cache/docs_<key>.npz` | `embs` float16 (all doc vectors concatenated), `ids` (token IDs), `offsets` |
| `cache/queries_<key>.npy` | float16, `(n_queries, 32, 128)` |
| `cache/doc_ids.json`, `cache/query_ids.json` | row order of the two caches |
| `apvp_out/keeps/nfcorpus/<method>/<ratio>.jsonl` | keep-files (below). APVP's are `apvp_eps<ε>_delta<δ>/` |
| `apvp_out/results.csv` | one row per method, params and ratio: dev/test nDCG@10, Recall@100 and intrinsic metrics |
| `apvp_out/per_query.npz` | key `method\|params json\|ratio\|split\|metric`, an array in sorted query-ID order. `evfrac\|<split>` is each query's share of relevant docs with training evidence |
| `apvp_out/summary.md`, `evidence_stats.json` | human-readable summary; training-evidence coverage |

### Eval inputs and outputs

**Embeddings** (`embeddings/nfcorpus/`), written by `eval/adapters/export_apvp.py`:

| File | Dtype | Shape | Meaning |
|---|---|---|---|
| `doc_ids.json` | — | `n_docs` | document IDs, in storage order |
| `doc_offsets.npy` | int64 | `n_docs + 1` | document `i` owns rows `doc_offsets[i]:doc_offsets[i+1]` |
| `doc_vectors.npy` | float16 | `(total_doc_tokens, 128)` | token vectors, L2-normalised |
| `doc_token_ids.npy` | int32 | `total_doc_tokens` | tokenizer ID of each vector |
| `query_ids.json` | — | `n_queries` | query IDs |
| `query_vectors.npy` | float16 | `(n_queries, 32, 128)` | L2-normalised |
| `query_mask.npy` | bool | `(n_queries, 32)` | positions that count in MaxSim (all True here: `[MASK]` augmentation is used, as in the pruning code) |

**Keep-files** (`keeps/nfcorpus/<method>/<ratio>.jsonl`): one JSON object per document,
with positions into that document's own vectors:

```json
{"doc_id": "MED-10", "keep": [0, 3, 7, 15]}
```

- Every document must appear.
- Positions must be unique and in range.
- The count must equal the budget rule.
- `score.py` validates all of this before scoring.

**Run files** (`runs/nfcorpus/<method>/<ratio>.tsv`): header `query-id corpus-id rank
score`.
- Each query has its top 100 documents, **plus** any document in the full model's top
  10, kept at its true rank.
- Equal scores are ordered by document ID ascending.
- A `<ratio>.stats.json` file beside each run records vectors kept and index bytes.

**`results/nfcorpus/per_query.csv`**: one row per method, budget and test query. Columns:
`dataset, method, budget, query_id, ndcg@10, mrr@10, recall@100, top10_overlap,
pair_reversal_rate, unjudged_frac@10`.

**`results/nfcorpus/summary.csv`**: one row per method and budget. It has:
- the means of the metrics above;
- `retention_ndcg@10`, which is mean pruned ÷ mean full, a ratio of means;
- vectors kept and index size;
- for every method, a paired comparison with Voronoi at the same budget, under the
  column prefix `vs_voronoi_<metric>_`: `mean_diff`, `ci_low`, `ci_high`, `wins`,
  `losses`, `ties`. A *win* is always the better outcome, so for pair reversals it means
  fewer reversals;
- `comparison_role`, either `primary` or `exploratory`.

**Metrics:**
- **nDCG@10, MRR@10, Recall@100** come from `ir_measures`, with graded nDCG. Queries
  without relevant judgments are dropped.
- **top10_overlap** is the share of the full model's top 10 that the run also has in
  its top 10.
- **pair_reversal_rate** is the fraction of the 45 pairs in the full model's top 10 that
  the run orders the other way.

## Results

### NFCorpus

Full write-up: [`results/nfcorpus/RESULTS.md`](results/nfcorpus/RESULTS.md). Raw numbers:
`results/nfcorpus/summary.csv` and `per_query.csv`.

**Primary comparison:** APVP vs Voronoi at 0.25, nDCG@10, 323 test queries.

| | nDCG@10 |
|---|---|
| Full ColBERT | 0.3441 |
| Voronoi, 25% of tokens | 0.3419 |
| APVP, 25% of tokens | 0.3443 |
| **APVP − Voronoi** | **+0.0024, 95% CI [−0.0016, +0.0064]**; 66 wins / 50 losses / 207 ties |

The result is **inconclusive**.
- The CI includes zero, so APVP isn't shown to be better.
- The CI's upper end exceeds the ±0.003 equivalence margin, so the methods can't be
  called equivalent either.

**All budgets (exploratory).** APVP − Voronoi:

| keep ratio | 0.03 | 0.05 | 0.1 | 0.15 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|---|---|---|
| Voronoi nDCG@10 | 0.2577 | 0.2942 | 0.3175 | 0.3283 | 0.3419 | 0.3424 | 0.3436 |
| APVP nDCG@10 | 0.2686 | 0.2942 | 0.3242 | 0.3358 | 0.3443 | 0.3426 | 0.3438 |
| nDCG@10 difference | +0.0109 | +0.0001 | +0.0067 | +0.0076 | +0.0024 | +0.0002 | +0.0002 |
| pair-reversal difference | −0.0119 | −0.0131 | −0.0154 | −0.0155 | −0.0216 | −0.0101 | −0.0011 |

- **nDCG@10:** no difference has a CI excluding zero.
- **Pair reversals:** APVP reverses fewer of the full model's top-10 pairs at every
  budget, and the CI excludes zero from 0.1 up. This measures faithfulness to the full
  model, not relevance.
- **Baselines:** first-k, IDF and random trail both methods, by a lot at small budgets.

![nDCG@10 vs keep ratio](results/nfcorpus/figures/ndcg_vs_budget.png)

![Pair reversal rate vs keep ratio](results/nfcorpus/figures/reversals_vs_budget.png)

**Two scorers agree.**
- The pruning code scores with GPU fp16 MaxSim; eval scores with CPU float32 and breaks
  ties by doc ID.
- Their test nDCG@10 agree within 0.002 for every method and budget (largest gap 0.0010).
- The differences come from exact score ties and fp16 rounding at the rank-10 cutoff.

**ε choices** (dev only):

| ratio | 0.03 | 0.05 | 0.1 | 0.15 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|---|---|---|
| ε | 0.2 | 0.1 | 0.1 | 0.1 | 0.1 | 0.2 | 0.2 |

At five of the seven ratios the dev margin over the runner-up is under 0.001.

**Evidence coverage (exploratory).** We wanted to compare test queries whose relevant
documents had training evidence against those that didn't. On NFCorpus that can't be
done:
- All 323 test queries have such evidence; training judgments cover 98.8% of the corpus.
- So there is no uncovered group to compare against.
- Details: [`results/nfcorpus/evidence_coverage.md`](results/nfcorpus/evidence_coverage.md).

### HotpotQA 1M

Full write-up: [`results/hotpotqa_1m/RESULTS.md`](results/hotpotqa_1m/RESULTS.md).

**Primary comparison:** APVP vs Voronoi at 0.25, nDCG@10, 1,900 test queries.

| | nDCG@10 |
|---|---|
| Full ColBERT | 0.7725 |
| Voronoi, 25% of tokens | 0.7077 |
| APVP, 25% of tokens | 0.7388 |
| **APVP − Voronoi** | **+0.0311, 95% CI [+0.0239, +0.0380]**; 426 wins / 206 losses / 1,268 ties |

**All budgets (exploratory).**

| keep ratio | 0.03 | 0.05 | 0.1 | 0.15 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|---|---|---|
| Voronoi nDCG@10 | 0.2113 | 0.3269 | 0.5125 | 0.6145 | 0.7077 | 0.7665 | 0.7723 |
| APVP nDCG@10 | 0.3472 | 0.4464 | 0.5917 | 0.6637 | 0.7388 | 0.7777 | 0.7741 |
| nDCG@10 difference | +0.1360 | +0.1195 | +0.0791 | +0.0492 | +0.0311 | +0.0112 | +0.0018 |

Every difference has a 95% CI above zero.

![nDCG@10 vs keep ratio, HotpotQA](results/hotpotqa_1m/figures/ndcg_vs_budget.png)

**Where the gain comes from.** At 0.25, queries with a relevant document that has
training queries (1,519) gain **+0.041 [+0.032, +0.049]**; the 381 queries without any
lose **−0.007 [−0.011, −0.003]** (3 wins, 34 losses). APVP prunes those queries' relevant
documents exactly as Voronoi does, so their loss comes from documents *with* training
queries ranking higher. In HotpotQA a document relevant to a training question is much
more likely to be relevant to a test question (59.5% of test-relevant documents vs 2.2%
of the corpus), so part of APVP's gain is that prior, not better token choice. Details:
[`results/hotpotqa_1m/evidence_coverage.md`](results/hotpotqa_1m/evidence_coverage.md).

**Two scorers agree** within 0.0001 nDCG@10 for every method and budget
([`results/hotpotqa_1m/crosscheck.md`](results/hotpotqa_1m/crosscheck.md)).

### FiQA

Full write-up: [`results/fiqa/RESULTS.md`](results/fiqa/RESULTS.md).

**Primary comparison:** APVP vs Voronoi at 0.25, nDCG@10, 648 test queries.

| | nDCG@10 |
|---|---|
| Full ColBERT | 0.3580 |
| Voronoi, 25% of tokens | 0.3295 |
| APVP, 25% of tokens | 0.3176 |
| **APVP − Voronoi** | **−0.0119, 95% CI [−0.0158, −0.0083]**; 13 wins / 94 losses / 541 ties |

**All budgets (exploratory).**

| keep ratio | 0.03 | 0.05 | 0.1 | 0.15 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|---|---|---|
| Voronoi nDCG@10 | 0.1692 | 0.2085 | 0.2773 | 0.2999 | 0.3295 | 0.3525 | 0.3571 |
| APVP nDCG@10 | 0.1295 | 0.1767 | 0.2531 | 0.2817 | 0.3176 | 0.3459 | 0.3565 |
| nDCG@10 difference | −0.0397 | −0.0318 | −0.0242 | −0.0182 | −0.0119 | −0.0066 | −0.0006 |

Every 95% CI is below zero up to 0.5; at 0.75 it reaches zero.

![nDCG@10 vs keep ratio, FiQA](results/fiqa/figures/ndcg_vs_budget.png)

**Why.** No FiQA test-relevant document has a training query, so APVP prunes them all
exactly as Voronoi does. Its protected documents, a quarter of the corpus, then outrank
them. On the training queries themselves APVP scores 0.4056 at 0.25, above the unpruned
model's 0.3552. Together with HotpotQA's uncovered queries, this suggests much of the
HotpotQA gain is a document prior.

**Two scorers agree** within 0.0002 nDCG@10 for every method and budget
([`results/fiqa/crosscheck.md`](results/fiqa/crosscheck.md)).

## Limitations

- **One dataset per regime.** NFCorpus has training queries for almost every document;
  HotpotQA for 2% of them, but for 60% of the documents its test queries need; FiQA for
  25% of them, but for none of the documents its test queries need. We did not vary
  coverage within a dataset.
- **The HotpotQA gain includes a prior.** APVP favours documents with training queries,
  and in HotpotQA those are disproportionately relevant. FiQA shows the cost of the same
  prior when they are not (see Results).
- **HotpotQA is a 1M-document subset** of 5.2M. On HotpotQA and FiQA only APVP, Voronoi
  and full ColBERT were scored.
- **SciFact was not used**: 300 test queries with about one relevant document each and no
  dev split ([`results/fiqa/RESULTS.md`](results/fiqa/RESULTS.md) has the numbers for all
  four BEIR datasets with training queries).
- **323 NFCorpus test queries.** That's enough for large effects, but not for differences of a
  few thousandths of nDCG, which is the size of every APVP-vs-Voronoi difference here.
- **Token pooling isn't graded.** It merges vectors, so there is no keep-file for the
  eval pipeline to score.
- **H is only a tie-breaker, and a placeholder.** These results test coverage-based
  protection, not the reward H.
- **ε tuning favours APVP slightly.** ε was tuned on dev for APVP; Voronoi has no setting
  to tune. Most ε choices were near-ties, so the advantage is likely small.
- **No multiple-comparison correction** in the exploratory analyses.

## Tests

```bash
(cd pruning && python -m pytest -q tests)    # 61 tests: algorithm vs reference implementation, baselines, encoding stub, HotpotQA subset and scorer
(cd eval && python -m pytest -q)             # 140 tests: every metric and validation rule, end-to-end on synthetic data
ruff check . && ruff format --check .        # eval/ and scripts/ (pruning/ keeps its original style)
```

## Team contributions

_To be filled in by the team._

| Member | Contributions |
|---|---|
| | |

## AI use

_To be filled in by the team._
