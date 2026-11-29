# Relevance-informed token pruning for ColBERT

CSCE 670 group project. We prune ColBERTv2's per-token document vectors and ask whether
using training queries to decide *which* tokens to keep beats a strong query-agnostic
method, Voronoi Pruning, at the same storage budget. Everything here (the pruning code,
the evaluation pipeline, the exact commands, and the results) reproduces the reported
numbers on BEIR NFCorpus.

**Result in one line:** at 25% of tokens, APVP − Voronoi = **+0.0024 nDCG@10, 95% CI
[−0.0016, +0.0064]** on 323 test queries. That's inconclusive. Both pruned methods match
full ColBERT (0.3441) at that budget. See [Results](#results).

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

The splits don't overlap. Model: `lightonai/colbertv2.0` through PyLate 1.6.0, with
32-token queries (with `[MASK]` augmentation) and documents of up to 300 tokens.

## Repository layout

```
pruning/                  APVP, Voronoi and baseline pruning; encoding; its own scoring
  apvp/                   core.py (the algorithm), run.py (experiment runner), ...
  tests/                  51 tests, including a line-by-line reference implementation check
  README.md               how the proposal's notation maps to the code
eval/                     method-agnostic evaluation pipeline
  evalkit/                shared library: config, validation, scoring, metrics, analysis
  adapters/export_apvp.py converts pruning/'s encoding caches to eval's embeddings format
  make_baselines.py, score.py, evaluate.py, analyze.py
  scripts/                check_embeddings.py, make_demo_corpus.py (lexical stand-in corpus)
  configs/                nfcorpus.yaml (used), scifact.yaml (template)
  tests/                  140 tests on a tiny synthetic dataset
scripts/
  reproduce_nfcorpus.sh   download → prune → select ε → import → eval → cross-check → figures
  make_splits.py          query split files from BEIR qrels
  select_epsilon.py       dev-only ε choice
  crosscheck_apvp.py      eval vs pruning/'s own test nDCG@10
  make_report.py          figures and the evidence-coverage table
results/nfcorpus/         summary.csv, per_query.csv, RESULTS.md, figures/
docs/                     epsilon_selection.md, running_on_grace.md
requirements.txt          every package, pinned
```

## Install

The code needs Python 3.11 on Linux x86_64. A GPU is advised for encoding; everything
else runs on CPU.

```bash
git clone git@github.com:vedhjaishankar/colbert-token-pruning.git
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

## Limitations

- **One dataset.** NFCorpus is small and medical, with very dense training judgments, so
  APVP's mechanism is active for almost every document. These results don't show how
  APVP behaves where most documents have no training queries.
- **323 test queries.** That's enough for large effects, but not for differences of a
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
(cd pruning && python -m pytest -q tests)    # 51 tests: algorithm vs reference implementation, baselines, encoding stub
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
