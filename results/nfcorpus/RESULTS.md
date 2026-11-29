# NFCorpus results: APVP vs Voronoi pruning

ColBERTv2 (`lightonai/colbertv2.0`) on BEIR NFCorpus: 3,633 documents, scored on the
323 BEIR test queries. Every method keeps the same number of tokens per document
("keep ratio"). Everything was scored by our eval pipeline, and the pruning code's own
numbers agree within 0.002 for every method and budget (see the cross-check in the
top-level README).

## Main result: inconclusive

The proposal fixed one comparison in advance: **APVP vs Voronoi at keep ratio 0.25,
nDCG@10**.

| | nDCG@10 |
|---|---|
| Full ColBERT (no pruning) | 0.3441 |
| Voronoi, 25% of tokens | 0.3419 |
| APVP, 25% of tokens | 0.3443 |
| **APVP − Voronoi** | **+0.0024, 95% CI [−0.0016, +0.0064]** |

APVP wins on 66 queries, loses on 50 and ties on 207. The confidence interval is a
paired bootstrap over queries (10,000 resamples, seed 0).

In plain terms: APVP scored a little higher, but we can't tell whether it is
better, the same, or slightly worse.
- **Not shown to be better:** the interval includes zero.
- **Not shown to be equivalent:** the interval's upper end (+0.0064) goes past the
  ±0.003 equivalence margin, so we can't call the two methods equivalent either.
- The interval's lower end (−0.0016) is inside the margin, so a meaningful *loss*
  doesn't look likely. But we didn't plan a non-inferiority test, so treat that as
  an observation, not a finding.

Both pruned methods keep essentially all of the full model's quality at 25% of the
tokens. APVP's retention is 1.001, meaning it nudges just past the full model,
which is within noise.

## Other keep ratios (exploratory)

These weren't pre-registered, and with seven budgets some chance "hits" are
expected. Read them as hints, not results.

| keep ratio | Voronoi | APVP | APVP − Voronoi | 95% CI | wins / losses / ties |
|---|---|---|---|---|---|
| 0.03 | 0.2577 | 0.2686 | +0.0109 | [−0.0076, +0.0292] | 108 / 83 / 132 |
| 0.05 | 0.2942 | 0.2942 | +0.0001 | [−0.0159, +0.0154] | 90 / 95 / 138 |
| 0.1 | 0.3175 | 0.3242 | +0.0067 | [−0.0039, +0.0173] | 95 / 68 / 160 |
| 0.15 | 0.3283 | 0.3358 | +0.0076 | [−0.0005, +0.0157] | 88 / 65 / 170 |
| **0.25 (primary)** | 0.3419 | 0.3443 | +0.0024 | [−0.0016, +0.0064] | 66 / 50 / 207 |
| 0.5 | 0.3424 | 0.3426 | +0.0002 | [−0.0016, +0.0022] | 25 / 25 / 273 |
| 0.75 | 0.3436 | 0.3438 | +0.0002 | [−0.0001, +0.0006] | 3 / 3 / 317 |

- **nDCG@10:**
  - APVP's point estimate is at least as high as Voronoi's at every ratio, and the
    gaps are biggest at the small ratios (0.03 to 0.15).
  - No interval excludes zero. The closest is 0.15, whose interval runs from
    −0.0005 to +0.0157.
  - From 0.25 up, both methods match the full model.
- **Pair reversals** (how often a pruned method swaps the order of two documents
  in the full model's top 10; lower is better):
  - APVP reverses fewer pairs than Voronoi at every ratio.
  - The interval excludes zero from 0.1 up. At 0.25: −0.0216, 95% CI
    [−0.0290, −0.0143], 171 wins / 88 losses.
  - So APVP stays closer to the full model's *ranking*, even where nDCG can't tell
    the two apart.
  - This measures faithfulness to the full model's top 10, not relevance, and it is
    exploratory like everything in this section.
- On point estimates, both APVP and Voronoi score above every simple baseline
  (first-k, IDF, random) on both metrics at every ratio. The gap is large at small
  ratios and nearly gone on nDCG@10 by 0.75.

![nDCG@10 vs keep ratio](figures/ndcg_vs_budget.png)

![Pair reversal rate vs keep ratio](figures/reversals_vs_budget.png)

How to read the figures:
- The shaded bands are 95% bootstrap intervals for each method's own mean. They
  overlap heavily because queries vary a lot in difficulty.
- The APVP-vs-Voronoi question is answered by the *paired* intervals in the tables
  above, not by whether the bands overlap.
- The pruning code's own first-k and IDF keep-files are byte-identical to the eval
  pipeline's, so each appears once.
- "Random" is the per-query average of the eval pipeline's three random seeds.
  The pruning code's own random baseline is a fourth seed, in line with the others,
  and isn't drawn.

## All methods

nDCG@10 (higher is better):

| nDCG@10 | 0.03 | 0.05 | 0.1 | 0.15 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|---|---|---|
| APVP | 0.2686 | 0.2942 | 0.3242 | 0.3358 | 0.3443 | 0.3426 | 0.3438 |
| Voronoi | 0.2577 | 0.2942 | 0.3175 | 0.3283 | 0.3419 | 0.3424 | 0.3436 |
| first-k | 0.2088 | 0.2450 | 0.2803 | 0.2987 | 0.3170 | 0.3354 | 0.3416 |
| IDF | 0.1373 | 0.1829 | 0.2296 | 0.2648 | 0.3020 | 0.3316 | 0.3427 |
| random, seed 0 | 0.1689 | 0.1936 | 0.2308 | 0.2545 | 0.3024 | 0.3205 | 0.3340 |
| random, seed 1 | 0.1561 | 0.1976 | 0.2444 | 0.2692 | 0.2927 | 0.3254 | 0.3373 |
| random, seed 2 | 0.1601 | 0.2004 | 0.2391 | 0.2610 | 0.2880 | 0.3231 | 0.3362 |

Full ColBERT: 0.3441.

Retention, i.e. mean pruned nDCG@10 divided by mean full nDCG@10 (higher is better):

| Retention | 0.03 | 0.05 | 0.1 | 0.15 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|---|---|---|
| APVP | 0.781 | 0.855 | 0.942 | 0.976 | 1.001 | 0.996 | 0.999 |
| Voronoi | 0.749 | 0.855 | 0.923 | 0.954 | 0.994 | 0.995 | 0.999 |
| first-k | 0.607 | 0.712 | 0.815 | 0.868 | 0.921 | 0.975 | 0.993 |
| IDF | 0.399 | 0.532 | 0.667 | 0.770 | 0.878 | 0.964 | 0.996 |
| random, seed 0 | 0.491 | 0.563 | 0.671 | 0.740 | 0.879 | 0.932 | 0.971 |
| random, seed 1 | 0.454 | 0.574 | 0.710 | 0.782 | 0.851 | 0.946 | 0.980 |
| random, seed 2 | 0.465 | 0.583 | 0.695 | 0.759 | 0.837 | 0.939 | 0.977 |

Pair reversal rate against the full model's top 10 (lower is better; the full model
is 0 by definition):

| Pair reversal rate | 0.03 | 0.05 | 0.1 | 0.15 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|---|---|---|
| APVP | 0.376 | 0.340 | 0.272 | 0.215 | 0.136 | 0.045 | 0.008 |
| Voronoi | 0.388 | 0.353 | 0.287 | 0.230 | 0.158 | 0.055 | 0.010 |
| first-k | 0.413 | 0.384 | 0.326 | 0.293 | 0.242 | 0.169 | 0.084 |
| IDF | 0.421 | 0.397 | 0.356 | 0.326 | 0.287 | 0.180 | 0.068 |
| random, seed 0 | 0.451 | 0.431 | 0.413 | 0.390 | 0.345 | 0.234 | 0.138 |
| random, seed 1 | 0.450 | 0.425 | 0.403 | 0.384 | 0.358 | 0.243 | 0.142 |
| random, seed 2 | 0.451 | 0.429 | 0.417 | 0.395 | 0.348 | 0.251 | 0.135 |

## Does APVP help more where it had training data? (exploratory)

APVP protects tokens in a document using the training queries judged relevant to
it. A document with no such training queries gets no protection, so APVP falls back
to plain Voronoi pruning for it. We asked whether APVP's advantage depends on
whether a test query's relevant documents had that training evidence.

**On NFCorpus, the question can't be answered.**
- All 323 test queries have at least one relevant document with training evidence;
  none have zero.
- That's because NFCorpus's training judgments touch 98.8% of the corpus (3,588 of
  3,633 documents).
- So the "had evidence" group is the whole test set, and its numbers are the main
  table above.

As the only non-empty split, the breakdown also compares:
- 315 queries where *every* relevant document had evidence;
- 8 queries where *some* relevant document didn't.

Eight queries is far too few to conclude anything. Details and the full table are
in [`evidence_coverage.md`](evidence_coverage.md) (data:
[`evidence_coverage.csv`](evidence_coverage.csv)). This needs a dataset whose
training judgments cover less of the corpus.

## How APVP's ε was chosen

APVP has a setting ε, its coverage tolerance. For each keep ratio we tried 0.05,
0.1 and 0.2 and picked the best by **dev-set** nDCG@10. The test set was never used
for this. The choice was recorded and committed before any test scoring
([`docs/epsilon_selection.md`](../../docs/epsilon_selection.md)). δ = 0.05 and k = 3 were held fixed.

| keep ratio | 0.03 | 0.05 | 0.1 | 0.15 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|---|---|---|
| chosen ε | 0.2 | 0.1 | 0.1 | 0.1 | 0.1 | 0.2 | 0.2 |
| dev margin over the next-best ε | +0.0005 | +0.0004 | +0.0031 | +0.0004 | +0.0017 | +0.0001 | +0.0001 |

**Most choices are close calls.** At five of the seven ratios (0.03, 0.05, 0.15,
0.5 and 0.75), the winning ε beat the runner-up by under 0.001 on dev. That's
within the noise, so at those ratios ε barely matters and the pick is close to
arbitrary. The primary ratio, 0.25, is one of the clearer choices (+0.0017).

## Limitations

- **One dataset.** NFCorpus is small and medical, with very dense training
  judgments. Nothing here says how APVP behaves elsewhere, especially on corpora
  where most documents have no training queries.
- **323 test queries.** That's enough to see large effects but not differences of a
  few thousandths of nDCG, which is the size of everything between APVP and Voronoi.
- **Token pooling wasn't graded.** The pruning code ran it, but pooling merges token
  vectors instead of dropping some of them, so there's no keep-file for our
  pipeline to score. Its numbers exist only in the pruning code's own output.
- **The reward H acts only as a tie-breaker.**
  - APVP's greedy protection step picks tokens by coverage gain.
  - H, the gap-weighted reward, is consulted only when several tokens have exactly
    equal gain (`apvp/core.py:139`).
  - So these results test coverage-based protection, not H itself.
- **Exploratory analyses aren't corrected for multiple comparisons.**
- **ε was tuned on dev at every budget, Voronoi has no setting to tune.** Most ε
  picks were near-ties, so the advantage this gives APVP is probably small, but it
  isn't zero.

## Reproducing

- **Data in this folder:** `summary.csv` (one row per method and budget) and
  `per_query.csv` (one row per method, budget and test query) are the eval pipeline's
  outputs from the full run. The figures' plotted values are in `figures/*.csv`.
- **The whole run:** `bash scripts/reproduce_nfcorpus.sh`, from data download to these
  figures. The top-level README lists every stage and its exact command.
- **These figures and the coverage table** come from `scripts/make_report.py`. It reads
  only existing outputs and checks that its overall numbers match `summary.csv` exactly.
