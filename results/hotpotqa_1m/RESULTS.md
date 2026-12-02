# HotpotQA results: APVP vs Voronoi pruning on a 1M-document subset

ColBERTv2 (`lightonai/colbertv2.0`) on a stratified 1,000,000-document subset of BEIR
HotpotQA, scored on 1,900 test queries. Same pipeline, model and settings as NFCorpus;
only APVP, Voronoi and the unpruned model were run. Everything was scored by our eval
pipeline, and the pruning code's own numbers agree within 0.0001 nDCG@10 for every method
and budget ([`crosscheck.md`](crosscheck.md)).

## Why HotpotQA

On NFCorpus, 98.8% of documents have a training query, so APVP protects tokens in almost
every document and we could not see what happens elsewhere. HotpotQA is the opposite:
only **1.9%** of its 5.2M documents have a training query, while **58%** of the documents
relevant to test queries do. Each HotpotQA question has two relevant documents, so a test
query has 0, 1 or 2 relevant documents with evidence.

## The subset

The full corpus is too large for exact brute-force MaxSim on our budget, so
`scripts/build_hotpotqa_subset.py` draws a subset (seed 0). The build fails unless all
four checks hold:

- **Queries.** 1,900 test and 1,000 dev queries, sampled separately and stratified by how
  many of their relevant documents have evidence (0 / 1 / 2: 20% / 40% / 40%, each
  stratum within one query of its exact share of the full split).
- **Documents.** Every relevant document of the sampled test and dev queries (5,636), then
  random documents from one fixed seeded order until 1,000,000. Of the random ones,
  1.88% have evidence, against 1.87% in the full corpus outside the required documents.
- **Evidence.** Every training query with a relevant document in the subset is kept
  (34,752), with its judgments restricted to kept documents. So each kept document has
  exactly the training queries it has in the full dataset.
- **Result.** 2.2% of the subset has evidence (22,056 documents); 59.5% of the
  test-relevant documents do.

[`subset_manifest.json`](subset_manifest.json) records the sizes, strata, evidence
statistics and SHA-256 digests of every ID list; [`test_queries.txt`](test_queries.txt)
and [`dev_queries.txt`](dev_queries.txt) are the sampled queries.

**ε.** Chosen once, on dev, at keep ratio 0.25 only, and reused at every ratio:
ε = 0.1. Dev nDCG@10 was 0.7252 / 0.7259 / 0.7256 for ε = 0.05 / 0.1 / 0.2, so the choice
barely matters ([`epsilon_selection.md`](epsilon_selection.md)).

## Main result: APVP is better

The pre-registered comparison, **APVP vs Voronoi at keep ratio 0.25, nDCG@10**:

| | nDCG@10 |
|---|---|
| Full ColBERT (no pruning) | 0.7725 |
| Voronoi, 25% of tokens | 0.7077 |
| APVP, 25% of tokens | 0.7388 |
| **APVP − Voronoi** | **+0.0311, 95% CI [+0.0239, +0.0380]** |

APVP wins on 426 queries, loses on 206 and ties on 1,268 (paired bootstrap over queries,
10,000 resamples, seed 0). The interval excludes zero and lies wholly outside the ±0.003
equivalence margin. At 25% of the tokens APVP keeps 95.6% of full ColBERT's nDCG@10;
Voronoi keeps 91.6%.

## Other keep ratios (exploratory)

| keep ratio | Voronoi | APVP | APVP − Voronoi | 95% CI | wins / losses / ties |
|---|---|---|---|---|---|
| 0.03 | 0.2113 | 0.3472 | +0.1360 | [+0.1220, +0.1501] | 671 / 244 / 985 |
| 0.05 | 0.3269 | 0.4464 | +0.1195 | [+0.1053, +0.1340] | 673 / 324 / 903 |
| 0.1 | 0.5125 | 0.5917 | +0.0791 | [+0.0673, +0.0913] | 610 / 327 / 963 |
| 0.15 | 0.6145 | 0.6637 | +0.0492 | [+0.0398, +0.0588] | 509 / 302 / 1,089 |
| **0.25 (primary)** | 0.7077 | 0.7388 | +0.0311 | [+0.0239, +0.0380] | 426 / 206 / 1,268 |
| 0.5 | 0.7665 | 0.7777 | +0.0112 | [+0.0082, +0.0142] | 226 / 86 / 1,588 |
| 0.75 | 0.7723 | 0.7741 | +0.0018 | [+0.0008, +0.0028] | 56 / 22 / 1,822 |

- APVP is ahead at every ratio, and the gap grows as the budget shrinks: at 3% of the
  tokens APVP keeps 45% of full ColBERT's nDCG@10, Voronoi 27%.
- At 0.5 APVP slightly exceeds the unpruned model (0.7777 vs 0.7725).
- **Pair reversals** of the full model's top 10 differ little: APVP reverses fewer pairs
  from 0.03 to 0.15 (by 0.004 to 0.023) and the two differ by at most 0.002 from 0.25 up.
  Unlike NFCorpus, the gain here is in relevance, not faithfulness.

![nDCG@10 vs keep ratio](figures/ndcg_vs_budget.png)

![Pair reversal rate vs keep ratio](figures/reversals_vs_budget.png)

## Where the gain comes from (exploratory)

Splitting test queries by whether any of their relevant documents has training evidence
([`evidence_coverage.md`](evidence_coverage.md)):

| keep ratio | covered (1,519 queries) | uncovered (381 queries) |
|---|---|---|
| 0.03 | +0.1767 [+0.1603, +0.1937] | −0.0265 [−0.0350, −0.0187] |
| 0.1 | +0.1058 [+0.0913, +0.1206] | −0.0271 [−0.0355, −0.0196] |
| 0.25 | +0.0406 [+0.0318, +0.0492] | −0.0068 [−0.0109, −0.0033] |
| 0.5 | +0.0144 [+0.0108, +0.0180] | −0.0018 [−0.0034, −0.0006] |

- **All the gain is on covered queries,** and it is largest where *both* relevant
  documents have evidence (+0.067 at 0.25, against +0.014 where only one does).
- **Uncovered queries get slightly worse.** At 0.25 they have 3 wins and 34 losses. APVP
  prunes their relevant documents exactly as Voronoi does, so the loss can only come from
  other documents, the ones with evidence, now outranking them.

**What this means.** APVP's protected tokens make documents with training queries easier
to retrieve. Part of the measured gain is therefore a prior: in HotpotQA a document that
was relevant to a training question is far more likely (59.5% vs 2.2%) to be relevant to
a test question. Our data can't separate "APVP keeps better tokens" from "APVP favours
documents that were relevant before". Both help here, and the second would not carry
over to a collection whose test queries target unseen documents.

## Limitations

- **A subset, not the full corpus.** 1M of 5.2M documents. With the full corpus each query
  faces about five times as many distractors, and absolute nDCG@10 would be lower.
- **The evidence prior** (above) inflates APVP's advantage relative to a setting where
  relevant documents rarely have training queries.
- **Only APVP, Voronoi and full** were scored; the first-k, IDF and random baselines were
  not run on HotpotQA.
- **One ε for all ratios,** chosen at 0.25. NFCorpus chose ε per ratio. Dev differences
  between ε values were under 0.001, so this matters little.
- **No multiple-comparison correction** in the exploratory analyses.

## Reproduce

See the README (HotpotQA section) and `docs/running_on_grace.md`. The run used about
520 SUs and about 13 h of wall clock on Grace.
