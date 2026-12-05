# FiQA results: APVP vs Voronoi pruning where protection cannot help

ColBERTv2 (`lightonai/colbertv2.0`) on the full BEIR FiQA-2018 corpus (57,638 documents),
scored on all 648 test queries. Same pipeline, model and settings as the HotpotQA run;
only APVP, Voronoi and the unpruned model were run. Everything was scored by our eval
pipeline, and the pruning code's own numbers agree within 0.0002 nDCG@10 for every method
and budget ([`crosscheck.md`](crosscheck.md)).

## Why FiQA

APVP needs training queries as evidence, so we looked at the four BEIR datasets that have
them. "Covered" means relevant to at least one training query:

| | NFCorpus | HotpotQA | SciFact | FiQA |
|---|---|---|---|---|
| corpus documents | 3,633 | 5,233,329 | 5,183 | 57,638 |
| test / dev / train queries | 323 / 324 / 2,590 | 7,405 / 5,447 / 85,000 | 300 / none / 809 | 648 / 500 / 5,500 |
| relevant documents per test query | 38.2 | 2.0 | 1.13 | 2.63 |
| corpus covered by training queries | 98.8% | 1.9% | 10.9% | 24.6% |
| test-relevant documents covered | 99.6% | 58.1% | 64.0% | **0%** |
| test queries with a covered relevant document | 100% | 79.9% | 65.3% | **0%** |

- NFCorpus and HotpotQA were run first.
- **FiQA is the opposite extreme to HotpotQA.** None of its test-relevant (or
  dev-relevant) documents has a training query, while a quarter of the corpus does.
  - APVP therefore prunes every test-relevant document exactly as Voronoi does.
  - It protects only distractors, so FiQA measures what protection costs when it cannot
    help.
- **SciFact was not run.** It has only 300 test queries with about one relevant document
  each, and no dev split. Choosing ε would use up part of the 809 training queries that
  are also APVP's evidence.

**ε.** Chosen once, on dev, at keep ratio 0.25 only, and reused at every ratio: ε = 0.2.
- Dev nDCG@10 was 0.3135 / 0.3171 / 0.3214 for ε = 0.05 / 0.1 / 0.2.
- All three are below Voronoi's 0.3358 ([`epsilon_selection.md`](epsilon_selection.md)).

## Main result: APVP is worse

The pre-registered comparison, **APVP vs Voronoi at keep ratio 0.25, nDCG@10**:

| | nDCG@10 |
|---|---|
| Full ColBERT (no pruning) | 0.3580 |
| Voronoi, 25% of tokens | 0.3295 |
| APVP, 25% of tokens | 0.3176 |
| **APVP − Voronoi** | **−0.0119, 95% CI [−0.0158, −0.0083]** |

- APVP wins on 13 queries, loses on 94 and ties on 541 (paired bootstrap over queries,
  10,000 resamples, seed 0).
- The interval lies wholly below the −0.003 equivalence margin.
- At 25% of the tokens APVP keeps 88.7% of full ColBERT's nDCG@10; Voronoi keeps 92.0%.

## Other keep ratios (exploratory)

| keep ratio | Voronoi | APVP | APVP − Voronoi | 95% CI | wins / losses / ties |
|---|---|---|---|---|---|
| 0.03 | 0.1692 | 0.1295 | −0.0397 | [−0.0479, −0.0315] | 16 / 153 / 479 |
| 0.05 | 0.2085 | 0.1767 | −0.0318 | [−0.0386, −0.0252] | 19 / 153 / 476 |
| 0.1 | 0.2773 | 0.2531 | −0.0242 | [−0.0305, −0.0182] | 32 / 139 / 477 |
| 0.15 | 0.2999 | 0.2817 | −0.0182 | [−0.0237, −0.0128] | 25 / 131 / 492 |
| **0.25 (primary)** | 0.3295 | 0.3176 | −0.0119 | [−0.0158, −0.0083] | 13 / 94 / 541 |
| 0.5 | 0.3525 | 0.3459 | −0.0066 | [−0.0096, −0.0040] | 2 / 57 / 589 |
| 0.75 | 0.3571 | 0.3565 | −0.0006 | [−0.0016, +0.0000] | 2 / 9 / 637 |

- **APVP is behind at every ratio, by most at small budgets.** This mirrors HotpotQA, where
  its gain was largest at small budgets.
- **Pair reversals** of the full model's top 10: APVP reverses slightly more pairs from
  0.03 to 0.1 (by 0.006 to 0.014), and the two differ by at most 0.002 from 0.15 up.

![nDCG@10 vs keep ratio](figures/ndcg_vs_budget.png)

![Pair reversal rate vs keep ratio](figures/reversals_vs_budget.png)

## Why APVP loses (exploratory)

**Every test query is uncovered.** So the evidence-coverage breakdown
([`evidence_coverage.md`](evidence_coverage.md)) has a single group equal to the overall
comparison. The only way a FiQA query can lose is that a protected document, one relevant
to some training question, now outranks its relevant documents.

**The training queries show the other side.** The pruning code also scores 300 of the
training queries that built the protection sets. This is in-sample, an upper bound and
not a test result:

| keep ratio | 0.03 | 0.25 |
|---|---|---|
| APVP | 0.5936 | 0.4056 |
| Voronoi | 0.1702 | 0.3199 |
| unpruned ColBERT | 0.3552 | 0.3552 |

APVP scores far above even the unpruned model on queries it has seen, and below Voronoi
on queries it hasn't. Protection makes protected documents easier to retrieve for any
query.

**What this means.**
- HotpotQA's 381 uncovered queries already lost −0.007 at 0.25.
- Together with that, FiQA makes it likely that much of APVP's HotpotQA gain is a
  document prior: documents relevant to a training question are favoured. That pays off
  only when test queries want those same documents.

## Limitations

- **One dataset per regime.** The size of the loss probably depends on FiQA's 25%
  protected share; we have not varied it.
- **Only APVP, Voronoi and full** were scored.
- **One ε for all ratios,** chosen at 0.25 from the HotpotQA grid.
- **Not re-run from a fresh clone.** These numbers come from `scripts/reproduce_fiqa.sh`
  with identical commands and settings, but laid out under different paths. Its CPU stages
  (`select`, `evaluate`, `crosscheck`, `figures`) were re-run from a fresh clone on the
  saved outputs and reproduce these files exactly. The GPU and scoring stages (unchanged
  repository code) were not re-run.
- **No multiple-comparison correction** in the exploratory analyses.

## Reproduce

`bash scripts/reproduce_fiqa.sh` (see the README's FiQA section and
`docs/running_on_grace.md`). The run used one A100 for 21 minutes and 16 CPU cores for
61 minutes, about 40 SUs on Grace.
