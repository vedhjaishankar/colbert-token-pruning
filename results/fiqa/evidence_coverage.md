# Evidence-coverage breakdown, FiQA test (exploratory)

**Exploratory.** Not pre-registered; no correction for multiple comparisons.

A test query is *covered* if at least one of its relevant documents had APVP training
evidence: a relevant training query, so APVP built a non-empty protection set for it.
Coverage comes from apvp's saved `evfrac|test` (fraction of each query's
relevant documents with evidence). Differences are eval's test nDCG@10, APVP − Voronoi,
with eval's paired bootstrap (10000 resamples, seed 0) and
win/loss/tie (tie tolerance 1e-09).

0 of 648 test queries are covered and 648 are not. The training qrels
touch 24.6% of the corpus (14,166 of 57,638 documents),
so APVP prunes most documents exactly as Voronoi does (P = {}). An uncovered query's
relevant documents are pruned identically by both methods; any difference for it
comes from how *other* documents, the ones with evidence, now rank. The
supplementary rows split the covered group into queries where every relevant
document has evidence (0) and where only some do (0).

| budget | group | queries | APVP − Voronoi | 95% CI | wins / losses / ties |
|---|---|---|---|---|---|
| 0.03 | any relevant doc has evidence | 0 | — | — | — |
| 0.03 | no relevant doc has evidence | 648 | -0.0397 | [-0.0479, -0.0315] | 16 / 153 / 479 |
| 0.03 | every relevant doc has evidence (supplementary) | 0 | — | — | — |
| 0.03 | some relevant doc lacks evidence (supplementary) | 0 | — | — | — |
| 0.05 | any relevant doc has evidence | 0 | — | — | — |
| 0.05 | no relevant doc has evidence | 648 | -0.0318 | [-0.0386, -0.0252] | 19 / 153 / 476 |
| 0.05 | every relevant doc has evidence (supplementary) | 0 | — | — | — |
| 0.05 | some relevant doc lacks evidence (supplementary) | 0 | — | — | — |
| 0.1 | any relevant doc has evidence | 0 | — | — | — |
| 0.1 | no relevant doc has evidence | 648 | -0.0242 | [-0.0305, -0.0182] | 32 / 139 / 477 |
| 0.1 | every relevant doc has evidence (supplementary) | 0 | — | — | — |
| 0.1 | some relevant doc lacks evidence (supplementary) | 0 | — | — | — |
| 0.15 | any relevant doc has evidence | 0 | — | — | — |
| 0.15 | no relevant doc has evidence | 648 | -0.0182 | [-0.0237, -0.0128] | 25 / 131 / 492 |
| 0.15 | every relevant doc has evidence (supplementary) | 0 | — | — | — |
| 0.15 | some relevant doc lacks evidence (supplementary) | 0 | — | — | — |
| 0.25 | any relevant doc has evidence | 0 | — | — | — |
| 0.25 | no relevant doc has evidence | 648 | -0.0119 | [-0.0158, -0.0083] | 13 / 94 / 541 |
| 0.25 | every relevant doc has evidence (supplementary) | 0 | — | — | — |
| 0.25 | some relevant doc lacks evidence (supplementary) | 0 | — | — | — |
| 0.5 | any relevant doc has evidence | 0 | — | — | — |
| 0.5 | no relevant doc has evidence | 648 | -0.0066 | [-0.0096, -0.0040] | 2 / 57 / 589 |
| 0.5 | every relevant doc has evidence (supplementary) | 0 | — | — | — |
| 0.5 | some relevant doc lacks evidence (supplementary) | 0 | — | — | — |
| 0.75 | any relevant doc has evidence | 0 | — | — | — |
| 0.75 | no relevant doc has evidence | 648 | -0.0006 | [-0.0016, +0.0000] | 2 / 9 / 637 |
| 0.75 | every relevant doc has evidence (supplementary) | 0 | — | — | — |
| 0.75 | some relevant doc lacks evidence (supplementary) | 0 | — | — | — |

The same computation over all test queries reproduces the overall comparison in
`summary.csv` exactly (checked by `scripts/make_report.py`, which stops if not).
