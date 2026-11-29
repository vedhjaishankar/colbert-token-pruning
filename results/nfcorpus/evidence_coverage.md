# Evidence-coverage breakdown, NFCorpus test (exploratory)

**Exploratory.** Not pre-registered; no correction for multiple comparisons.

A test query is *covered* if at least one of its relevant documents had APVP training
evidence: a relevant training query, so APVP built a non-empty protection set for it.
Coverage comes from apvp's saved `evfrac|test` (fraction of each query's
relevant documents with evidence). Differences are eval's test nDCG@10, APVP − Voronoi,
with eval's paired bootstrap (10000 resamples, seed 0) and
win/loss/tie (tie tolerance 1e-09).

**The split is degenerate on NFCorpus.** 323 of 323 test queries
are covered and 0 are not, so the covered group is the whole
test set and the uncovered group has nothing to measure. The training qrels touch
98.8% of the corpus (3,588 of 3,633 documents),
which leaves almost no room for uncovered queries.

As a supplementary cut (the only non-empty contrast available):
queries where **every** relevant document has evidence (315) vs
those where **some** relevant document lacks it (8; lowest coverage
0.60). 8 queries is far too few to read
anything into; their intervals are reported only for completeness.

| budget | group | queries | APVP − Voronoi | 95% CI | wins / losses / ties |
|---|---|---|---|---|---|
| 0.03 | any relevant doc has evidence | 323 | +0.0109 | [-0.0076, +0.0292] | 108 / 83 / 132 |
| 0.03 | no relevant doc has evidence | 0 | — | — | — |
| 0.03 | every relevant doc has evidence (supplementary) | 315 | +0.0126 | [-0.0063, +0.0311] | 106 / 81 / 128 |
| 0.03 | some relevant doc lacks evidence (supplementary) | 8 | -0.0562 | [-0.2162, +0.0633] | 2 / 2 / 4 |
| 0.05 | any relevant doc has evidence | 323 | +0.0001 | [-0.0159, +0.0154] | 90 / 95 / 138 |
| 0.05 | no relevant doc has evidence | 0 | — | — | — |
| 0.05 | every relevant doc has evidence (supplementary) | 315 | -0.0000 | [-0.0171, +0.0160] | 89 / 92 / 134 |
| 0.05 | some relevant doc lacks evidence (supplementary) | 8 | +0.0039 | [-0.0256, +0.0451] | 1 / 3 / 4 |
| 0.1 | any relevant doc has evidence | 323 | +0.0067 | [-0.0039, +0.0173] | 95 / 68 / 160 |
| 0.1 | no relevant doc has evidence | 0 | — | — | — |
| 0.1 | every relevant doc has evidence (supplementary) | 315 | +0.0063 | [-0.0047, +0.0171] | 92 / 67 / 156 |
| 0.1 | some relevant doc lacks evidence (supplementary) | 8 | +0.0220 | [-0.0115, +0.0588] | 3 / 1 / 4 |
| 0.15 | any relevant doc has evidence | 323 | +0.0076 | [-0.0005, +0.0157] | 88 / 65 / 170 |
| 0.15 | no relevant doc has evidence | 0 | — | — | — |
| 0.15 | every relevant doc has evidence (supplementary) | 315 | +0.0074 | [-0.0007, +0.0156] | 87 / 63 / 165 |
| 0.15 | some relevant doc lacks evidence (supplementary) | 8 | +0.0148 | [-0.0107, +0.0568] | 1 / 2 / 5 |
| 0.25 | any relevant doc has evidence | 323 | +0.0024 | [-0.0016, +0.0064] | 66 / 50 / 207 |
| 0.25 | no relevant doc has evidence | 0 | — | — | — |
| 0.25 | every relevant doc has evidence (supplementary) | 315 | +0.0023 | [-0.0018, +0.0065] | 64 / 50 / 201 |
| 0.25 | some relevant doc lacks evidence (supplementary) | 8 | +0.0054 | [+0.0000, +0.0150] | 2 / 0 / 6 |
| 0.5 | any relevant doc has evidence | 323 | +0.0002 | [-0.0016, +0.0022] | 25 / 25 / 273 |
| 0.5 | no relevant doc has evidence | 0 | — | — | — |
| 0.5 | every relevant doc has evidence (supplementary) | 315 | +0.0003 | [-0.0015, +0.0023] | 25 / 24 / 266 |
| 0.5 | some relevant doc lacks evidence (supplementary) | 8 | -0.0028 | [-0.0084, +0.0000] | 0 / 1 / 7 |
| 0.75 | any relevant doc has evidence | 323 | +0.0002 | [-0.0001, +0.0006] | 3 / 3 / 317 |
| 0.75 | no relevant doc has evidence | 0 | — | — | — |
| 0.75 | every relevant doc has evidence (supplementary) | 315 | +0.0002 | [-0.0001, +0.0006] | 3 / 3 / 309 |
| 0.75 | some relevant doc lacks evidence (supplementary) | 8 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 8 |

The covered-group rows equal the overall comparison in `summary.md` (checked by
`scripts/make_report.py`, which stops if they differ).
