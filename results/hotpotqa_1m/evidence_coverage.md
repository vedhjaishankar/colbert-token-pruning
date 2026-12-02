# Evidence-coverage breakdown, HotpotQA 1M test (exploratory)

**Exploratory.** Not pre-registered; no correction for multiple comparisons.

A test query is *covered* if at least one of its relevant documents had APVP training
evidence: a relevant training query, so APVP built a non-empty protection set for it.
Coverage comes from apvp's saved `evfrac|test` (fraction of each query's
relevant documents with evidence). Differences are eval's test nDCG@10, APVP − Voronoi,
with eval's paired bootstrap (10000 resamples, seed 0) and
win/loss/tie (tie tolerance 1e-09).

1519 of 1900 test queries are covered and 381 are not. The training qrels
touch 2.2% of the corpus (22,056 of 1,000,000 documents),
so APVP prunes most documents exactly as Voronoi does (P = {}). An uncovered query's
relevant documents are pruned identically by both methods; any difference for it
comes from how *other* documents, the ones with evidence, now rank. The
supplementary rows split the covered group into queries where every relevant
document has evidence (762) and where only some do (757).

| budget | group | queries | APVP − Voronoi | 95% CI | wins / losses / ties |
|---|---|---|---|---|---|
| 0.03 | any relevant doc has evidence | 1519 | +0.1767 | [+0.1603, +0.1937] | 668 / 187 / 664 |
| 0.03 | no relevant doc has evidence | 381 | -0.0265 | [-0.0350, -0.0187] | 3 / 57 / 321 |
| 0.03 | every relevant doc has evidence (supplementary) | 762 | +0.2927 | [+0.2664, +0.3200] | 476 / 82 / 204 |
| 0.03 | some relevant doc lacks evidence (supplementary) | 757 | +0.0600 | [+0.0438, +0.0760] | 192 / 105 / 460 |
| 0.05 | any relevant doc has evidence | 1519 | +0.1593 | [+0.1424, +0.1767] | 669 / 235 / 615 |
| 0.05 | no relevant doc has evidence | 381 | -0.0394 | [-0.0490, -0.0303] | 4 / 89 / 288 |
| 0.05 | every relevant doc has evidence (supplementary) | 762 | +0.2723 | [+0.2449, +0.2995] | 478 / 93 / 191 |
| 0.05 | some relevant doc lacks evidence (supplementary) | 757 | +0.0457 | [+0.0298, +0.0620] | 191 / 142 / 424 |
| 0.1 | any relevant doc has evidence | 1519 | +0.1058 | [+0.0913, +0.1206] | 607 / 259 / 653 |
| 0.1 | no relevant doc has evidence | 381 | -0.0271 | [-0.0355, -0.0196] | 3 / 68 / 310 |
| 0.1 | every relevant doc has evidence (supplementary) | 762 | +0.1871 | [+0.1637, +0.2107] | 423 / 105 / 234 |
| 0.1 | some relevant doc lacks evidence (supplementary) | 757 | +0.0239 | [+0.0088, +0.0387] | 184 / 154 / 419 |
| 0.15 | any relevant doc has evidence | 1519 | +0.0657 | [+0.0541, +0.0776] | 504 / 247 / 768 |
| 0.15 | no relevant doc has evidence | 381 | -0.0166 | [-0.0229, -0.0108] | 5 / 55 / 321 |
| 0.15 | every relevant doc has evidence (supplementary) | 762 | +0.1164 | [+0.0973, +0.1350] | 349 / 99 / 314 |
| 0.15 | some relevant doc lacks evidence (supplementary) | 757 | +0.0147 | [+0.0020, +0.0277] | 155 / 148 / 454 |
| 0.25 | any relevant doc has evidence | 1519 | +0.0406 | [+0.0318, +0.0492] | 423 / 172 / 924 |
| 0.25 | no relevant doc has evidence | 381 | -0.0068 | [-0.0109, -0.0033] | 3 / 34 / 344 |
| 0.25 | every relevant doc has evidence (supplementary) | 762 | +0.0668 | [+0.0523, +0.0808] | 289 / 83 / 390 |
| 0.25 | some relevant doc lacks evidence (supplementary) | 757 | +0.0142 | [+0.0051, +0.0233] | 134 / 89 / 534 |
| 0.5 | any relevant doc has evidence | 1519 | +0.0144 | [+0.0108, +0.0180] | 226 / 73 / 1220 |
| 0.5 | no relevant doc has evidence | 381 | -0.0018 | [-0.0034, -0.0006] | 0 / 13 / 368 |
| 0.5 | every relevant doc has evidence (supplementary) | 762 | +0.0245 | [+0.0185, +0.0307] | 160 / 39 / 563 |
| 0.5 | some relevant doc lacks evidence (supplementary) | 757 | +0.0043 | [+0.0006, +0.0081] | 66 / 34 / 657 |
| 0.75 | any relevant doc has evidence | 1519 | +0.0023 | [+0.0010, +0.0036] | 56 / 21 / 1442 |
| 0.75 | no relevant doc has evidence | 381 | -0.0001 | [-0.0002, +0.0000] | 0 / 1 / 380 |
| 0.75 | every relevant doc has evidence (supplementary) | 762 | +0.0027 | [+0.0009, +0.0047] | 37 / 12 / 713 |
| 0.75 | some relevant doc lacks evidence (supplementary) | 757 | +0.0018 | [+0.0001, +0.0036] | 19 / 9 / 729 |

The same computation over all test queries reproduces the overall comparison in
`summary.csv` exactly (checked by `scripts/make_report.py`, which stops if not).
