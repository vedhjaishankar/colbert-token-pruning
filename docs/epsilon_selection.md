# APVP ε selection for the NFCorpus run

ε (with δ = 0.05, k = 3) is chosen per keep ratio by **dev nDCG@10 only**; test
numbers were not read when choosing. The rule is apvp's own (`pruning/apvp/run.py`):
the highest mean dev nDCG@10 over the dev queries, ties to the first candidate in
ε order. Dev scores are apvp's (GPU fp16 MaxSim, brute force over the
full corpus), read from its `results.csv`. The choice was checked against the
"best params" column of its `summary.md`, whose table heading reads
"APVP vs. Voronoi on test (APVP params selected on dev)".

| keep ratio | dev nDCG@10, ε=0.05 (δ=0.05) | dev nDCG@10, ε=0.1 (δ=0.05) | dev nDCG@10, ε=0.2 (δ=0.05) | chosen ε | margin over next ε |
|---|---|---|---|---|---|
| 0.03 | 0.2624 | 0.2629 | **0.2634** | 0.2 | +0.0005 |
| 0.05 | 0.2804 | **0.2817** | 0.2813 | 0.1 | +0.0004 |
| 0.1 | 0.3075 | **0.3106** | 0.3067 | 0.1 | +0.0031 |
| 0.15 | 0.3201 | **0.3204** | 0.3183 | 0.1 | +0.0004 |
| 0.25 | 0.3261 | **0.3278** | 0.3256 | 0.1 | +0.0017 |
| 0.5 | 0.3260 | 0.3263 | **0.3265** | 0.2 | +0.0001 |
| 0.75 | 0.3270 | 0.3271 | **0.3272** | 0.2 | +0.0001 |

Close calls (margin under 0.001 on dev, where fp16 scoring could matter): 0.03, 0.05, 0.15, 0.5, 0.75. Per the rule, the choice stands regardless.
