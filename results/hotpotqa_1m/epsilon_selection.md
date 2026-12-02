# APVP ε selection for the HotpotQA 1M run

ε (with δ = 0.05, k = 3) is chosen per keep ratio by **dev nDCG@10 only**; test
numbers were not read when choosing. The rule is apvp's own (`pruning/apvp/run.py`):
the highest mean dev nDCG@10 over the dev queries, ties to the first candidate in
ε order. Dev scores are apvp's (GPU fp16 MaxSim, brute force over the
full corpus), read from its `results.csv`. The choice was checked against the
"best params" column of its `summary.md`, whose table heading reads
"APVP vs. Voronoi on dev (APVP params selected on dev)".

| keep ratio | dev nDCG@10, ε=0.05 (δ=0.05) | dev nDCG@10, ε=0.1 (δ=0.05) | dev nDCG@10, ε=0.2 (δ=0.05) | chosen ε | margin over next ε |
|---|---|---|---|---|---|
| 0.25 | 0.7252 | **0.7259** | 0.7256 | 0.1 | +0.0003 |

Close calls (margin under 0.001 on dev, where fp16 scoring could matter): 0.25. Per the rule, the choice stands regardless.
