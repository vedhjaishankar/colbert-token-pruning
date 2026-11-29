"""Cross-check eval's test nDCG@10 against pruning/apvp's own, for every method and budget.

    python scripts/crosscheck_apvp.py <apvp out dir> <eval results dir> <test_queries.txt> \
        <choices.json> <out.md>

The two scorers differ only in precision (apvp: GPU fp16) and tie order (eval: doc ID
ascending), so method means should agree within 0.002; larger gaps are flagged.
apvp per-query arrays are in sorted test-qid order (apvp/run.py) with no ids. Mapping:
unpruned->full, voronoi->voronoi, first/idf/random->apvp_first/apvp_idf/apvp_random,
apvp at the dev-chosen eps->apvp. Pool has no keep-file and is not graded by eval.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

apvp_out, eval_results, test_split, choices_path, out_md = sys.argv[1:6]
FLAG = 0.002
qids = sorted(q.strip() for q in Path(test_split).read_text().splitlines() if q.strip())
choices = json.loads(Path(choices_path).read_text())
npz = np.load(f"{apvp_out}/per_query.npz")
pq = pd.read_csv(f"{eval_results}/per_query.csv", dtype={"query_id": str, "budget": str})
NAMES = {
    "unpruned": "full",
    "voronoi": "voronoi",
    "first": "apvp_first",
    "idf": "apvp_idf",
    "random": "apvp_random",
    "apvp": "apvp",
}

out = []
results_rows = list(csv.DictReader(Path(f"{apvp_out}/results.csv").read_text().splitlines()))
for r in results_rows:
    if r["method"] not in NAMES:
        continue
    ratio = float(r["keep_ratio"])
    if r["method"] == "apvp":
        c = choices[str(ratio)]
        if (float(r["param_eps"]), float(r["param_delta"])) != (c["eps"], c["delta"]):
            continue
    params = {
        k[6:]: (int(float(v)) if k == "param_k" else float(v))
        for k, v in r.items()
        if k.startswith("param_") and v != ""
    }
    key = f"{r['method']}|{json.dumps(params, sort_keys=True)}|{r['keep_ratio']}|test|ndcg@10"
    a = pd.Series(npz[key], index=qids)
    method, budget = NAMES[r["method"]], str(ratio)
    e = pq[(pq.method == method) & (pq.budget == budget)].set_index("query_id")["ndcg@10"]
    if len(e) == 0:
        raise SystemExit(f"eval has no rows for {method} {budget}")
    if set(e.index) != set(a.index):
        raise SystemExit(f"{method} {budget}: query sets differ ({len(e)} eval vs {len(a)} apvp)")
    d = (e - a[e.index]).abs()
    gap = float(e.mean()) - float(a.mean())
    out.append(
        {
            "method": method,
            "budget": budget,
            "apvp": float(a.mean()),
            "eval": float(e.mean()),
            "diff": gap,
            "n_queries": len(e),
            "queries_differing": int((d > 1e-6).sum()),
            "max_query_gap": float(d.max()),
            "flag": "**> 0.002**" if abs(gap) > FLAG else "",
        }
    )
frame = pd.DataFrame(out).sort_values(
    ["method", "budget"], key=lambda s: s if s.name == "method" else s.astype(float)
)
lines = [
    "| method | budget | apvp | eval | eval − apvp | queries differing "
    "| largest per-query gap | flag |",
    "|---|---|---|---|---|---|---|---|",
]
for _, x in frame.iterrows():
    lines.append(
        f"| {x.method} | {x.budget} | {x.apvp:.4f} | {x.eval:.4f} | {x['diff']:+.4f} | "
        f"{x.queries_differing}/{x.n_queries} | {x.max_query_gap:.3f} | {x.flag} |"
    )
Path(out_md).write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(
    f"rows={len(frame)} flagged={int((frame['diff'].abs() > FLAG).sum())} "
    f"max_abs_diff={frame['diff'].abs().max():.5f}"
)
