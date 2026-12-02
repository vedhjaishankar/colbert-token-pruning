"""Pick APVP's eps (and delta) per keep ratio by DEV nDCG@10 only, before any eval step.

    python scripts/select_epsilon.py <apvp out dir> <choices.json> <epsilon_selection.md> [label]

`label` names the dataset in the Markdown title (default: NFCorpus).

This is the same rule pruning/apvp/run.py uses for its own summary ("APVP params selected
on dev"). scripts/reproduce_nfcorpus.sh runs it between pruning and evaluation, and the
import step copies the chosen keep-file for each ratio using choices.json.

Reads only `dev/ndcg@10` from results.csv; test columns are never read. Ties go to the
first maximum in apvp's candidate order (deltas outer, eps inner), as Python's max() in
apvp/run.py does. Cross-checks the choice against the "best params" column of the
summary.md table, whose heading must say the params were selected on dev.
Exits non-zero on any disagreement.
"""

import csv
import json
import re
import sys
from pathlib import Path

out_dir, choices_path, md_path = sys.argv[1:4]
label = sys.argv[4] if len(sys.argv) > 4 else "NFCorpus"
DEV = "dev/ndcg@10"

rows = []
with open(f"{out_dir}/results.csv") as f:
    for r in csv.DictReader(f):
        if r["method"] == "apvp":
            rows.append(
                {
                    "ratio": float(r["keep_ratio"]),
                    "eps": float(r["param_eps"]),
                    "delta": float(r["param_delta"]),
                    "dev": float(r[DEV]),
                }
            )
ratios = sorted({r["ratio"] for r in rows})
eps_order = []  # first-seen order in results.csv = apvp's config order
for r in rows:
    if (r["eps"], r["delta"]) not in eps_order:
        eps_order.append((r["eps"], r["delta"]))

choices, table = {}, []
for ratio in ratios:
    cands = {(r["eps"], r["delta"]): r["dev"] for r in rows if r["ratio"] == ratio}
    best = max(eps_order, key=lambda c: cands[c])  # first maximum wins, as run.py
    top = max(cands.values())
    tied = [c for c in eps_order if cands[c] == top]
    runner_up = max((v for c, v in cands.items() if c != best), default=float("nan"))
    choices[str(ratio)] = {"eps": best[0], "delta": best[1], "dev_ndcg@10": cands[best]}
    table.append((ratio, cands, best, cands[best] - runner_up, len(tied) > 1))

# Cross-check against apvp's own summary: heading and the "best params" column only.
summary = Path(f"{out_dir}/summary.md").read_text()
heading = re.search(
    r"^## APVP vs\. Voronoi on (\w+) \(APVP params selected on (\w+)\)$", summary, re.M
)
problems = []
if not heading or heading.group(2) != "dev":
    problems.append(
        "summary.md heading does not say 'selected on dev': "
        f"{heading.group(0) if heading else None}"
    )
summary_best = {}
for m in re.finditer(r"^\| ([0-9.]+) \| eps=([0-9.]+), delta=([0-9.]+) \|", summary, re.M):
    summary_best[float(m.group(1))] = (float(m.group(2)), float(m.group(3)))
for ratio in ratios:
    c = choices[str(ratio)]
    if summary_best.get(ratio) != (c["eps"], c["delta"]):
        problems.append(
            f"ratio {ratio}: dev max {c['eps'], c['delta']} != summary.md {summary_best.get(ratio)}"
        )

Path(choices_path).write_text(json.dumps(choices, indent=1, sort_keys=True))

eps_cols = [f"ε={e} (δ={d})" for e, d in eps_order]
lines = [
    f"# APVP ε selection for the {label} run",
    "",
    "ε (with δ = 0.05, k = 3) is chosen per keep ratio by **dev nDCG@10 only**; test",
    "numbers were not read when choosing. The rule is apvp's own (`pruning/apvp/run.py`):",
    "the highest mean dev nDCG@10 over the dev queries, ties to the first candidate in",
    "ε order. Dev scores are apvp's (GPU fp16 MaxSim, brute force over the",
    "full corpus), read from its `results.csv`. The choice was checked against the",
    '"best params" column of its `summary.md`, whose table heading reads',
    f'"{heading.group(0)[3:] if heading else "MISSING"}".',
    "",
    "| keep ratio | "
    + " | ".join(f"dev nDCG@10, {c}" for c in eps_cols)
    + " | chosen ε | margin over next ε |",
    "|---" * (len(eps_cols) + 3) + "|",
]
for ratio, cands, best, margin, tie in table:
    cells = [f"**{cands[c]:.4f}**" if c == best else f"{cands[c]:.4f}" for c in eps_order]
    note = " (exact tie: first ε in order)" if tie else ""
    lines.append(f"| {ratio} | " + " | ".join(cells) + f" | {best[0]}{note} | {margin:+.4f} |")
close = [str(r) for r, _, _, m, _ in table if 0 <= m < 0.001]
lines += [
    "",
    "Close calls (margin under 0.001 on dev, where fp16 scoring could matter): "
    + (", ".join(close) if close else "none")
    + ". Per the rule, the choice stands regardless.",
    "",
]
Path(md_path).write_text("\n".join(lines))
print("\n".join(lines))
if problems:
    print("PROBLEMS:", *problems, sep="\n  ")
    sys.exit(1)
print("OK: dev-only choice agrees with apvp's summary for every ratio")
