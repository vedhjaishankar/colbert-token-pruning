"""Figures, evidence-coverage table and summary tables for one dataset's results.

Reads outputs that already exist; nothing is pruned or scored again:
  - eval's per_query.csv and summary.csv (results root from eval/configs/nfcorpus.yaml)
  - pruning/apvp's per_query.npz, for `evfrac|test`: per test query, the fraction of its
    relevant documents that had training evidence (apvp/run.py). A document with evidence
    gets a non-empty protection set; one without gets P = {} (apvp/core.py), and the
    evidence_stats.json next to it for the corpus-level coverage.

Writes to --out-dir: figures/ndcg_vs_budget.{png,csv}, figures/reversals_vs_budget.{png,csv},
evidence_coverage.csv and evidence_coverage.md. Prints the Markdown tables RESULTS.md uses.
Only budgets that have both an apvp and a voronoi run are used, so a partial
reproduction (e.g. KEEP_RATIOS=0.25) works. Methods without runs (e.g. the baselines,
which the HotpotQA run does not score) are left out of the figures and tables.

    python scripts/make_report.py --config eval/configs/nfcorpus.yaml \
        --apvp-per-query $WORK_DIR/apvp_out/per_query.npz --out-dir $WORK_DIR/results/nfcorpus
    python scripts/make_report.py --config eval/configs/hotpotqa_1m.yaml --label "HotpotQA 1M" \
        --apvp-per-query $WORK_DIR/hotpotqa_1m/apvp_out/per_query.npz --out-dir results/hotpotqa_1m
"""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "eval"))
from evalkit.analysis import compare_paired, paired_bootstrap_ci  # noqa: E402
from evalkit.config import load_config_or_exit  # noqa: E402

RANDOM_SEEDS = ("random_s0", "random_s1", "random_s2")
# apvp's own first/idf keep-files are byte-identical to eval's first_k/idf, so each
# baseline is drawn once. Colours: a colourblind-checked categorical order.
SERIES = [
    ("apvp", "APVP", "#257de0", "o"),
    ("voronoi", "Voronoi", "#f47230", "s"),
    ("first_k", "first-k", "#00b894", "^"),
    ("idf", "IDF", "#f2a600", "D"),
    ("random", "random (mean of 3 seeds)", "#ee7fac", "v"),
]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def per_query_table(per_query: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Return a (query_id x (method, budget)) table of `metric`, with `random` added as the
    per-query mean of the three random seeds."""
    wide = per_query.pivot_table(index="query_id", columns=["method", "budget"], values=metric)
    budgets = sorted({b for m, b in wide.columns if m == RANDOM_SEEDS[0]}, key=float)
    for budget in budgets:
        wide[("random", budget)] = wide[[(s, budget) for s in RANDOM_SEEDS]].mean(axis=1)
    return wide


def present(wide: pd.DataFrame, budgets) -> list[tuple[str, str, str, str]]:
    """The SERIES entries with a run at every plotted budget."""
    return [s for s in SERIES if all((s[0], str(b)) in wide for b in budgets)]


def mean_with_ci(values: np.ndarray, samples: int, seed: int) -> tuple[float, float, float]:
    """Mean of per-query values with eval's percentile bootstrap CI (queries resampled)."""
    low, high = paired_bootstrap_ci(values, samples, seed)
    return float(values.mean()), low, high


def plot_metric(
    wide: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    path: Path,
    cfg,
    budget_labels,
    label: str,
) -> None:
    """Line per method over keep ratio (log x) with bootstrap 95% CI bands; full as dashed.

    The plotted means and CI bounds are also saved as `<figure name>.csv` beside the PNG, so
    the figure can be redrawn without recomputing the bootstrap.
    """
    budgets = [float(b) for b in budget_labels]
    samples, seed = cfg.analysis.bootstrap_samples, cfg.analysis.seed
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    plotted = []
    for method, name, color, marker in present(wide, budgets):
        stats = [mean_with_ci(wide[(method, str(b))].to_numpy(), samples, seed) for b in budgets]
        mean, low, high = (np.array(col) for col in zip(*stats, strict=True))
        plotted += [
            {"method": method, "budget": b, "mean": m, "ci_low": lo, "ci_high": hi}
            for b, m, lo, hi in zip(budgets, mean, low, high, strict=True)
        ]
        ax.fill_between(budgets, low, high, color=color, alpha=0.10, linewidth=0)
        ax.plot(
            budgets,
            mean,
            color=color,
            linewidth=2,
            marker=marker,
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=1,
            label=name,
            zorder=3,
        )
    full = float(wide[("full", "1.0")].mean())
    plotted.append(
        {
            "method": "full",
            "budget": 1.0,
            "mean": full,
            "ci_low": np.nan,
            "ci_high": np.nan,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(plotted).assign(metric=metric, n_queries=len(wide)).to_csv(
        path.with_suffix(".csv"), index=False, float_format="%.6f"
    )
    ax.axhline(full, color=INK, linestyle="--", linewidth=1.2, zorder=2)
    ax.annotate(
        f"full ColBERT ({full:.3f})",
        xy=(budgets[0], full),
        xytext=(0, 4),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8,
        color=INK,
    )

    ax.set_xscale("log")
    ax.set_xlim(budgets[0] / 1.15, budgets[-1] * 1.15)
    ax.set_xticks(budgets, [f"{b:g}" for b in budgets])
    ax.minorticks_off()
    ax.set_xlabel("keep ratio (fraction of each document's tokens kept, log scale)", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.text(
        0.01,
        0.01,
        f"{label} test, {len(wide)} queries. Bands: 95% bootstrap CI of each "
        f"method's mean ({samples} resamples, seed {seed}).\nOverlapping bands are not the "
        "paired APVP-Voronoi test (see the paired-difference tables).",
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def coverage_groups(evfrac: pd.Series) -> dict[str, pd.Index]:
    """Query groups by training-evidence coverage of their relevant documents."""
    return {
        "all test queries": evfrac.index,
        "any relevant doc has evidence": evfrac.index[evfrac > 0],
        "no relevant doc has evidence": evfrac.index[evfrac == 0],
        "every relevant doc has evidence (supplementary)": evfrac.index[evfrac == 1],
        "some relevant doc lacks evidence (supplementary)": evfrac.index[
            (evfrac > 0) & (evfrac < 1)
        ],
    }


def coverage_breakdown(wide: pd.DataFrame, evfrac: pd.Series, cfg, budgets) -> pd.DataFrame:
    """apvp - voronoi nDCG@10 per coverage group and budget, using eval's paired comparison."""
    a = cfg.analysis
    rows = []
    for budget in budgets:
        apvp, voronoi = wide[("apvp", budget)], wide[("voronoi", budget)]
        for group, qids in coverage_groups(evfrac).items():
            row = {"budget": budget, "group": group, "n_queries": len(qids)}
            if len(qids):
                c = compare_paired(
                    "ndcg@10",
                    apvp[qids].to_dict(),
                    voronoi[qids].to_dict(),
                    a.bootstrap_samples,
                    a.seed,
                    a.tie_tolerance,
                )
                row.update(
                    mean_diff=c.mean_difference,
                    ci_low=c.ci_low,
                    ci_high=c.ci_high,
                    wins=c.wins,
                    losses=c.losses,
                    ties=c.ties,
                )
            rows.append(row)
    return pd.DataFrame(rows)


def check_against_summary(breakdown: pd.DataFrame, summary: pd.DataFrame) -> None:
    """The all-queries rows must reproduce analyze.py's numbers exactly, or nothing is trusted."""
    p = "vs_voronoi_ndcg@10_"
    for _, row in breakdown[breakdown.group == "all test queries"].iterrows():
        s = summary[(summary.method == "apvp") & (summary.budget == row.budget)].iloc[0]
        got = (row.mean_diff, row.ci_low, row.ci_high, row.wins, row.losses, row.ties)
        want = tuple(s[p + k] for k in ("mean_diff", "ci_low", "ci_high", "wins", "losses", "ties"))
        if not all(
            math.isclose(g, w, rel_tol=0, abs_tol=1e-12) for g, w in zip(got, want, strict=True)
        ):
            raise SystemExit(f"budget {row.budget}: breakdown {got} != summary.csv {want}")


def fmt_ci(row: pd.Series) -> tuple[str, str, str]:
    if row.n_queries == 0:
        return ("—", "—", "—")
    return (
        f"{row.mean_diff:+.4f}",
        f"[{row.ci_low:+.4f}, {row.ci_high:+.4f}]",
        f"{int(row.wins)} / {int(row.losses)} / {int(row.ties)}",
    )


def coverage_markdown(
    breakdown: pd.DataFrame, evfrac: pd.Series, cfg, corpus: dict, label: str
) -> str:
    """The exploratory note and table saved as evidence_coverage.md."""
    n = len(evfrac)
    a = cfg.analysis
    n_all = int((evfrac == 1).sum())
    n_partial = int(((evfrac > 0) & (evfrac < 1)).sum())
    lines = [
        f"# Evidence-coverage breakdown, {label} test (exploratory)",
        "",
        "**Exploratory.** Not pre-registered; no correction for multiple comparisons.",
        "",
        "A test query is *covered* if at least one of its relevant documents had APVP training",
        "evidence: a relevant training query, so APVP built a non-empty protection set for it.",
        "Coverage comes from apvp's saved `evfrac|test` (fraction of each query's",
        "relevant documents with evidence). Differences are eval's test nDCG@10, APVP − Voronoi,",
        f"with eval's paired bootstrap ({a.bootstrap_samples} resamples, seed {a.seed}) and",
        f"win/loss/tie (tie tolerance {a.tie_tolerance:g}).",
    ]
    n_cov, n_unc = int((evfrac > 0).sum()), int((evfrac == 0).sum())
    corpus_line = (
        f"{corpus['frac_corpus_with_evidence']:.1%} of the corpus "
        f"({corpus['n_docs_with_train_evidence']:,} of {corpus['n_docs_corpus']:,} documents),"
    )
    if n_unc == 0:
        lines += [
            "",
            f"**The split is degenerate on {label}.** {n_cov} of {n} test queries",
            f"are covered and {n_unc} are not, so the covered group is the whole",
            "test set and the uncovered group has nothing to measure. The training qrels touch",
            corpus_line,
            "which leaves almost no room for uncovered queries.",
            "",
            "As a supplementary cut (the only non-empty contrast available):",
            f"queries where **every** relevant document has evidence ({n_all}) vs",
            f"those where **some** relevant document lacks it ({n_partial}; lowest coverage",
            f"{evfrac[evfrac < 1].min():.2f}). {n_partial} queries is far too few to read",
            "anything into; their intervals are reported only for completeness.",
        ]
    else:
        lines += [
            "",
            f"{n_cov} of {n} test queries are covered and {n_unc} are not. The training qrels",
            f"touch {corpus_line}",
            "so APVP prunes most documents exactly as Voronoi does (P = {}). An uncovered query's",
            "relevant documents are pruned identically by both methods; any difference for it",
            "comes from how *other* documents, the ones with evidence, now rank. The",
            "supplementary rows split the covered group into queries where every relevant",
            f"document has evidence ({n_all}) and where only some do ({n_partial}).",
        ]
    lines += [
        "",
        "| budget | group | queries | APVP − Voronoi | 95% CI | wins / losses / ties |",
        "|---|---|---|---|---|---|",
    ]
    for _, row in breakdown.iterrows():
        if row.group == "all test queries":
            continue
        d, ci, wlt = fmt_ci(row)
        lines.append(f"| {row.budget} | {row.group} | {row.n_queries} | {d} | {ci} | {wlt} |")
    if n_unc == 0:
        lines += [
            "",
            "The covered-group rows equal the overall comparison in `summary.md` (checked by",
            "`scripts/make_report.py`, which stops if they differ).",
            "",
        ]
    else:
        lines += [
            "",
            "The same computation over all test queries reproduces the overall comparison in",
            "`summary.csv` exactly (checked by `scripts/make_report.py`, which stops if not).",
            "",
        ]
    return "\n".join(lines)


def results_tables(summary: pd.DataFrame, budgets) -> str:
    """Wide Markdown tables of nDCG@10, retention and reversal rate for RESULTS.md."""
    methods = [
        ("apvp", "APVP"),
        ("voronoi", "Voronoi"),
        ("first_k", "first-k"),
        ("idf", "IDF"),
    ]
    methods += [(s, f"random, seed {s[-1]}") for s in RANDOM_SEEDS]
    methods = [(m, name) for m, name in methods if (summary.method == m).any()]
    full = summary[summary.method == "full"].iloc[0]
    blocks = []
    for column, title, digits in [
        ("mean_ndcg@10", "nDCG@10", 4),
        ("retention_ndcg@10", "Retention", 3),
        ("mean_pair_reversal_rate", "Pair reversal rate", 3),
    ]:
        head = f"| {title} | " + " | ".join(budgets) + " |"
        lines = [head, "|---" * (len(budgets) + 1) + "|"]
        for method, name in methods:
            cells = [
                summary[(summary.method == method) & (summary.budget == b)].iloc[0][column]
                for b in budgets
            ]
            lines.append(f"| {name} | " + " | ".join(f"{c:.{digits}f}" for c in cells) + " |")
        lines.append(f"\nFull ColBERT: {full[column]:.{digits}f}.\n")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--apvp-per-query", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--label", default="NFCorpus", help="dataset name in titles and notes")
    args = parser.parse_args()
    out_dir = args.out_dir
    cfg = load_config_or_exit(args.config)
    results = cfg.paths.results_root  # already ends in the dataset name
    per_query = pd.read_csv(results / "per_query.csv", dtype={"query_id": str, "budget": str})
    summary = pd.read_csv(results / "summary.csv", dtype={"budget": str})

    ndcg = per_query_table(per_query, "ndcg@10")
    reversals = per_query_table(per_query, "pair_reversal_rate")
    test_qids = sorted(
        q.strip() for q in cfg.paths.test_queries.read_text().splitlines() if q.strip()
    )
    evfrac_values = np.load(args.apvp_per_query)["evfrac|test"]
    # apvp stores per-query arrays in sorted test-qid order with no IDs (apvp/run.py).
    if len(evfrac_values) != len(test_qids) or sorted(ndcg.index) != test_qids:
        raise SystemExit("evfrac|test, the test split and per_query.csv disagree on the query set")
    evfrac = pd.Series(evfrac_values, index=test_qids)
    stats = json.loads((args.apvp_per_query.parent / "evidence_stats.json").read_text())
    corpus = next(s for s in stats if s["split"] == "test")
    budgets = [b for b in cfg.budgets if ("apvp", b) in ndcg and ("voronoi", b) in ndcg]
    if not budgets:
        raise SystemExit("per_query.csv has no budget with both an apvp and a voronoi run")

    plot_metric(
        ndcg,
        "ndcg@10",
        "nDCG@10 (higher is better)",
        f"nDCG@10 vs keep ratio, {args.label} test",
        out_dir / "figures/ndcg_vs_budget.png",
        cfg,
        budgets,
        args.label,
    )
    plot_metric(
        reversals,
        "pair_reversal_rate",
        "pair reversal rate vs full (lower is better)",
        f"Pair reversal rate vs keep ratio, {args.label} test",
        out_dir / "figures/reversals_vs_budget.png",
        cfg,
        budgets,
        args.label,
    )

    breakdown = coverage_breakdown(ndcg, evfrac, cfg, budgets)
    check_against_summary(breakdown, summary)
    breakdown.to_csv(out_dir / "evidence_coverage.csv", index=False, float_format="%.6f")
    (out_dir / "evidence_coverage.md").write_text(
        coverage_markdown(breakdown, evfrac, cfg, corpus, args.label)
    )
    print(results_tables(summary, budgets))
    print(
        f"coverage: any={int((evfrac > 0).sum())} none={int((evfrac == 0).sum())} "
        f"all={int((evfrac == 1).sum())} partial={int(((evfrac > 0) & (evfrac < 1)).sum())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
