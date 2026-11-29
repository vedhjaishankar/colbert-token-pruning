"""Stage 3 logic: build the summary table and its Markdown rendering."""

import logging

import pandas as pd

from evalkit.analysis import (
    FULL_BUDGET,
    FULL_METHOD,
    LOWER_IS_BETTER,
    compare_paired,
    retention,
)
from evalkit.config import Config

LOGGER = logging.getLogger(__name__)

METRIC_COLUMNS = (
    "ndcg@10",
    "mrr@10",
    "recall@100",
    "top10_overlap",
    "pair_reversal_rate",
    "unjudged_frac@10",
)

RETENTION_METRIC = "ndcg@10"
COMPARED_METRICS = ("ndcg@10", "pair_reversal_rate")

PRIMARY_ROLE = "primary"
EXPLORATORY_ROLE = "exploratory"

STATS_COLUMNS = ("vectors_kept", "vectors_per_doc_mean", "index_bytes")

MARKDOWN_FLOAT_FORMAT = "{:.4f}"

# Wins are direction-aware, so they read the same for every metric. The
# difference and its CI stay raw method-minus-reference values, so the sign
# that counts as good is what the note has to spell out.
COMPARISON_NOTE_HIGHER_IS_BETTER = (
    "A win is a query where this method beats the reference. `mean_diff` is "
    "this method minus the reference, so a **positive** difference is the "
    "better result."
)
COMPARISON_NOTE_LOWER_IS_BETTER = (
    "A win is a query where this method beats the reference. `mean_diff` is "
    "this method minus the reference, so a **negative** difference is the "
    "better result."
)


def _per_query_values(
    per_query: pd.DataFrame, method: str, budget: str, metric: str
) -> dict[str, float]:
    """One method/budget/metric as {query_id: value}."""
    rows = per_query[(per_query["method"] == method) & (per_query["budget"] == budget)]
    return dict(zip(rows["query_id"], rows[metric].astype(float), strict=True))


def build_summary(
    per_query: pd.DataFrame,
    index_stats: pd.DataFrame | None,
    config: Config,
) -> pd.DataFrame:
    """One row per (method, budget): means, retention and paired comparisons.

    Comparisons are against `analysis.reference_method` at the same budget and
    are skipped with a warning when that reference run is absent. The single
    pre-registered comparison from `analysis.primary` is marked `primary` in
    the `comparison_role` column; every other row is `exploratory`.
    """
    analysis = config.analysis
    full_ndcg = _per_query_values(per_query, FULL_METHOD, FULL_BUDGET, RETENTION_METRIC)
    if not full_ndcg:
        LOGGER.warning(
            "no rows for method '%s' at budget %s; retention will be blank",
            FULL_METHOD,
            FULL_BUDGET,
        )

    stats_lookup = _stats_lookup(index_stats)
    pairs = _method_budget_pairs(per_query)

    records = []
    for method, budget in pairs:
        rows = per_query[(per_query["method"] == method) & (per_query["budget"] == budget)]
        record: dict[str, object] = {
            "dataset": config.dataset,
            "method": method,
            "budget": budget,
            "n_queries": int(len(rows)),
        }
        for metric in METRIC_COLUMNS:
            record[f"mean_{metric}"] = float(rows[metric].astype(float).mean())

        method_ndcg = _per_query_values(per_query, method, budget, RETENTION_METRIC)
        ratio, n_shared = retention(method_ndcg, full_ndcg)
        record[f"retention_{RETENTION_METRIC}"] = ratio
        record["retention_n_queries"] = n_shared

        for column in STATS_COLUMNS:
            record[column] = stats_lookup.get((method, budget), {}).get(column, "")

        record["reference_method"] = analysis.reference_method
        record.update(_comparison_fields(per_query, method, budget, config, pairs))
        record["comparison_role"] = (
            PRIMARY_ROLE
            if (
                method == analysis.primary.method
                and budget == analysis.primary.budget
                and analysis.reference_method == analysis.primary.reference
            )
            else EXPLORATORY_ROLE
        )
        records.append(record)

    summary = pd.DataFrame.from_records(records)
    if summary.empty:
        return summary
    summary["_budget_sort"] = summary["budget"].astype(float)
    return (
        summary.sort_values(["method", "_budget_sort"], kind="stable")
        .drop(columns="_budget_sort")
        .reset_index(drop=True)
    )


def _method_budget_pairs(per_query: pd.DataFrame) -> list[tuple[str, str]]:
    """Distinct (method, budget) pairs present in the per-query table."""
    pairs = per_query[["method", "budget"]].drop_duplicates()
    return sorted(
        ((str(m), str(b)) for m, b in zip(pairs["method"], pairs["budget"], strict=True)),
        key=lambda pair: (pair[0], float(pair[1])),
    )


def _stats_lookup(index_stats: pd.DataFrame | None) -> dict[tuple[str, str], dict[str, object]]:
    """Index the stats table by (method, budget)."""
    if index_stats is None or index_stats.empty:
        return {}
    return {
        (str(row["method"]), str(row["budget"])): dict(row) for _, row in index_stats.iterrows()
    }


def _comparison_fields(
    per_query: pd.DataFrame,
    method: str,
    budget: str,
    config: Config,
    pairs: list[tuple[str, str]],
) -> dict[str, object]:
    """Paired-comparison columns for one row, or blanks if the reference is absent."""
    analysis = config.analysis
    reference = analysis.reference_method
    fields: dict[str, object] = {}
    reference_present = (reference, budget) in pairs

    if not reference_present:
        LOGGER.warning(
            "reference method '%s' has no run at budget %s; skipping its comparisons",
            reference,
            budget,
        )

    for metric in COMPARED_METRICS:
        prefix = f"vs_{reference}_{metric}"
        fields[f"{prefix}_higher_is_better"] = metric not in LOWER_IS_BETTER
        if not reference_present:
            for suffix in ("n_queries", "mean_diff", "ci_low", "ci_high", "wins", "losses", "ties"):
                fields[f"{prefix}_{suffix}"] = ""
            continue
        comparison = compare_paired(
            metric,
            _per_query_values(per_query, method, budget, metric),
            _per_query_values(per_query, reference, budget, metric),
            analysis.bootstrap_samples,
            analysis.seed,
            analysis.tie_tolerance,
        )
        fields[f"{prefix}_n_queries"] = comparison.n_queries
        fields[f"{prefix}_mean_diff"] = comparison.mean_difference
        fields[f"{prefix}_ci_low"] = comparison.ci_low
        fields[f"{prefix}_ci_high"] = comparison.ci_high
        fields[f"{prefix}_wins"] = comparison.wins
        fields[f"{prefix}_losses"] = comparison.losses
        fields[f"{prefix}_ties"] = comparison.ties
    return fields


def _format_cell(value: object) -> str:
    """Render one summary value for a Markdown table."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "n/a" if pd.isna(value) else MARKDOWN_FLOAT_FORMAT.format(value)
    return str(value)


def comparison_note(metric: str) -> str:
    """The sentence explaining how to read a comparison table for `metric`.

    Wins already account for direction, so only the sign of `mean_diff`
    depends on whether the metric is in LOWER_IS_BETTER.
    """
    if metric in LOWER_IS_BETTER:
        return COMPARISON_NOTE_LOWER_IS_BETTER
    return COMPARISON_NOTE_HIGHER_IS_BETTER


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    """Render selected columns of a DataFrame as a Markdown table."""
    present = [column for column in columns if column in frame.columns]
    header = "| " + " | ".join(present) + " |"
    divider = "| " + " | ".join("---" for _ in present) + " |"
    lines = [header, divider]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(_format_cell(row[column]) for column in present) + " |")
    return "\n".join(lines)


def render_markdown(summary: pd.DataFrame, config: Config) -> str:
    """Render summary.md: quality, index cost and the paired comparisons.

    The primary comparison is printed on its own before the exploratory
    tables, so a reader cannot mistake one of the many exploratory rows for
    the pre-registered result.
    """
    analysis = config.analysis
    reference = analysis.reference_method
    lines = [
        f"# {config.dataset}: pruning evaluation summary",
        "",
        f"Dataset: **{config.dataset}**. Results are never pooled across datasets.",
        f"Reference method for paired comparisons: **{reference}**.",
        f"Bootstrap: {analysis.bootstrap_samples} resamples, seed {analysis.seed}, "
        f"tie tolerance {analysis.tie_tolerance:g}.",
        "",
        "## Primary comparison (pre-registered)",
        "",
    ]

    primary_rows = summary[summary["comparison_role"] == PRIMARY_ROLE]
    primary = analysis.primary
    if primary_rows.empty:
        lines.append(
            f"> Not available: no results for method `{primary.method}` at budget "
            f"`{primary.budget}` against reference `{primary.reference}`."
        )
    else:
        prefix = f"vs_{reference}_{primary.metric}"
        direction = "lower is better" if primary.metric in LOWER_IS_BETTER else "higher is better"
        lines.append(
            f"Method `{primary.method}` vs `{primary.reference}` at budget "
            f"`{primary.budget}` on `{primary.metric}` ({direction}):"
        )
        lines.append("")
        lines.append(comparison_note(primary.metric))
        lines.append("")
        lines.append(
            _markdown_table(
                primary_rows,
                [
                    "method",
                    "budget",
                    "n_queries",
                    f"mean_{primary.metric}",
                    f"retention_{RETENTION_METRIC}",
                    f"{prefix}_mean_diff",
                    f"{prefix}_ci_low",
                    f"{prefix}_ci_high",
                    f"{prefix}_wins",
                    f"{prefix}_losses",
                    f"{prefix}_ties",
                ],
            )
        )

    lines += [
        "",
        "Everything below is **exploratory**.",
        "",
        "## Retrieval quality",
        "",
        _markdown_table(
            summary,
            ["method", "budget", "n_queries"]
            + [f"mean_{metric}" for metric in METRIC_COLUMNS]
            + [f"retention_{RETENTION_METRIC}"],
        ),
        "",
        "## Index cost",
        "",
        _markdown_table(summary, ["method", "budget", *STATS_COLUMNS]),
    ]

    for metric in COMPARED_METRICS:
        prefix = f"vs_{reference}_{metric}"
        direction = "lower is better" if metric in LOWER_IS_BETTER else "higher is better"
        lines += [
            "",
            f"## Paired comparison vs `{reference}` on `{metric}` ({direction})",
            "",
            comparison_note(metric),
            "",
            _markdown_table(
                summary,
                [
                    "method",
                    "budget",
                    f"{prefix}_n_queries",
                    f"{prefix}_mean_diff",
                    f"{prefix}_ci_low",
                    f"{prefix}_ci_high",
                    f"{prefix}_wins",
                    f"{prefix}_losses",
                    f"{prefix}_ties",
                ],
            ),
        ]

    lines.append("")
    return "\n".join(lines)
