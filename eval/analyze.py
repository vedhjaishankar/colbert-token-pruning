"""Stage 3: summarise per-query results into tables.

    python analyze.py --config configs/scifact.yaml

Reads `results/<dataset>/per_query.csv` and `index_stats.csv`, writes
`summary.csv` and `summary.md` next to them.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from evalkit.config import load_config_or_exit
from evalkit.io_utils import atomic_write_text
from evalkit.logging_utils import setup_logging
from evalkit.summaries import build_summary, render_markdown

LOGGER = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the stage-3 command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="dataset config YAML")
    parser.add_argument("--verbose", action="store_true", help="log debug detail")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build summary.csv and summary.md for one dataset."""
    args = parse_args(argv)
    setup_logging(args.verbose)
    config = load_config_or_exit(args.config)
    started = time.perf_counter()

    if not config.per_query_csv.is_file():
        raise SystemExit(
            f"{config.per_query_csv} not found; run evaluate.py --config {config.config_path} first"
        )
    per_query = pd.read_csv(
        config.per_query_csv, dtype={"method": str, "budget": str, "query_id": str}
    )
    if per_query.empty:
        raise SystemExit(f"{config.per_query_csv} has no rows")

    index_stats = None
    if config.index_stats_csv.is_file():
        index_stats = pd.read_csv(config.index_stats_csv, dtype={"method": str, "budget": str})
    else:
        LOGGER.warning("%s not found; index cost columns will be blank", config.index_stats_csv)

    summary = build_summary(per_query, index_stats, config)
    summary_csv = config.paths.results_root / "summary.csv"
    summary_md = config.paths.results_root / "summary.md"
    with atomic_write_text(summary_csv) as handle:
        summary.to_csv(handle, index=False, lineterminator="\n")
    with atomic_write_text(summary_md) as handle:
        handle.write(render_markdown(summary, config))

    LOGGER.info(
        "done: summarised %d method/budget row(s) in %.1fs; wrote %s and %s",
        len(summary),
        time.perf_counter() - started,
        summary_csv,
        summary_md,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
