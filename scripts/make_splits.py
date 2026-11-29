"""Write the eval pipeline's query split files from a BEIR dataset's qrels.

    python scripts/make_splits.py <beir dataset dir> <out dir>

test_queries.txt: every query ID in qrels/test.tsv (the queries we report on).
train_queries.txt: every query ID in qrels/train.tsv and qrels/dev.tsv. apvp builds its
protection sets from train and picks eps on dev, so both count as seen; eval checks that
no test query appears among them.
BEIR's qrels files have a header row and may have Windows line endings.
"""

import csv
import sys
from pathlib import Path


def query_ids(qrels: Path) -> set[str]:
    """Query IDs in one BEIR qrels TSV (header `query-id corpus-id score`)."""
    with qrels.open(newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        return {row["query-id"].strip() for row in rows}


def main() -> int:
    beir_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    test = query_ids(beir_dir / "qrels/test.tsv")
    seen = query_ids(beir_dir / "qrels/train.tsv") | query_ids(beir_dir / "qrels/dev.tsv")
    if test & seen:
        raise SystemExit(f"{len(test & seen)} test queries also appear in train/dev")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_queries.txt").write_text("".join(f"{q}\n" for q in sorted(test)))
    (out_dir / "train_queries.txt").write_text("".join(f"{q}\n" for q in sorted(seen)))
    print(f"wrote {len(test)} test and {len(seen)} train+dev query IDs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
