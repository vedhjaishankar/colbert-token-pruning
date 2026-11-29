"""Atomic file writing.

Every output of the pipeline goes through here so that a crash or an
interrupt never leaves a half-written file that a later stage would read as
if it were complete.
"""

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO


@contextmanager
def atomic_write_text(path: Path) -> Iterator[TextIO]:
    """Open `path` for writing via a temp file that is renamed on success.

    The temp file is created in the destination directory so the rename stays
    on one filesystem and is therefore atomic. Newlines are forced to "\\n" so
    that output is byte-identical across platforms.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            yield handle
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_json(path: Path, payload: Any) -> None:
    """Write `payload` as pretty-printed JSON with sorted keys (deterministic)."""
    with atomic_write_text(path) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_json(path: Path) -> Any:
    """Read a JSON file, raising FileNotFoundError with the path if absent."""
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)
