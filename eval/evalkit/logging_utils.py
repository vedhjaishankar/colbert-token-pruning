"""Logging setup shared by every CLI script."""

import logging
import sys


def setup_logging(verbose: bool = False) -> None:
    """Configure root logging for a CLI script.

    Writes to stderr so that stdout stays free for anything a caller may want
    to pipe. Safe to call more than once in a process (later calls replace the
    handler rather than adding a second one).
    """
    level = logging.DEBUG if verbose else logging.INFO
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    root.addHandler(handler)
    root.setLevel(level)
