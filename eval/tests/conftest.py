"""Shared pytest fixtures."""

from pathlib import Path

import pytest

from tests.fixtures import synthetic


@pytest.fixture
def synthetic_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Build the tiny dataset in a temp dir, chdir there, return the config path.

    Config paths are relative to the working directory, which is how the
    documented commands are run, so the chdir is part of the fixture.
    """
    config_path = synthetic.build_dataset(tmp_path)
    monkeypatch.chdir(tmp_path)
    return config_path.relative_to(tmp_path)
