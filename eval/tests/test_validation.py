"""Keep-file validation and the test/train leakage guard.

Every failure listed in the spec's stage-1 validation step has a test here.
"""

from pathlib import Path

import pytest

import score
from evalkit.budgets import BudgetRule
from evalkit.config import ConfigError, load_config
from evalkit.datasets import LeakageError, check_no_leakage, load_qrels, load_query_ids
from evalkit.embeddings import load_embeddings
from evalkit.keepfiles import KeepFileError, read_keep_file, validate_keeps, write_keep_file
from scripts import check_embeddings
from tests.fixtures import synthetic

# At budget 0.5 with ceil rounding, the synthetic documents keep:
# d1 2 of 3, d2 2 of 3, d3 2 of 4, d4 1 of 1, d5 1 of 2, d6 2 of 4.
VALID_KEEPS = {
    "d1": [0, 1],
    "d2": [0, 1],
    "d3": [0, 1],
    "d4": [0],
    "d5": [0],
    "d6": [0, 1],
}
BUDGET = "0.5"


@pytest.fixture
def embeddings(synthetic_dataset: Path):
    """The synthetic corpus, loaded."""
    return load_embeddings(load_config(synthetic_dataset).paths.embeddings)


@pytest.fixture
def rule() -> BudgetRule:
    """The synthetic dataset's budget rule."""
    return BudgetRule(type="per_doc_fraction", rounding="ceil", min_keep=1)


def check(keeps: dict, embeddings, rule: BudgetRule, **kwargs) -> None:
    """Run the validator at the synthetic dataset's budget."""
    validate_keeps(keeps, embeddings, BUDGET, rule, **kwargs)


def test_a_correct_keep_file_passes(embeddings, rule: BudgetRule) -> None:
    check(dict(VALID_KEEPS), embeddings, rule)


def test_missing_document_fails(embeddings, rule: BudgetRule) -> None:
    keeps = dict(VALID_KEEPS)
    del keeps["d3"]
    with pytest.raises(KeepFileError, match="'d3' is missing from the keep-file"):
        check(keeps, embeddings, rule)


def test_unknown_document_fails(embeddings, rule: BudgetRule) -> None:
    keeps = dict(VALID_KEEPS)
    keeps["d999"] = [0]
    with pytest.raises(KeepFileError, match="'d999' is not in the corpus"):
        check(keeps, embeddings, rule)


def test_out_of_range_position_fails(embeddings, rule: BudgetRule) -> None:
    keeps = dict(VALID_KEEPS)
    keeps["d4"] = [7]
    with pytest.raises(KeepFileError, match="outside its range 0..0"):
        check(keeps, embeddings, rule)


def test_negative_position_fails(embeddings, rule: BudgetRule) -> None:
    keeps = dict(VALID_KEEPS)
    keeps["d4"] = [-1]
    with pytest.raises(KeepFileError, match="outside its range"):
        check(keeps, embeddings, rule)


def test_duplicate_position_fails(embeddings, rule: BudgetRule) -> None:
    keeps = dict(VALID_KEEPS)
    keeps["d1"] = [0, 0]
    with pytest.raises(KeepFileError, match="duplicate positions"):
        check(keeps, embeddings, rule)


def test_non_integer_position_fails(embeddings, rule: BudgetRule) -> None:
    keeps = dict(VALID_KEEPS)
    keeps["d1"] = [0, 1.5]
    with pytest.raises(KeepFileError, match="positions must be integers"):
        check(keeps, embeddings, rule)


def test_count_below_min_keep_fails(embeddings) -> None:
    strict = BudgetRule(type="per_doc_fraction", rounding="ceil", min_keep=2)
    keeps = dict(VALID_KEEPS)
    keeps["d4"] = []
    with pytest.raises(KeepFileError, match="below budget_rule.min_keep"):
        check(keeps, embeddings, strict)


def test_count_that_breaks_the_budget_rule_fails(embeddings, rule: BudgetRule) -> None:
    keeps = dict(VALID_KEEPS)
    keeps["d3"] = [0, 1, 2]  # budget rule requires 2 of 4
    with pytest.raises(KeepFileError, match="budget rule requires 2"):
        check(keeps, embeddings, rule)


def test_allow_budget_mismatch_permits_a_wrong_count(embeddings, rule: BudgetRule) -> None:
    keeps = dict(VALID_KEEPS)
    keeps["d3"] = [0, 1, 2]
    check(keeps, embeddings, rule, allow_budget_mismatch=True)


def test_allow_budget_mismatch_still_rejects_structural_problems(
    embeddings, rule: BudgetRule
) -> None:
    """The flag is about counts; a position outside the document is always an error."""
    keeps = dict(VALID_KEEPS)
    keeps["d4"] = [7]
    with pytest.raises(KeepFileError, match="outside its range"):
        check(keeps, embeddings, rule, allow_budget_mismatch=True)


def test_error_message_names_the_file(embeddings, rule: BudgetRule) -> None:
    keeps = dict(VALID_KEEPS)
    del keeps["d1"]
    with pytest.raises(KeepFileError, match="keeps/tiny/ours/0.5.jsonl"):
        check(keeps, embeddings, rule, source="keeps/tiny/ours/0.5.jsonl")


def test_keep_file_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "0.5.jsonl"
    write_keep_file(path, VALID_KEEPS, list(VALID_KEEPS))
    assert read_keep_file(path) == VALID_KEEPS


def test_repeated_document_in_a_keep_file_fails(tmp_path: Path) -> None:
    path = tmp_path / "0.5.jsonl"
    path.write_text('{"doc_id": "d1", "keep": [0]}\n{"doc_id": "d1", "keep": [1]}\n')
    with pytest.raises(KeepFileError, match="line 2: document 'd1' appears twice"):
        read_keep_file(path)


def test_malformed_keep_file_line_names_the_line_number(tmp_path: Path) -> None:
    path = tmp_path / "0.5.jsonl"
    path.write_text('{"doc_id": "d1", "keep": [0]}\nnot json\n')
    with pytest.raises(KeepFileError, match="line 2: invalid JSON"):
        read_keep_file(path)


def test_missing_keep_file_names_the_path(tmp_path: Path) -> None:
    with pytest.raises(KeepFileError, match="keep-file not found"):
        read_keep_file(tmp_path / "absent.jsonl")


def test_leakage_between_splits_is_an_error() -> None:
    with pytest.raises(LeakageError, match="both the test and training splits"):
        check_no_leakage(["q1", "q2"], ["t1", "q2"])


def test_disjoint_splits_pass() -> None:
    check_no_leakage(["q1", "q2"], ["t1", "t2"])


def test_pipeline_rejects_a_leaking_training_split(tmp_path: Path, monkeypatch) -> None:
    """A test query listed in train_queries.txt stops stage 1 before any scoring."""
    import score

    synthetic.build_dataset(tmp_path, train_queries=["t1", "q2"])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(LeakageError, match="q2"):
        score.main(["--config", "configs/tiny.yaml", "--method", "full", "--budget", "1.0"])


def test_min_keep_below_one_is_rejected_by_the_config(tmp_path: Path, monkeypatch) -> None:
    config_path = synthetic.build_dataset(tmp_path, {"budget_rule": {"min_keep": 0}})
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match="min_keep must be at least 1"):
        load_config(config_path)


def test_qrels_with_windows_line_endings_load_like_unix_ones(tmp_path: Path) -> None:
    # BEIR's own NFCorpus qrels ship with \r\n. Text-mode reading turns them into \n;
    # reading with newline="" or in binary would leave the header as "score\r".
    rows = "query-id\tcorpus-id\tscore\nq1\td1\t2\nq1\td2\t0\nq2\td3\t1\n"
    windows = tmp_path / "windows.tsv"
    unix = tmp_path / "unix.tsv"
    windows.write_bytes(rows.replace("\n", "\r\n").encode())
    unix.write_bytes(rows.encode())

    qrels = load_qrels(windows)
    assert qrels == {"q1": {"d1": 2, "d2": 0}, "q2": {"d3": 1}}
    assert qrels == load_qrels(unix)


def test_duplicate_query_ids_in_a_split_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "test_queries.txt"
    path.write_text("q1\nq2\nq1\n")
    with pytest.raises(Exception, match="duplicate IDs"):
        load_query_ids(path, "test queries")


def test_config_paths_expand_environment_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both $VAR and ${VAR} forms expand, so one config works on any machine."""
    config_path = synthetic.build_dataset(
        tmp_path,
        {
            "paths": {
                "embeddings": "$DATA_ROOT/embeddings/tiny",
                "qrels": "${DATA_ROOT}/data/tiny/qrels/test.tsv",
            }
        },
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))

    config = load_config(config_path)

    assert config.paths.embeddings == tmp_path / "embeddings" / "tiny"
    assert config.paths.qrels == tmp_path / "data" / "tiny" / "qrels" / "test.tsv"


def test_config_paths_expand_a_leading_tilde(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = synthetic.build_dataset(
        tmp_path, {"paths": {"embeddings": "~/colbert/embeddings/tiny"}}
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    config = load_config(config_path)

    assert config.paths.embeddings == tmp_path / "home" / "colbert" / "embeddings" / "tiny"


def test_an_unset_variable_in_a_config_path_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never fall back to a literal "$SCRATCH" directory: fail naming the key."""
    config_path = synthetic.build_dataset(
        tmp_path, {"paths": {"embeddings": "$SCRATCH/embeddings/tiny"}}
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SCRATCH", raising=False)

    with pytest.raises(ConfigError) as error:
        load_config(config_path)

    message = str(error.value)
    assert "paths.embeddings" in message
    assert "$SCRATCH" in message


def test_an_unset_variable_is_reported_for_optional_and_output_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expansion covers every paths.* value, not just the required inputs."""
    monkeypatch.delenv("RUNS_ROOT", raising=False)
    config_path = synthetic.build_dataset(tmp_path, {"paths": {"runs": "$RUNS_ROOT/runs"}})
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ConfigError, match=r"paths\.runs"):
        load_config(config_path)


def test_a_path_with_no_variables_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The common case stays a plain relative path resolved against the cwd."""
    config_path = synthetic.build_dataset(tmp_path)
    monkeypatch.chdir(tmp_path)

    config = load_config(config_path)

    assert config.paths.embeddings == Path("embeddings/tiny")
    assert config.paths.runs_root == Path("runs/tiny")


def test_a_bad_config_exits_a_stage_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A config mistake stops the command with one line, not a traceback."""
    config_path = synthetic.build_dataset(
        tmp_path, {"paths": {"embeddings": "$NOT_SET_ANYWHERE/x"}}
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)

    with pytest.raises(SystemExit) as error:
        score.main(["--config", str(config_path), "--method", "full", "--budget", "1.0"])

    message = str(error.value)
    assert message.startswith("FAILED:")
    assert "\n" not in message
    assert "paths.embeddings" in message


def test_a_bad_config_exits_a_script_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = synthetic.build_dataset(tmp_path, {"scoring": {"run_depth": 5}})
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as error:
        check_embeddings.main(["--config", str(config_path)])

    assert str(error.value).startswith("FAILED:")
    assert "run_depth must be at least 10" in str(error.value)


def test_load_config_still_raises_config_error_for_library_callers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exiting wrapper is for CLIs; the library call keeps its exception."""
    config_path = synthetic.build_dataset(tmp_path, {"scoring": {"run_depth": 5}})
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ConfigError, match="run_depth must be at least 10"):
        load_config(config_path)
