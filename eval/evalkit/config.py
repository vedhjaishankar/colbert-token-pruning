"""Per-dataset YAML config: loading, defaults and validation.

Anything the group has not settled on (candidate pools, which method is the
comparison reference) lives here rather than in code.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from evalkit.budgets import BudgetRule, canonical_budget

DEFAULT_RUN_DEPTH = 100
# Top-10 overlap and pair reversals are defined against the full model's top
# 10, so a run file shallower than that could not carry them.
MIN_RUN_DEPTH = 10
DEFAULT_BATCH_SIZE = 32
DEFAULT_BYTES_PER_VALUE = 2
DEFAULT_SIM_BLOCK_MB = 128
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_SEED = 0
DEFAULT_TIE_TOLERANCE = 1e-9
DEFAULT_REFERENCE_METHOD = "voronoi"

# "${VAR}" first, so the braced form is not mistaken for a bare "$VAR".
_VARIABLE_PATTERN = re.compile(r"\$\{([^}]*)\}|\$(\w+)")


class ConfigError(Exception):
    """Raised when a config file is missing a key or holds an unusable value."""


@dataclass(frozen=True)
class ScoringConfig:
    """Settings for stage 1.

    `sim_block_mb` caps the similarity block held in memory during MaxSim; it
    trades speed for peak memory and changes no result.
    """

    run_depth: int
    batch_size: int
    bytes_per_value: int
    sim_block_mb: int


@dataclass(frozen=True)
class PrimaryComparison:
    """The single pre-registered comparison; everything else is exploratory."""

    method: str
    reference: str
    budget: str
    metric: str


@dataclass(frozen=True)
class AnalysisConfig:
    """Settings for stage 3."""

    reference_method: str
    primary: PrimaryComparison
    bootstrap_samples: int
    seed: int
    tie_tolerance: float


@dataclass(frozen=True)
class Paths:
    """Resolved input and output locations.

    Relative paths in the YAML are resolved against the current working
    directory, so the documented commands are run from the repository root.
    """

    embeddings: Path
    qrels: Path
    test_queries: Path
    train_queries: Path
    candidates: Path | None
    keeps_root: Path
    runs_root: Path
    results_root: Path


@dataclass(frozen=True)
class Config:
    """Everything one dataset's pipeline run needs."""

    dataset: str
    paths: Paths
    budgets: tuple[str, ...]
    budget_rule: BudgetRule
    scoring: ScoringConfig
    analysis: AnalysisConfig
    config_path: Path

    def keep_file(self, method: str, budget: float | str) -> Path:
        """Path of a method's keep-file at one budget."""
        return self.paths.keeps_root / method / f"{canonical_budget(budget)}.jsonl"

    def run_file(self, method: str, budget: float | str) -> Path:
        """Path of a method's run file at one budget."""
        return self.paths.runs_root / method / f"{canonical_budget(budget)}.tsv"

    def stats_file(self, method: str, budget: float | str) -> Path:
        """Path of a method's index-stats JSON at one budget."""
        return self.paths.runs_root / method / f"{canonical_budget(budget)}.stats.json"

    @property
    def per_query_csv(self) -> Path:
        """Path of the per-query metrics table."""
        return self.paths.results_root / "per_query.csv"

    @property
    def index_stats_csv(self) -> Path:
        """Path of the index-stats table."""
        return self.paths.results_root / "index_stats.csv"


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    """Fetch a required key or raise ConfigError naming the section."""
    if key not in mapping:
        raise ConfigError(f"config is missing required key {where}.{key}")
    return mapping[key]


def _variable_names(value: str) -> list[str]:
    """Every variable name `value` references, as written, in order.

    An empty name comes from a malformed reference such as "${}"; the caller
    reports it rather than guessing what was meant.
    """
    names = []
    for match in _VARIABLE_PATTERN.finditer(value):
        braced, bare = match.group(1), match.group(2)
        names.append(braced if braced is not None else bare)
    return names


def _expand_path(value: Any, key: str) -> Path:
    """Expand `~` and `$VAR`/`${VAR}` in one `paths.*` value.

    Nothing expands a path read out of a YAML file, so a cluster config that
    points at scratch space through the environment has to be expanded here.
    An unset variable raises instead of being left in place: `expandvars`
    would otherwise yield a literal directory named "$SCRATCH", and the run
    would fail much later with a confusing "file not found".
    """
    if not isinstance(value, str):
        raise ConfigError(f"config key paths.{key} must be a string, got {type(value).__name__}")
    for name in _variable_names(value):
        if not name:
            raise ConfigError(
                f"config key paths.{key} has a malformed variable reference in {value!r}"
            )
        if name not in os.environ:
            raise ConfigError(
                f"config key paths.{key} references environment variable "
                f"${name}, which is not set (value: {value!r}). Export it, or "
                f"write the path out in full."
            )
    return Path(os.path.expanduser(os.path.expandvars(value)))


def _optional_expand_path(value: Any, key: str) -> Path | None:
    """Like `_expand_path`, but null and "" mean the path is absent."""
    if value is None or value == "":
        return None
    return _expand_path(value, key)


def load_config(path: Path | str) -> Config:
    """Load and validate a dataset config.

    Raises ConfigError with the offending key for anything missing or unusable.
    Optional keys and their defaults are documented in the top-level README.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"config {config_path} must be a YAML mapping")

    dataset = _require(raw, "dataset", "")
    raw_paths = _require(raw, "paths", "")
    if not isinstance(raw_paths, dict):
        raise ConfigError("config key 'paths' must be a mapping")

    paths = Paths(
        embeddings=_expand_path(_require(raw_paths, "embeddings", "paths"), "embeddings"),
        qrels=_expand_path(_require(raw_paths, "qrels", "paths"), "qrels"),
        test_queries=_expand_path(_require(raw_paths, "test_queries", "paths"), "test_queries"),
        train_queries=_expand_path(_require(raw_paths, "train_queries", "paths"), "train_queries"),
        candidates=_optional_expand_path(raw_paths.get("candidates"), "candidates"),
        keeps_root=_expand_path(raw_paths.get("keeps", "keeps"), "keeps") / dataset,
        runs_root=_expand_path(raw_paths.get("runs", "runs"), "runs") / dataset,
        results_root=_expand_path(raw_paths.get("results", "results"), "results") / dataset,
    )

    raw_budgets = _require(raw, "budgets", "")
    if not isinstance(raw_budgets, list) or not raw_budgets:
        raise ConfigError("config key 'budgets' must be a non-empty list")
    budgets = tuple(canonical_budget(value) for value in raw_budgets)

    raw_rule = _require(raw, "budget_rule", "")
    budget_rule = BudgetRule(
        type=_require(raw_rule, "type", "budget_rule"),
        rounding=_require(raw_rule, "rounding", "budget_rule"),
        min_keep=int(_require(raw_rule, "min_keep", "budget_rule")),
    )
    if budget_rule.min_keep < 1:
        raise ConfigError(
            f"budget_rule.min_keep must be at least 1 (got {budget_rule.min_keep}); "
            "MaxSim is undefined for a document with no vectors"
        )

    raw_scoring = raw.get("scoring", {}) or {}
    scoring = ScoringConfig(
        run_depth=int(raw_scoring.get("run_depth", DEFAULT_RUN_DEPTH)),
        batch_size=int(raw_scoring.get("batch_size", DEFAULT_BATCH_SIZE)),
        bytes_per_value=int(raw_scoring.get("bytes_per_value", DEFAULT_BYTES_PER_VALUE)),
        sim_block_mb=int(raw_scoring.get("sim_block_mb", DEFAULT_SIM_BLOCK_MB)),
    )
    for field, value in (
        ("run_depth", scoring.run_depth),
        ("batch_size", scoring.batch_size),
        ("bytes_per_value", scoring.bytes_per_value),
        ("sim_block_mb", scoring.sim_block_mb),
    ):
        if value < 1:
            raise ConfigError(f"scoring.{field} must be at least 1 (got {value})")
    if scoring.run_depth < MIN_RUN_DEPTH:
        raise ConfigError(
            f"scoring.run_depth must be at least {MIN_RUN_DEPTH} (got {scoring.run_depth}); "
            "top-10 overlap and pair reversals need the full model's top 10 in the run file"
        )

    raw_analysis = raw.get("analysis", {}) or {}
    raw_primary = raw_analysis.get("primary", {}) or {}
    analysis = AnalysisConfig(
        reference_method=raw_analysis.get("reference_method", DEFAULT_REFERENCE_METHOD),
        primary=PrimaryComparison(
            method=_require(raw_primary, "method", "analysis.primary"),
            reference=_require(raw_primary, "reference", "analysis.primary"),
            budget=canonical_budget(_require(raw_primary, "budget", "analysis.primary")),
            metric=_require(raw_primary, "metric", "analysis.primary"),
        ),
        bootstrap_samples=int(raw_analysis.get("bootstrap_samples", DEFAULT_BOOTSTRAP_SAMPLES)),
        seed=int(raw_analysis.get("seed", DEFAULT_SEED)),
        tie_tolerance=float(raw_analysis.get("tie_tolerance", DEFAULT_TIE_TOLERANCE)),
    )
    if analysis.bootstrap_samples < 1:
        raise ConfigError(
            f"analysis.bootstrap_samples must be at least 1 (got {analysis.bootstrap_samples})"
        )

    return Config(
        dataset=str(dataset),
        paths=paths,
        budgets=budgets,
        budget_rule=budget_rule,
        scoring=scoring,
        analysis=analysis,
        config_path=config_path,
    )


def load_config_or_exit(path: Path | str) -> Config:
    """Load a config, or stop the command with a one-line message.

    Every CLI uses this rather than `load_config` directly: a bad config is a
    user mistake, so it deserves the same one-line "FAILED: ..." and non-zero
    status as a malformed embeddings directory, not a traceback that reads
    like a crash. `load_config` still raises ConfigError for callers that want
    to handle it, which is what the tests do.
    """
    try:
        return load_config(path)
    except ConfigError as error:
        raise SystemExit(f"FAILED: {error}") from None
