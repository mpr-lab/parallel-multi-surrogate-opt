"""Shared machinery for running the real ML/HF production objectives inside
an external-optimizer baseline (run_optuna_baseline.py / run_botorch_baseline.py).

Exists so both baselines reconstruct/validate the shared 5-point warm start
through the exact SAME code path -- duplicating this logic independently in
each file would risk the two external baselines (and the internal
GP+RF/GP+TPE Orchestrator) silently drifting apart on what "the same warm
start" means.

Every supported ML/HF benchmark's ParameterSpace (see
objectives/classical_ml.py, objectives/huggingface_distilbert.py) is built
entirely from ChoiceDimension -- there is no ContinuousDimension or
IntegerDimension anywhere in the production registry today. Nothing here
assumes that forever (encode/decode still goes through the real
ParameterSpace/ChoiceDimension API, not a hardcoded special case), but it's
why there is no "continuous dimension" branch anywhere below.
"""
import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from orchestrator import _ROLE_WARM_START  # noqa: E402 (read-only reuse, not a modification)
from parameter_space import ParameterSpace  # noqa: E402
from search_space import SearchSpace  # noqa: E402
import run_experiment as production_experiment  # noqa: E402

# Exactly the 4 canonical ML/HF workloads this task adds external-baseline
# support for -- NOT every entry in production_experiment's
# PARAMETERIZED_BENCHMARK_REGISTRY (the historical coarse-grid
# logistic_regression/random_forest/xgboost/distilbert_imdb benchmarks are
# deliberately out of scope; nothing below would need to change to add them
# later, since none of the mechanisms here are hardcoded per-benchmark).
ML_BENCHMARK_NAMES = (
    "logistic_regression_expanded",
    "random_forest_expanded",
    "xgboost_expanded",
    "distilbert_imdb_expanded",
)

for _name in ML_BENCHMARK_NAMES:
    assert _name in production_experiment.PARAMETERIZED_BENCHMARK_REGISTRY, (
        f"{_name!r} is not registered in experiments/run_experiment.py's "
        "PARAMETERIZED_BENCHMARK_REGISTRY"
    )


def add_ml_cli_arguments(parser) -> None:
    """The same ML-workload-only CLI options experiments/run_experiment.py
    exposes (see its MLWorkloadConfig) -- added here so a baseline script
    accepts them identically. Ignored by every synthetic benchmark."""
    parser.add_argument(
        "--dataset", type=str, default=None,
        help=(
            "Dataset name for classical-ML benchmarks. Defaults to a "
            "SMOKE-TEST dataset only (objectives.classical_ml."
            "DEFAULT_SMOKE_TEST_DATASET) -- pass this explicitly (e.g. "
            "'higgs') for any non-smoke-test run."
        ),
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--cache-dir", type=Path, default=None,
        help="Hugging Face cache directory for models/datasets (default: transformers/datasets' own default cache)",
    )
    parser.add_argument("--model-output-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--train-subset-size", type=int, default=None)
    parser.add_argument("--eval-subset-size", type=int, default=None)
    parser.add_argument(
        "--canonical-run-dir", type=Path, default=None,
        help=(
            "Path to an existing internal (GP+RF/GP+TPE) run directory "
            "(containing candidates.csv with param_* columns) to validate "
            "this baseline's reconstructed warm start against before "
            "spending any optimization budget. Optional: if omitted, only "
            "the run's own internal warm-start derivation is used."
        ),
    )


def ml_workload_config_from_args(args) -> "production_experiment.MLWorkloadConfig":
    return production_experiment.MLWorkloadConfig(
        dataset=args.dataset,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        model_output_dir=args.model_output_dir,
        device=args.device,
        train_subset_size=args.train_subset_size,
        eval_subset_size=args.eval_subset_size,
    )


def get_parameter_space(benchmark: str) -> ParameterSpace:
    """A pure registry lookup -- does not call `make_objective`, so the
    finite-space budget can be checked (see `check_finite_space_budget`)
    before paying for any dataset/model loading the objective factory
    would otherwise do. Same split run_experiment.py itself makes between
    `_check_finite_space_budget` and `_build_benchmark`."""
    return production_experiment.PARAMETERIZED_BENCHMARK_REGISTRY[benchmark]["parameter_space"]


def build_ml_benchmark(benchmark: str, seed: int, config) -> tuple[ParameterSpace, "callable"]:
    """Returns (parameter_space, objective_fn) using the exact SAME registry
    entry (ParameterSpace + make_objective factory) experiments/run_experiment.py
    itself uses for this benchmark -- never a locally reimplemented objective."""
    entry = production_experiment.PARAMETERIZED_BENCHMARK_REGISTRY[benchmark]
    objective_fn = entry["make_objective"](config, seed)
    return entry["parameter_space"], objective_fn


def reconstruct_ml_warm_start(
    parameter_space: ParameterSpace, seed: int, n_warm: int
) -> tuple[np.ndarray, list[dict]]:
    """Reproduce Orchestrator._run_warm_start's X and decoded_params exactly
    for a ParameterSpace-backed benchmark: same SeedSequence
    ([seed, _ROLE_WARM_START, round_id=0]) feeding the same
    SearchSpace(bounds=parameter_space.bounds).sample(), then the same
    parameter_space.decode() per point. Identical mechanism to
    run_optuna_baseline.py/run_botorch_baseline.py's own
    reconstruct_warm_start for synthetic benchmarks, generalized to the
    ParameterSpace case.
    """
    space = SearchSpace(bounds=parameter_space.bounds)
    rng = np.random.default_rng(np.random.SeedSequence([seed, _ROLE_WARM_START, 0]))
    X_warm = space.sample(n_warm, rng)
    decoded_warm = [parameter_space.decode(x) for x in X_warm]
    return X_warm, decoded_warm


class WarmStartMismatchError(ValueError):
    """Raised when a reconstructed warm start does not exactly match a
    canonical on-disk internal run -- always fatal, never downgraded to a
    warning, since every framework in this comparison must start from
    identical decoded configurations."""


def validate_warm_start_against_canonical_run(
    decoded_warm: list[dict], canonical_run_dir: Path | None
) -> None:
    """If `canonical_run_dir` is given, assert its candidates.csv's first
    len(decoded_warm) rows decode to exactly `decoded_warm` (numeric
    dimensions compared with floating-point tolerance, categorical/integer
    dimensions compared exactly). Raises WarmStartMismatchError before any
    optimization budget is spent if they differ. A no-op when
    `canonical_run_dir` is None -- there is nothing to validate against
    (e.g. no internal run has been produced yet for this benchmark/seed).
    """
    if canonical_run_dir is None:
        return

    candidates_path = Path(canonical_run_dir) / "candidates.csv"
    if not candidates_path.exists():
        raise FileNotFoundError(
            f"--canonical-run-dir {canonical_run_dir} has no candidates.csv to validate against"
        )
    with open(candidates_path, newline="") as f:
        rows = list(csv.DictReader(f))

    n_warm = len(decoded_warm)
    if len(rows) < n_warm:
        raise WarmStartMismatchError(
            f"canonical run at {canonical_run_dir} has only {len(rows)} rows, "
            f"need at least {n_warm} to validate the warm start"
        )

    param_names = sorted(decoded_warm[0])
    for i, expected in enumerate(decoded_warm):
        row = rows[i]
        for name in param_names:
            column = f"param_{name}"
            if column not in row:
                raise WarmStartMismatchError(
                    f"canonical run at {canonical_run_dir} has no column {column!r} "
                    "needed to validate the warm start"
                )
            expected_value = expected[name]
            actual_raw = row[column]
            if isinstance(expected_value, float):
                actual_value = float(actual_raw)
                if not math.isclose(actual_value, expected_value, rel_tol=1e-9, abs_tol=1e-12):
                    raise WarmStartMismatchError(
                        f"warm-start mismatch at index {i}, param {name!r}: "
                        f"canonical run has {actual_value!r}, reconstructed warm start "
                        f"has {expected_value!r} (canonical_run_dir={canonical_run_dir})"
                    )
            else:
                if str(actual_raw) != str(expected_value):
                    raise WarmStartMismatchError(
                        f"warm-start mismatch at index {i}, param {name!r}: "
                        f"canonical run has {actual_raw!r}, reconstructed warm start "
                        f"has {expected_value!r} (canonical_run_dir={canonical_run_dir})"
                    )


def is_nominal_dimension(dimension) -> bool:
    """True for a ChoiceDimension whose choices are not plain numbers (e.g.
    "penalty": ["l1", "l2"]) -- genuinely categorical/nominal, no natural
    order. False for a ChoiceDimension whose choices ARE numbers (e.g. "C",
    "n_estimators") -- ordinal/discrete-numeric, even though still a finite
    ChoiceDimension, not a continuous range. Generic over any future
    all-ChoiceDimension ParameterSpace -- never hardcodes a dimension name.
    """
    return not all(isinstance(v, (int, float)) for v in dimension.choices)


def enumerate_configurations(parameter_space: ParameterSpace) -> list[dict]:
    """Every decoded configuration in the finite space, in a fixed order --
    the full cross-product of each dimension's own `choices` list, reused
    directly (never re-specified/duplicated). Only used for benchmarks
    small enough to enumerate exhaustively (checked by the caller via
    ParameterSpace.total_configurations before calling this)."""
    names = [d.name for d in parameter_space.dimensions]
    choice_lists = [list(d.choices) for d in parameter_space.dimensions]
    return [dict(zip(names, combo)) for combo in itertools.product(*choice_lists)]


def check_finite_space_budget(parameter_space: ParameterSpace, n_initial: int, n_optimization: int) -> None:
    """Fail fast, before any objective evaluation, if the requested total
    evaluation budget exceeds this benchmark's finite configuration space --
    the same pre-check experiments/run_experiment.py's own
    _check_finite_space_budget performs for the internal Orchestrator."""
    total_configurations = parameter_space.total_configurations
    requested = n_initial + n_optimization
    if requested > total_configurations:
        raise ValueError(
            f"requested evaluations ({requested} = --n-initial {n_initial} + "
            f"--n-optimization {n_optimization}) exceed the finite parameter "
            f"space ({total_configurations} total unique configurations). "
            f"Reduce --n-initial/--n-optimization so the total stays at or "
            f"below {total_configurations}."
        )
