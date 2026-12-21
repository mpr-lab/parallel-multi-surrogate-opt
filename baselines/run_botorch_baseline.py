#!/usr/bin/env python3
"""Clean external baseline: real BoTorch GP + LogExpectedImprovement.

Calls the exact SAME objective functions this repo's multi-surrogate
experiments use for every supported benchmark:
  - synthetic (src/objectives/branin.py, hartmann6.py, rastrigin.py), bounds
    from experiments/run_experiment.py's BENCHMARK_REGISTRY;
  - ML/HF (src/objectives/classical_ml.py, huggingface_distilbert.py), via
    experiments/run_experiment.py's PARAMETERIZED_BENCHMARK_REGISTRY (see
    baselines/_ml_shared.py) -- logistic_regression_expanded,
    random_forest_expanded, xgboost_expanded, distilbert_imdb_expanded.

Both benchmark kinds start from the exact SAME 5 initial points
Orchestrator._run_warm_start() would generate for the same benchmark+seed
(reconstructed via orchestrator._ROLE_WARM_START, read-only -- no framework
file is imported for anything beyond that one constant). Matches
baselines/run_optuna_baseline.py's output schema and protocol exactly
(5 shared initial points + 50 optimizer-controlled evaluations = 55 total).

Sequential BO, q=1, double precision throughout.

-- Synthetic benchmarks (genuinely continuous, box-bounded) --
SingleTaskGP + Normalize(to [0,1]^d) + Standardize, optimize_acqf (continuous
L-BFGS acquisition optimization over the true bounds). Unchanged from the
prior version of this file.

-- ML/HF benchmarks (every production dimension is a finite ChoiceDimension,
see baselines/_ml_shared.py) --
There is no genuinely continuous dimension to optimize over for any of
these four benchmarks: the entire configuration space is small and fully
enumerable (80-152 configurations). `optimize_acqf_mixed`/
`optimize_acqf_mixed_alternating` exist in installed botorch to handle a
TRUE continuous+categorical mix via nested continuous optimization, but
that machinery is unneeded complexity here -- every dimension (including
the numeric-looking ones like "C"/"eta"/"learning_rate") is already
constrained to the exact same finite grid the production experiment uses.
The simplest technically-correct BoTorch facility for "small, fully
enumerable discrete domain" is `botorch.optim.optimize_acqf_discrete`:
score the REAL LogExpectedImprovement acquisition function at every legal
decoded configuration (enumerated directly from parameter_space.dimensions'
own `choices` lists -- see _ml_shared.enumerate_configurations) and take the
best, with already-evaluated configurations passed as `X_avoid` so a
candidate is never proposed twice. This guarantees every single BoTorch
proposal is byte-for-byte one of the production-legal configurations --
never a continuous relaxation rounded/snapped afterward.

The GP itself distinguishes nominal (categorical, no natural order -- e.g.
"penalty": "l1"/"l2") from ordinal-numeric (e.g. "C", "n_estimators")
ChoiceDimensions (see _ml_shared.is_nominal_dimension): a workload with at
least one nominal dimension uses `MixedSingleTaskGP` (CategoricalKernel on
the nominal column(s), continuous kernel on the rest); a workload with none
(random_forest_expanded, xgboost_expanded, distilbert_imdb_expanded -- every
dimension numeric) uses plain `SingleTaskGP`. Model inputs for numeric
dimensions are the REAL decoded values (not this project's own [0,1)
ChoiceDimension bucket-index encoding -- that encoding is uniform-in-INDEX,
which would discard the true log-spacing of e.g. "C"/"eta"/"learning_rate");
nominal dimensions are integer-coded (index into `choices`), matching
MixedSingleTaskGP's own documented input convention.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import botorch
import gpytorch
from botorch.acquisition import LogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import MixedSingleTaskGP, SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf, optimize_acqf_discrete
from gpytorch.mlls import ExactMarginalLogLikelihood

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from objectives import branin, hartmann6, rastrigin  # noqa: E402
from orchestrator import _ROLE_WARM_START  # noqa: E402 (read-only reuse, not a modification)
from search_space import SearchSpace  # noqa: E402

import _ml_shared  # noqa: E402

FRAMEWORK = "botorch_logei"
N_WARM_START = 5
DEFAULT_N_OPTIMIZATION = 50
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results" / "external_baselines"

# Identical bounds to experiments/run_experiment.py's BENCHMARK_REGISTRY --
# copied, not imported, because that dict also contains the ML/HF entries
# this local copy intentionally does not cover (those go through
# _ml_shared.py/PARAMETERIZED_BENCHMARK_REGISTRY instead). Matches the same
# local-copy convention baselines/run_optuna_baseline.py already uses in
# this repo.
BENCHMARK_REGISTRY = {
    "branin": {"objective": branin, "bounds": [(-5.0, 10.0), (0.0, 15.0)]},
    "hartmann6": {"objective": hartmann6, "bounds": [(0.0, 1.0)] * 6},
    "rastrigin": {"objective": rastrigin, "bounds": [(-5.12, 5.12)] * 5},
}

SUPPORTED_BENCHMARKS = sorted(set(BENCHMARK_REGISTRY) | set(_ml_shared.ML_BENCHMARK_NAMES))

# Fixed acquisition-optimization configuration, identical across every
# benchmark -- not tuned per-benchmark. q=1: sequential, one candidate per
# BO iteration, matching workers=1 / 50 sequential optimization evaluations.
Q = 1
NUM_RESTARTS = 10
RAW_SAMPLES = 256
# Discrete acquisition optimization (ML/HF benchmarks): every legal
# configuration is scored in up to this many at a time. The largest
# production space here (random_forest_expanded, 152 configs) fits in one
# batch; this is a safety ceiling, not a tuned value.
DISCRETE_MAX_BATCH_SIZE = 2048

# Role codes for torch's own global RNG (gpytorch's L-BFGS restarts and
# optimize_acqf's raw_samples draw from torch's ambient RNG state, not a
# Generator passed explicitly) -- namespaced distinctly from
# orchestrator.py's role constants (0/1/2) since this is a separate seed
# space local to this standalone script. Without this, repeated runs at
# the same `seed` are NOT actually reproducible (verified).
_ROLE_GP_FIT = 100
_ROLE_ACQF_OPTIMIZE = 101
# Separate seed namespace for the per-candidate objective-eval seed ML
# objectives optionally accept (see run_optuna_baseline.py's identical
# role for the same reason -- this script has no round_id/index structure
# the way WorkerPool does).
_ROLE_ML_OBJECTIVE = 200


def _sub_seed(experiment_seed: int, role: int, index: int) -> int:
    return int(np.random.SeedSequence([experiment_seed, role, index]).generate_state(1)[0])


def _bounds_tensor(bounds: list[tuple[float, float]]) -> torch.Tensor:
    lows = [b[0] for b in bounds]
    highs = [b[1] for b in bounds]
    return torch.tensor([lows, highs], dtype=torch.double)


def _git_commit_hash() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def reconstruct_warm_start(bounds: list[tuple[float, float]], seed: int, n_warm: int = N_WARM_START):
    """Reproduce Orchestrator._run_warm_start's X exactly: same SeedSequence
    ([seed, _ROLE_WARM_START, round_id=0]) feeding the same SearchSpace.sample().
    Identical regardless of which/how-many surrogates run afterward, since
    this derivation never references surrogate identity -- same mechanism
    baselines/run_optuna_baseline.py's own reconstruct_warm_start uses."""
    space = SearchSpace(bounds=bounds)
    rng = np.random.default_rng(np.random.SeedSequence([seed, _ROLE_WARM_START, 0]))
    return space.sample(n_warm, rng)


def run_baseline(
    benchmark: str,
    seed: int,
    output_dir: Path,
    n_initial: int = N_WARM_START,
    n_optimization: int = DEFAULT_N_OPTIMIZATION,
    ml_config=None,
    canonical_run_dir: Path | None = None,
) -> tuple[Path, list[dict], dict]:
    if benchmark in BENCHMARK_REGISTRY:
        return _run_synthetic_baseline(benchmark, seed, output_dir, n_initial, n_optimization)
    if benchmark in _ml_shared.ML_BENCHMARK_NAMES:
        return _run_ml_baseline(
            benchmark, seed, output_dir, n_initial, n_optimization, ml_config, canonical_run_dir
        )
    raise ValueError(f"unknown benchmark {benchmark!r}, expected one of {SUPPORTED_BENCHMARKS}")


def _run_synthetic_baseline(
    benchmark: str, seed: int, output_dir: Path, n_initial: int, n_optimization: int
) -> tuple[Path, list[dict], dict]:
    entry = BENCHMARK_REGISTRY[benchmark]
    objective_fn = entry["objective"]
    bounds = entry["bounds"]
    dim = len(bounds)
    bounds_t = _bounds_tensor(bounds)
    total_evaluations = n_initial + n_optimization

    X_warm = reconstruct_warm_start(bounds, seed, n_initial)
    y_warm = [float(objective_fn(x)) for x in X_warm]

    records: list[dict] = []
    current_best: float | None = None
    wall_start = time.perf_counter()

    for i in range(n_initial):
        y_i = y_warm[i]
        if current_best is None or y_i > current_best:
            current_best = y_i
        record = {"eval_index": i + 1, "phase": "initial"}
        for d in range(dim):
            record[f"x_{d}"] = float(X_warm[i, d])
        record.update(
            {
                "y": y_i,
                "best_y": current_best,
                "objective_eval_time_s": 0.0,
                "optimizer_time_s": 0.0,
                "gp_fit_time_s": 0.0,
                "acq_opt_time_s": 0.0,
                "elapsed_s": time.perf_counter() - wall_start,
                "framework": FRAMEWORK,
            }
        )
        records.append(record)

    train_X = torch.tensor(np.asarray(X_warm), dtype=torch.double)
    train_Y = torch.tensor(np.asarray(y_warm), dtype=torch.double).unsqueeze(-1)

    for bo_iter in range(n_optimization):
        # torch.manual_seed before each fit/acqf-optimize: gpytorch's L-BFGS
        # restarts and optimize_acqf's raw_samples draw from torch's ambient
        # global RNG state, not an explicit Generator -- without seeding it
        # per iteration, repeated runs at the same `seed` argument are not
        # actually reproducible.
        torch.manual_seed(_sub_seed(seed, _ROLE_GP_FIT, bo_iter))
        fit_start = time.perf_counter()
        model = SingleTaskGP(
            train_X,
            train_Y,
            input_transform=Normalize(d=dim, bounds=bounds_t),
            outcome_transform=Standardize(m=1),
        )
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        gp_fit_time_s = time.perf_counter() - fit_start

        torch.manual_seed(_sub_seed(seed, _ROLE_ACQF_OPTIMIZE, bo_iter))
        acqf_start = time.perf_counter()
        acqf = LogExpectedImprovement(model=model, best_f=train_Y.max())
        candidate, _ = optimize_acqf(
            acq_function=acqf,
            bounds=bounds_t,  # TRUE (un-normalized) bounds -- Normalize is inside the model
            q=Q,
            num_restarts=NUM_RESTARTS,
            raw_samples=RAW_SAMPLES,
        )
        acq_opt_time_s = time.perf_counter() - acqf_start
        optimizer_time_s = gp_fit_time_s + acq_opt_time_s

        x_next = candidate.squeeze(0).detach().numpy()

        eval_start = time.perf_counter()
        y_next = float(objective_fn(x_next))
        objective_eval_time_s = time.perf_counter() - eval_start

        train_X = torch.cat([train_X, candidate.to(torch.double)], dim=0)
        train_Y = torch.cat([train_Y, torch.tensor([[y_next]], dtype=torch.double)], dim=0)

        if y_next > current_best:
            current_best = y_next

        eval_index = n_initial + bo_iter + 1
        record = {"eval_index": eval_index, "phase": "optimization"}
        for d in range(dim):
            record[f"x_{d}"] = float(x_next[d])
        record.update(
            {
                "y": y_next,
                "best_y": current_best,
                "objective_eval_time_s": objective_eval_time_s,
                "optimizer_time_s": optimizer_time_s,
                "gp_fit_time_s": gp_fit_time_s,
                "acq_opt_time_s": acq_opt_time_s,
                "elapsed_s": time.perf_counter() - wall_start,
                "framework": FRAMEWORK,
            }
        )
        records.append(record)

    total_wall_time = time.perf_counter() - wall_start

    run_name = f"{benchmark}_seed{seed}"
    run_dir = Path(output_dir) / FRAMEWORK / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    _write_candidates_csv(records, run_dir / "candidates.csv", dim)

    metadata = {
        "framework": FRAMEWORK,
        "framework_package": "botorch",
        "framework_package_version": botorch.__version__,
        "gpytorch_version": gpytorch.__version__,
        "torch_version": torch.__version__,
        "benchmark": benchmark,
        "seed": seed,
        "n_initial": n_initial,
        "n_optimization": n_optimization,
        "total_evaluations": total_evaluations,
        "benchmark_dimensionality": dim,
        "benchmark_bounds": bounds,
        "objective_direction": (
            "maximize (benchmark is natively a minimization problem; negated at the "
            "objective boundary in src/objectives/ so higher y = better, matching the "
            "current gp_tpe/gp_rf experiments' convention exactly)"
        ),
        "initial_points": [[float(v) for v in x] for x in X_warm],
        "acquisition_function": "LogExpectedImprovement",
        "surrogate_model": "SingleTaskGP",
        "mll": "ExactMarginalLogLikelihood",
        "dtype": "float64 (torch.double)",
        "input_transform": f"Normalize(d={dim}, bounds=<true benchmark bounds>)",
        "outcome_transform": "Standardize(m=1)",
        "num_restarts": NUM_RESTARTS,
        "raw_samples": RAW_SAMPLES,
        "acquisition_settings": {
            "q": Q,
            "num_restarts": NUM_RESTARTS,
            "raw_samples": RAW_SAMPLES,
            "note": "fixed across every benchmark, not tuned per-benchmark",
        },
        "worker_count": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit_hash(),
        "total_wall_time": total_wall_time,
        "final_best_y": current_best,
    }
    with open(run_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return run_dir, records, metadata


def _model_row(decoded: dict, dimensions: list, cat_dim_indices: set[int]) -> list[float]:
    """Encode one decoded configuration into the GP's own model-input row:
    real numeric value for an ordinal dimension, integer code (index into
    `choices`) for a nominal one -- MixedSingleTaskGP's own documented
    convention, NOT this project's [0,1) ChoiceDimension bucket encoding."""
    row = []
    for i, d in enumerate(dimensions):
        value = decoded[d.name]
        if i in cat_dim_indices:
            row.append(float(list(d.choices).index(value)))
        else:
            row.append(float(value))
    return row


def _find_choice_index(choices_tensor: torch.Tensor, candidate_row: np.ndarray) -> int:
    """optimize_acqf_discrete only ever returns a row taken directly from
    the `choices` tensor it was given -- this recovers which enumerated
    decoded configuration that row corresponds to. Raises loudly (never
    silently falls back to the nearest row) if that guarantee is somehow
    violated."""
    matches = np.nonzero(np.all(np.isclose(choices_tensor.numpy(), candidate_row, atol=1e-9), axis=1))[0]
    if len(matches) == 0:
        raise ValueError(
            f"optimize_acqf_discrete returned {candidate_row!r}, which does not "
            "match any enumerated legal configuration -- this should be "
            "impossible since it only selects from the `choices` tensor"
        )
    return int(matches[0])


def _run_ml_baseline(
    benchmark: str,
    seed: int,
    output_dir: Path,
    n_initial: int,
    n_optimization: int,
    ml_config,
    canonical_run_dir: Path | None,
) -> tuple[Path, list[dict], dict]:
    parameter_space = _ml_shared.get_parameter_space(benchmark)
    _ml_shared.check_finite_space_budget(parameter_space, n_initial, n_optimization)
    _, objective_fn = _ml_shared.build_ml_benchmark(
        benchmark, seed, ml_config or _ml_shared.production_experiment.MLWorkloadConfig()
    )
    dim = parameter_space.dim
    dimensions = list(parameter_space.dimensions)
    param_names = [d.name for d in dimensions]
    total_evaluations = n_initial + n_optimization

    cat_dim_indices = {i for i, d in enumerate(dimensions) if _ml_shared.is_nominal_dimension(d)}
    cont_dim_indices = [i for i in range(dim) if i not in cat_dim_indices]
    use_mixed_model = len(cat_dim_indices) > 0

    all_configs = _ml_shared.enumerate_configurations(parameter_space)
    choices_tensor = torch.tensor(
        [_model_row(cfg, dimensions, cat_dim_indices) for cfg in all_configs], dtype=torch.double
    )

    cont_bounds_t = None
    if cont_dim_indices:
        lows = [min(float(v) for v in dimensions[i].choices) for i in cont_dim_indices]
        highs = [max(float(v) for v in dimensions[i].choices) for i in cont_dim_indices]
        cont_bounds_t = torch.tensor([lows, highs], dtype=torch.double)

    X_warm, decoded_warm = _ml_shared.reconstruct_ml_warm_start(parameter_space, seed, n_initial)
    _ml_shared.validate_warm_start_against_canonical_run(decoded_warm, canonical_run_dir)

    records: list[dict] = []
    current_best: float | None = None
    wall_start = time.perf_counter()

    y_warm = []
    for i, decoded in enumerate(decoded_warm):
        objective_seed = _sub_seed(seed, _ROLE_ML_OBJECTIVE, i + 1)
        y_warm.append(float(objective_fn(decoded, seed=objective_seed)))

    for i in range(n_initial):
        y_i = y_warm[i]
        if current_best is None or y_i > current_best:
            current_best = y_i
        record = {"eval_index": i + 1, "phase": "initial"}
        for d in range(dim):
            record[f"x_{d}"] = float(X_warm[i, d])
        for name in param_names:
            record[f"param_{name}"] = decoded_warm[i][name]
        record.update(
            {
                "y": y_i,
                "best_y": current_best,
                "objective_eval_time_s": 0.0,
                "optimizer_time_s": 0.0,
                "gp_fit_time_s": 0.0,
                "acq_opt_time_s": 0.0,
                "elapsed_s": time.perf_counter() - wall_start,
                "framework": FRAMEWORK,
            }
        )
        records.append(record)

    train_X = torch.tensor(
        [_model_row(cfg, dimensions, cat_dim_indices) for cfg in decoded_warm], dtype=torch.double
    )
    train_Y = torch.tensor(y_warm, dtype=torch.double).unsqueeze(-1)
    evaluated_decoded = list(decoded_warm)

    for bo_iter in range(n_optimization):
        torch.manual_seed(_sub_seed(seed, _ROLE_GP_FIT, bo_iter))
        fit_start = time.perf_counter()
        input_transform = (
            Normalize(d=dim, indices=cont_dim_indices, bounds=cont_bounds_t) if cont_dim_indices else None
        )
        if use_mixed_model:
            model = MixedSingleTaskGP(
                train_X,
                train_Y,
                cat_dims=sorted(cat_dim_indices),
                input_transform=input_transform,
                outcome_transform=Standardize(m=1),
            )
        else:
            model = SingleTaskGP(
                train_X,
                train_Y,
                input_transform=input_transform,
                outcome_transform=Standardize(m=1),
            )
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        gp_fit_time_s = time.perf_counter() - fit_start

        torch.manual_seed(_sub_seed(seed, _ROLE_ACQF_OPTIMIZE, bo_iter))
        acqf_start = time.perf_counter()
        acqf = LogExpectedImprovement(model=model, best_f=train_Y.max())
        candidate, _ = optimize_acqf_discrete(
            acq_function=acqf,
            q=Q,
            choices=choices_tensor,
            max_batch_size=DISCRETE_MAX_BATCH_SIZE,
            unique=True,
            X_avoid=train_X,
        )
        acq_opt_time_s = time.perf_counter() - acqf_start
        optimizer_time_s = gp_fit_time_s + acq_opt_time_s

        candidate_row = candidate.squeeze(0).detach().numpy()
        match_idx = _find_choice_index(choices_tensor, candidate_row)
        decoded_next = all_configs[match_idx]

        objective_seed = _sub_seed(seed, _ROLE_ML_OBJECTIVE, n_initial + bo_iter + 1)
        eval_start = time.perf_counter()
        y_next = float(objective_fn(decoded_next, seed=objective_seed))
        objective_eval_time_s = time.perf_counter() - eval_start

        train_X = torch.cat([train_X, candidate.to(torch.double)], dim=0)
        train_Y = torch.cat([train_Y, torch.tensor([[y_next]], dtype=torch.double)], dim=0)
        evaluated_decoded.append(decoded_next)

        if y_next > current_best:
            current_best = y_next

        eval_index = n_initial + bo_iter + 1
        record = {"eval_index": eval_index, "phase": "optimization"}
        x_next = parameter_space.encode(decoded_next)
        for d in range(dim):
            record[f"x_{d}"] = float(x_next[d])
        for name in param_names:
            record[f"param_{name}"] = decoded_next[name]
        record.update(
            {
                "y": y_next,
                "best_y": current_best,
                "objective_eval_time_s": objective_eval_time_s,
                "optimizer_time_s": optimizer_time_s,
                "gp_fit_time_s": gp_fit_time_s,
                "acq_opt_time_s": acq_opt_time_s,
                "elapsed_s": time.perf_counter() - wall_start,
                "framework": FRAMEWORK,
            }
        )
        records.append(record)

    total_wall_time = time.perf_counter() - wall_start

    run_name = f"{benchmark}_seed{seed}"
    run_dir = Path(output_dir) / FRAMEWORK / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    _write_candidates_csv(records, run_dir / "candidates.csv", dim, param_names)

    metadata = {
        "framework": FRAMEWORK,
        "framework_package": "botorch",
        "framework_package_version": botorch.__version__,
        "gpytorch_version": gpytorch.__version__,
        "torch_version": torch.__version__,
        "benchmark": benchmark,
        "seed": seed,
        "n_initial": n_initial,
        "n_optimization": n_optimization,
        "total_evaluations": total_evaluations,
        "benchmark_dimensionality": dim,
        "parameter_names": param_names,
        "parameter_choices": {d.name: list(d.choices) for d in dimensions},
        "nominal_dimensions": [param_names[i] for i in sorted(cat_dim_indices)],
        "total_configurations": parameter_space.total_configurations,
        "objective_direction": (
            "maximize (ML/HF objectives already return higher-is-better y "
            "-- see src/objectives/classical_ml.py and huggingface_distilbert.py "
            "-- matching the current gp_tpe/gp_rf experiments' convention exactly)"
        ),
        "initial_points_decoded": decoded_warm,
        "canonical_run_dir_validated_against": str(canonical_run_dir) if canonical_run_dir else None,
        "ml_workload_config": {
            "dataset": ml_config.dataset if ml_config else None,
            "data_dir": str(ml_config.data_dir) if ml_config and ml_config.data_dir else None,
            "cache_dir": str(ml_config.cache_dir) if ml_config and ml_config.cache_dir else None,
            "model_output_dir": str(ml_config.model_output_dir) if ml_config and ml_config.model_output_dir else None,
            "device": ml_config.device if ml_config else "cpu",
            "train_subset_size": ml_config.train_subset_size if ml_config else None,
            "eval_subset_size": ml_config.eval_subset_size if ml_config else None,
        },
        "acquisition_function": "LogExpectedImprovement",
        "surrogate_model": "MixedSingleTaskGP" if use_mixed_model else "SingleTaskGP",
        "acquisition_optimizer": "optimize_acqf_discrete",
        "mll": "ExactMarginalLogLikelihood",
        "dtype": "float64 (torch.double)",
        "discrete_search_note": (
            "Every dimension of this benchmark's production ParameterSpace is a "
            "finite ChoiceDimension (no ContinuousDimension/IntegerDimension is "
            "used anywhere in the production registry) -- the entire "
            f"{parameter_space.total_configurations}-configuration space is "
            "enumerated exhaustively and scored with LogExpectedImprovement via "
            "optimize_acqf_discrete, so optimize_acqf_mixed/MixedSingleTaskGP's "
            "own continuous-acquisition-optimization path is unneeded: there is "
            "no genuinely continuous dimension to optimize over. Every proposed "
            "candidate is therefore guaranteed to be one of the production-legal "
            "decoded configurations, never a rounded/snapped continuous value."
        ),
        "mixed_model_note": (
            f"MixedSingleTaskGP(cat_dims={sorted(cat_dim_indices)}) used because "
            f"{[param_names[i] for i in sorted(cat_dim_indices)]} has no natural "
            "order (CategoricalKernel/Hamming distance); every other dimension "
            "uses a continuous kernel on its real decoded numeric value "
            "(Normalize-d to [min(choices), max(choices)], NOT this project's "
            "own [0,1) ChoiceDimension bucket-index encoding, which is "
            "uniform-in-index and would discard the true log-spacing of "
            "dimensions like 'C'/'eta'/'learning_rate')."
            if use_mixed_model
            else "Plain SingleTaskGP: every dimension of this benchmark is numeric-"
            "ordinal (no nominal/categorical dimension exists), so no "
            "CategoricalKernel is needed."
        ),
        "num_restarts": None,
        "raw_samples": None,
        "acquisition_settings": {
            "q": Q,
            "max_batch_size": DISCRETE_MAX_BATCH_SIZE,
            "note": (
                "num_restarts/raw_samples (continuous acqf optimization) do not "
                "apply here -- optimize_acqf_discrete scores every enumerated "
                "legal configuration directly, fixed across every ML/HF "
                "benchmark, not tuned per-benchmark"
            ),
        },
        "worker_count": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit_hash(),
        "total_wall_time": total_wall_time,
        "final_best_y": current_best,
    }
    with open(run_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return run_dir, records, metadata


def _write_candidates_csv(records: list[dict], path: Path, dim: int, param_names: list[str] | None = None) -> None:
    param_names = param_names or []
    fieldnames = (
        ["eval_index", "phase"]
        + [f"x_{i}" for i in range(dim)]
        + [f"param_{name}" for name in param_names]
        + [
            "y",
            "best_y",
            "objective_eval_time_s",
            "optimizer_time_s",
            "gp_fit_time_s",
            "acq_opt_time_s",
            "elapsed_s",
            "framework",
        ]
    )
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean external baseline using a real BoTorch GP + "
        "LogExpectedImprovement, matched to run_optuna_baseline.py's protocol "
        "(5 shared initial points + 50 optimizer-controlled evaluations = 55 total)."
    )
    parser.add_argument("--benchmark", required=True, choices=SUPPORTED_BENCHMARKS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-initial", type=int, default=N_WARM_START)
    parser.add_argument("--n-optimization", type=int, default=DEFAULT_N_OPTIMIZATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    _ml_shared.add_ml_cli_arguments(parser)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    ml_config = _ml_shared.ml_workload_config_from_args(args)
    run_dir, records, metadata = run_baseline(
        benchmark=args.benchmark,
        seed=args.seed,
        output_dir=args.output_dir,
        n_initial=args.n_initial,
        n_optimization=args.n_optimization,
        ml_config=ml_config,
        canonical_run_dir=args.canonical_run_dir,
    )
    print(f"run: {metadata['framework']}/{args.benchmark}_seed{args.seed}")
    print(f"  evaluations: {len(records)}")
    print(f"  final_best_y: {metadata['final_best_y']:.6f}")
    print(f"  wall_time: {metadata['total_wall_time']:.3f}s")
    print(f"  output: {run_dir}")


if __name__ == "__main__":
    main()
