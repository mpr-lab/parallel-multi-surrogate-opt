#!/usr/bin/env python3
"""Clean external baseline: real BoTorch SingleTaskGP + LogExpectedImprovement.

Calls the exact SAME objective functions this repo's multi-surrogate
experiments use (src/objectives/branin.py, hartmann6.py, rastrigin.py),
with the exact same bounds declared in experiments/run_experiment.py's
BENCHMARK_REGISTRY, and starts from the exact SAME 5 initial points
Orchestrator._run_warm_start() would generate for the same benchmark+seed
(reconstructed via orchestrator._ROLE_WARM_START, read-only -- no framework
file is imported for anything beyond that one constant). Matches
baselines/run_optuna_baseline.py's output schema and protocol exactly
(5 shared initial points + 50 optimizer-controlled evaluations = 55 total).

Sequential BO, q=1, double precision throughout. The GP is fit with an
explicit `Normalize` input transform (to [0, 1]^d internally) and
`Standardize` outcome transform -- `optimize_acqf` is still called with the
TRUE (un-normalized) bounds, so every candidate it returns is already in
the benchmark's real domain; no separate manual decode step is needed, the
transform *is* the explicit, declared normalization BoTorch's own API
expects.

This is a rewrite of a prior version of this file, which used a different,
per-benchmark-hardcoded evaluation budget (15 for branin, 21 for
hartmann6) and a different output schema (evaluation_index/is_warm_start/
best_y_so_far/...). Replaced here to match the current 5+50=55 matched
protocol shared with run_optuna_baseline.py.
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
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from objectives import branin, hartmann6, rastrigin  # noqa: E402
from orchestrator import _ROLE_WARM_START  # noqa: E402 (read-only reuse, not a modification)
from search_space import SearchSpace  # noqa: E402

FRAMEWORK = "botorch_logei"
N_WARM_START = 5
DEFAULT_N_OPTIMIZATION = 50
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results" / "external_baselines"

# Identical bounds to experiments/run_experiment.py's BENCHMARK_REGISTRY --
# copied, not imported, because that dict also contains the ML/HF entries
# this baseline intentionally does not support. Matches the same local-copy
# convention baselines/run_optuna_baseline.py uses in this repo.
BENCHMARK_REGISTRY = {
    "branin": {"objective": branin, "bounds": [(-5.0, 10.0), (0.0, 15.0)]},
    "hartmann6": {"objective": hartmann6, "bounds": [(0.0, 1.0)] * 6},
    "rastrigin": {"objective": rastrigin, "bounds": [(-5.12, 5.12)] * 5},
}

# Fixed acquisition-optimization configuration, identical across every
# benchmark -- not tuned per-benchmark. q=1: sequential, one candidate per
# BO iteration, matching workers=1 / 50 sequential optimization evaluations.
Q = 1
NUM_RESTARTS = 10
RAW_SAMPLES = 256

# Role codes for torch's own global RNG (gpytorch's L-BFGS restarts and
# optimize_acqf's raw_samples draw from torch's ambient RNG state, not a
# Generator passed explicitly) -- namespaced distinctly from
# orchestrator.py's role constants (0/1/2) since this is a separate seed
# space local to this standalone script. Without this, repeated runs at
# the same `seed` are NOT actually reproducible (verified).
_ROLE_GP_FIT = 100
_ROLE_ACQF_OPTIMIZE = 101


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
) -> tuple[Path, list[dict], dict]:
    if benchmark not in BENCHMARK_REGISTRY:
        raise ValueError(f"unknown benchmark {benchmark!r}, expected one of {sorted(BENCHMARK_REGISTRY)}")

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


def _write_candidates_csv(records: list[dict], path: Path, dim: int) -> None:
    fieldnames = (
        ["eval_index", "phase"]
        + [f"x_{i}" for i in range(dim)]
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
        description="Clean external baseline using real BoTorch SingleTaskGP + "
        "LogExpectedImprovement, matched to run_optuna_baseline.py's protocol "
        "(5 shared initial points + 50 optimizer-controlled evaluations = 55 total)."
    )
    parser.add_argument("--benchmark", required=True, choices=sorted(BENCHMARK_REGISTRY))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-initial", type=int, default=N_WARM_START)
    parser.add_argument("--n-optimization", type=int, default=DEFAULT_N_OPTIMIZATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    run_dir, records, metadata = run_baseline(
        benchmark=args.benchmark,
        seed=args.seed,
        output_dir=args.output_dir,
        n_initial=args.n_initial,
        n_optimization=args.n_optimization,
    )
    print(f"run: {metadata['framework']}/{args.benchmark}_seed{args.seed}")
    print(f"  evaluations: {len(records)}")
    print(f"  final_best_y: {metadata['final_best_y']:.6f}")
    print(f"  wall_time: {metadata['total_wall_time']:.3f}s")
    print(f"  output: {run_dir}")


if __name__ == "__main__":
    main()
