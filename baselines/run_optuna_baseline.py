#!/usr/bin/env python3
"""Clean external baseline: the REAL Optuna TPE sampler.

Uses `optuna.samplers.TPESampler` directly -- not a reimplementation, not a
wrapper around BoTorch, not an old notebook. Calls the exact SAME objective
functions this repo's multi-surrogate experiments use
(src/objectives/branin.py, hartmann6.py, rastrigin.py), with the exact same
bounds declared in experiments/run_experiment.py's BENCHMARK_REGISTRY, and
starts from the exact SAME 5 initial points Orchestrator._run_warm_start()
would generate for the same benchmark+seed (reconstructed via
orchestrator._ROLE_WARM_START, read-only -- the same reuse pattern
baselines/run_botorch_baseline.py already established in this repo; no
framework file is imported for anything beyond that one constant).

The 5 shared initial points are forced via `study.enqueue_trial(...)`,
Optuna's own API for queuing exact parameter values ahead of the sampler --
queued trials are never passed through the sampler at all. `n_startup_trials=0`
is set explicitly so that once the queue of 5 is drained, trial 6 onward is
real TPE density-ratio sampling immediately, not Optuna's own additional
random-startup trials stacked on top of the 5 we already forced (its
ambiguous default is n_startup_trials=10).

Uses Study.ask()/Study.tell() (not the Study.optimize() convenience
wrapper) so proposal time (inside ask()+suggest_float()) can be timed
separately from objective-evaluation time -- this is what the
`optimizer_time_s` column measures.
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
import optuna

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from objectives import branin, hartmann6, rastrigin  # noqa: E402
from orchestrator import _ROLE_WARM_START  # noqa: E402 (read-only reuse, not a modification)
from search_space import SearchSpace  # noqa: E402

FRAMEWORK = "optuna_tpe"
N_WARM_START = 5
DEFAULT_N_OPTIMIZATION = 50
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results" / "external_baselines"

# Identical bounds to experiments/run_experiment.py's BENCHMARK_REGISTRY --
# copied, not imported, because that dict also contains the ML/HF entries
# this baseline intentionally does not support. Matches the same local-copy
# convention baselines/run_botorch_baseline.py already uses in this repo.
BENCHMARK_REGISTRY = {
    "branin": {"objective": branin, "bounds": [(-5.0, 10.0), (0.0, 15.0)]},
    "hartmann6": {"objective": hartmann6, "bounds": [(0.0, 1.0)] * 6},
    "rastrigin": {"objective": rastrigin, "bounds": [(-5.12, 5.12)] * 5},
}

optuna.logging.set_verbosity(optuna.logging.WARNING)  # quiets per-trial INFO spam; does not change sampling


def _param_name(index: int) -> str:
    return f"x{index}"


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
    baselines/run_botorch_baseline.py's own reconstruct_warm_start uses."""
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
    total_evaluations = n_initial + n_optimization

    X_warm = reconstruct_warm_start(bounds, seed, n_initial)

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=0)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    for x in X_warm:
        study.enqueue_trial({_param_name(i): float(x[i]) for i in range(dim)})

    records: list[dict] = []
    current_best: float | None = None
    wall_start = time.perf_counter()

    for eval_index in range(1, total_evaluations + 1):
        propose_start = time.perf_counter()
        trial = study.ask()
        x = np.array(
            [trial.suggest_float(_param_name(i), bounds[i][0], bounds[i][1]) for i in range(dim)]
        )
        optimizer_time_s = time.perf_counter() - propose_start

        eval_start = time.perf_counter()
        y = float(objective_fn(x))
        objective_eval_time_s = time.perf_counter() - eval_start

        study.tell(trial, y)

        improved = current_best is None or y > current_best
        if improved:
            current_best = y

        record = {"eval_index": eval_index, "phase": "initial" if eval_index <= n_initial else "optimization"}
        for i in range(dim):
            record[f"x_{i}"] = float(x[i])
        record.update(
            {
                "y": y,
                "best_y": current_best,
                "objective_eval_time_s": objective_eval_time_s,
                "optimizer_time_s": optimizer_time_s,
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
        "framework_package": "optuna",
        "framework_package_version": optuna.__version__,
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
        "sampler": "optuna.samplers.TPESampler",
        "sampler_settings": {
            "seed": seed,
            "n_startup_trials": 0,
            "note": (
                "only seed and n_startup_trials are explicitly set; every other "
                "TPESampler constructor argument (multivariate, gamma, "
                "n_ei_candidates, consider_prior, etc.) is left at the installed "
                f"optuna=={optuna.__version__}'s own documented default, unmodified"
            ),
        },
        "study_direction": "maximize",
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
        + ["y", "best_y", "objective_eval_time_s", "optimizer_time_s", "elapsed_s", "framework"]
    )
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean external baseline using the real optuna.samplers.TPESampler, "
        "matched to the current gp_tpe/gp_rf experiment protocol (5 shared initial "
        "points + 50 Optuna-controlled evaluations = 55 total)."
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
