#!/usr/bin/env python3
"""Reproduction of the Ray Tune + BoTorch driver's BO loop.

Historical source: poster vis/dfs_results_agg/Untitled1.ipynb -- functions
`timed_botorch_step`, `ray_bo_trainable`, `run_ray_experiment`. This is the
driver that actually produced df_branin_raytune.csv / df_hartmann_raytune.csv
/ df_rastrigin_raytune.csv (TEST_MODE=True) and
df_raytune_{branin,hartmann,rastrigin}_iter.csv +
df_raytune_{...}_summary.csv (TEST_MODE=False / "full").

Ray Tune itself is NOT invoked here (no live Ray cluster is started). This
is a deliberate, documented simplification, not a historical inaccuracy:
every call in the original notebook used num_samples=1 (hardcoded
`num_trials=1` in every run_ray_experiment(...) invocation), so Ray Tune
never actually scheduled more than one trial, and the original's own
`total_wall_time_s` metric was computed as
`time.perf_counter() - wall_start` with `wall_start` set at the very start
of `ray_bo_trainable` -- i.e. the original's own timing already excluded
Ray's cluster-level overhead (ray.init(), tune.run() dispatch). Running the
identical inner loop directly therefore reproduces the same timing
semantics the original reported, without requiring a live Ray installation.
The notebook's own comment makes the same point: "Ray Tune only
orchestrates repetition and result aggregation -- it is NOT doing native
BO."

The two TEST_MODE configurations from the original are both reproduced
(`--config quick` = TEST_MODE=True, `--config full` = TEST_MODE=False):
    quick: n_init=3, n_iter=5,  num_restarts=2, raw_samples=16  (8 total evals)
    full:  n_init=5, n_iter=40, num_restarts=5, raw_samples=128 (45 total evals)

Unlike the plain-BoTorch notebooks, this driver already correctly negates
Branin/Hartmann6/Rastrigin -- there is no direction bug here. The bug this
driver DOES have is a MISSING SEED: no torch.manual_seed() call exists
anywhere for the BO initial points, so the original is not reproducible
run-to-run. --variant historical preserves that (no seed set, every run
will differ); --variant corrected adds torch.manual_seed(42) at the start
of the trainable, changing nothing else about the protocol.
"""
import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from botorch.acquisition import LogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    branin_raw,
    git_commit_hash,
    hartmann6_raw,
    make_objective,
    rastrigin_raw,
    try_read_rss_mb,
    write_candidates_csv,
    write_json,
)

SOURCE_NOTEBOOK = "poster vis/dfs_results_agg/Untitled1.ipynb"

BENCHMARKS = {
    "branin": {"raw_fn": branin_raw, "dim": 2, "bounds": [(-5.0, 10.0), (0.0, 15.0)]},
    "hartmann6": {"raw_fn": hartmann6_raw, "dim": 6, "bounds": [(0.0, 1.0)] * 6},
    "rastrigin": {"raw_fn": rastrigin_raw, "dim": 10, "bounds": [(-5.12, 5.12)] * 10},
}

# Exactly Untitled1.ipynb's TEST_MODE=True / TEST_MODE=False values.
CONFIGS = {
    "quick": {"n_init": 3, "n_iter": 5, "num_restarts": 2, "raw_samples": 16},
    "full": {"n_init": 5, "n_iter": 40, "num_restarts": 5, "raw_samples": 128},
}

CORRECTED_SEED = 42


def _timed_botorch_step(train_x, train_y, objective_fn, bounds_t, num_restarts, raw_samples):
    t0 = time.perf_counter()
    model = SingleTaskGP(train_x, train_y)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    gp_fit_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    best_f = train_y.max()
    acqf = LogExpectedImprovement(model=model, best_f=best_f)
    candidate, _ = optimize_acqf(
        acq_function=acqf, bounds=bounds_t, q=1, num_restarts=num_restarts, raw_samples=raw_samples
    )
    acq_opt_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_eval = candidate[0]
    y_new = float(objective_fn(x_eval).item())
    eval_time = time.perf_counter() - t0

    new_y = torch.tensor([[y_new]], dtype=torch.float64)
    return {
        "candidate": candidate,
        "new_y": new_y,
        "gp_fit_time": gp_fit_time,
        "acq_opt_time": acq_opt_time,
        "eval_time": eval_time,
    }


def run_raytune_botorch_baseline(
    benchmark: str, config_name: str, variant: str, output_dir: Path
) -> tuple[Path, list[dict], dict]:
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r}, expected one of {sorted(BENCHMARKS)}")
    if config_name not in CONFIGS:
        raise ValueError(f"unknown config {config_name!r}, expected one of {sorted(CONFIGS)}")
    if variant not in ("historical", "corrected"):
        raise ValueError(f"variant must be 'historical' or 'corrected', got {variant!r}")

    bench = BENCHMARKS[benchmark]
    cfg = CONFIGS[config_name]
    objective_fn = make_objective(bench["raw_fn"], negate=True)  # already correct in the original
    dim = bench["dim"]
    bounds_t = torch.tensor(
        [[b[0] for b in bench["bounds"]], [b[1] for b in bench["bounds"]]], dtype=torch.float64
    )

    seed_used = None
    if variant == "corrected":
        seed_used = CORRECTED_SEED
        torch.manual_seed(seed_used)
    # historical: no manual_seed call at all -- matches the original exactly.
    # Every run of --variant historical will draw different initial points.

    wall_start = time.perf_counter()  # matches ray_bo_trainable: set BEFORE init evals

    lower = bounds_t[0]
    upper = bounds_t[1]
    train_x = lower + (upper - lower) * torch.rand(cfg["n_init"], dim, dtype=torch.float64)
    y_init = [float(objective_fn(train_x[i]).item()) for i in range(cfg["n_init"])]
    train_y = torch.tensor(y_init, dtype=torch.float64).unsqueeze(-1)

    gp_fit_times, acq_opt_times, eval_times = [], [], []
    records: list[dict] = []

    for i in range(cfg["n_iter"]):
        iter_start = time.perf_counter()
        step = _timed_botorch_step(
            train_x, train_y, objective_fn, bounds_t, cfg["num_restarts"], cfg["raw_samples"]
        )
        train_x = torch.cat([train_x, step["candidate"].detach()], dim=0)
        train_y = torch.cat([train_y, step["new_y"]], dim=0)

        gp_fit_times.append(step["gp_fit_time"])
        acq_opt_times.append(step["acq_opt_time"])
        eval_times.append(step["eval_time"])

        iter_total = time.perf_counter() - iter_start
        current_best = train_y.max().item()
        mem_mb = try_read_rss_mb()

        record = {"iteration": i}
        for d in range(dim):
            record[f"x_{d}"] = float(step["candidate"][0, d])
        record.update(
            {
                "gp_fit_time_s": step["gp_fit_time"],
                "acq_opt_time_s": step["acq_opt_time"],
                "eval_time_s": step["eval_time"],
                "iter_total_time_s": iter_total,
                "best_y": current_best,
                "memory_mb": mem_mb,
                "avg_gp_fit_time_s": sum(gp_fit_times) / len(gp_fit_times),
                "avg_acq_opt_time_s": sum(acq_opt_times) / len(acq_opt_times),
                "avg_eval_time_s": sum(eval_times) / len(eval_times),
                "total_wall_time_s": time.perf_counter() - wall_start,
                "final_best_y": current_best,
            }
        )
        records.append(record)

    total_wall_time = time.perf_counter() - wall_start  # == last record's total_wall_time_s

    run_name = f"raytune_botorch_{variant}_{config_name}_{benchmark}"
    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_candidates_csv(records, run_dir / "candidates.csv")

    metadata = {
        "run_name": run_name,
        "method": "ray_tune+botorch",
        "variant": variant,
        "config": config_name,
        "benchmark": benchmark,
        "source_notebook": SOURCE_NOTEBOOK,
        "ray_tune_actually_invoked": False,
        "ray_tune_omission_justification": (
            "original always used num_samples=1 and its own total_wall_time_s "
            "already excluded Ray's cluster-level overhead (timer started inside "
            "the trainable, before Ray-level dispatch); see module docstring."
        ),
        "negated": True,
        "known_historical_bug": (
            "no seed control for the BO initial points anywhere in the original "
            "notebook -- preserved here (no manual_seed call), so repeated runs "
            "of --variant historical are NOT reproducible."
            if variant == "historical"
            else None
        ),
        "seed": seed_used,
        "n_initial": cfg["n_init"],
        "n_iter": cfg["n_iter"],
        "total_evaluations": cfg["n_init"] + cfg["n_iter"],
        "num_restarts": cfg["num_restarts"],
        "raw_samples": cfg["raw_samples"],
        "acquisition_function": "LogExpectedImprovement",
        "worker_count": 1,
        "num_trials": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "total_wall_time": total_wall_time,
        "best_y": float(train_y.max().item()),
    }
    write_json(metadata, run_dir / "metadata.json")

    return run_dir, records, metadata


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the Ray Tune + BoTorch driver's BO loop (no live Ray "
        "cluster -- see module docstring for why that's a faithful reproduction)."
    )
    parser.add_argument("--benchmark", required=True, choices=sorted(BENCHMARKS))
    parser.add_argument("--config", required=True, choices=sorted(CONFIGS))
    parser.add_argument(
        "--variant", required=True, choices=["historical", "corrected"],
        help="historical: no seed (original had none, not reproducible run-to-run). "
        "corrected: adds seed=42, nothing else changes.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    run_dir, records, metadata = run_raytune_botorch_baseline(
        args.benchmark, args.config, args.variant, args.output_dir
    )
    print(f"run: {metadata['run_name']}")
    print(f"  evaluations: {len(records) + metadata['n_initial']}")
    print(f"  best_y: {metadata['best_y']:.6f}")
    print(f"  wall_time: {metadata['total_wall_time']:.3f}s")
    if metadata["known_historical_bug"]:
        print(f"  NOTE: {metadata['known_historical_bug']}")
    print(f"  output: {run_dir}")


if __name__ == "__main__":
    main()
