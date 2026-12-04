#!/usr/bin/env python3
"""BEST-EFFORT reconstruction of the "simple" BoTorch Rastrigin artifact.

*** THIS IS NOT A VERIFIED HISTORICAL REPRODUCTION. ***

Unlike every other script in legacy_baselines/, there is no surviving source
notebook for this run. The only evidence is a results CSV --
notebooks/botorch/Synthetic math functions/Rastigan Results-Oct31.csv (15
data rows: iter, gp_fit_time, acq_opt_time, eval_time, total_iter_time,
best_y) -- whose values trace exactly into the Rastrigin rows of
poster vis/dfs_results_agg/df_all_botorch_math.csv (row 0: best_y
-4.889101982116699, matching to the floating-point digit). That column
schema is identical to hartman.ipynb's shared `run_bo_experiment` function
(gp_fit_time/acq_opt_time/eval_time/total_iter_time/best_y), strongly
suggesting this run reused that same generic function with a Rastrigin
`target_fn` substituted in -- but the actual invocation cell (what
`param_bounds`/dim were passed, whether `num_init`/`n_iter` used the
function's defaults or were overridden) was never committed to this repo.

Everything below is INFERRED, not observed, specifically:
  - dim=5, bounds=[-5.12, 5.12]^5: no dimensionality is recoverable from the
    surviving CSV at all. 5-D is chosen because it's the dimensionality the
    project's own Optuna instructions template used for Rastrigin
    (scripts/optuna instructions.md), and 5.12 is the bounds radius used
    consistently everywhere else in this repo's Rastrigin benchmark (the
    qEI/Sobol notebook and the Ray Tune driver both use 5.12, never
    Optuna's template's rounded 5). This is a judgment call, not a fact.
  - num_init=5, n_iter=15, num_restarts=10, raw_samples=50: these are
    exactly hartman.ipynb's run_bo_experiment's own DEFAULT values. If the
    missing invocation passed different values explicitly, this
    reconstruction will not match.
  - seed=42: matches the original run_bo_experiment's hardcoded
    torch.manual_seed(42), unconditional regardless of caller.
  - Correctly negated (BoTorch maximizes -rastrigin): inferred from the
    observed best_y trend (-4.89 -> -1.24 -> -1.02, i.e. improving toward
    the true negated optimum of 0), not from any surviving negate call.
  - Bounds passed to optimize_acqf are the TRUE Rastrigin bounds here, NOT
    hartman.ipynb's shared run_bo_experiment's own hardcoded unit-cube
    bounds (`torch.tensor([[0.]*dim, [1.]*dim])`) -- that hardcoding is
    harmless for Hartmann6 (whose domain already IS [0,1]^6) but would be a
    severe, separate bounds-mismatch bug if copied verbatim for Rastrigin's
    [-5.12, 5.12]^5 domain. There's no way to confirm whether the real,
    missing invocation carried that latent bug over too; this
    reconstruction assumes a careful implementer would not have, rather
    than silently reproducing a SECOND unverified bug on top of an already
    unverified reconstruction.

Use this run only as a rough secondary reference point, with this entire
docstring kept in mind -- never cite it as "the historical BoTorch Rastrigin
result" without this caveat.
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
    git_commit_hash,
    make_objective,
    rastrigin_raw,
    try_read_rss_mb,
    write_candidates_csv,
    write_json,
)

SOURCE_EVIDENCE = (
    "notebooks/botorch/Synthetic math functions/Rastigan Results-Oct31.csv "
    "(source notebook not present in repo -- see module docstring)"
)

# INFERRED protocol -- see module docstring for exactly what is and isn't
# supported by direct evidence.
DIM = 5
BOUNDS = (-5.12, 5.12)
SEED = 42
N_INIT = 5
N_ITER = 15
NUM_RESTARTS = 10
RAW_SAMPLES = 50


def run_rastrigin_reconstruction(output_dir: Path) -> tuple[Path, list[dict], dict]:
    objective_fn = make_objective(rastrigin_raw, negate=True)  # inferred, see docstring
    bounds_t = torch.tensor([[BOUNDS[0]] * DIM, [BOUNDS[1]] * DIM], dtype=torch.double)

    torch.manual_seed(SEED)
    train_x = bounds_t[0] + (bounds_t[1] - bounds_t[0]) * torch.rand(N_INIT, DIM, dtype=torch.double)
    train_y = objective_fn(train_x).unsqueeze(-1)

    records: list[dict] = []
    wall_start = time.perf_counter()

    for it in range(N_ITER):
        iter_start = time.perf_counter()

        fit_start = time.perf_counter()
        gp = SingleTaskGP(train_x, train_y)
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)
        gp_fit_time = time.perf_counter() - fit_start

        acq_start = time.perf_counter()
        acqf = LogExpectedImprovement(model=gp, best_f=train_y.max())
        candidate, _ = optimize_acqf(
            acq_function=acqf,
            bounds=bounds_t,  # TRUE bounds -- see docstring on the latent unit-cube bug NOT reproduced
            q=1,
            num_restarts=NUM_RESTARTS,
            raw_samples=RAW_SAMPLES,
        )
        acq_opt_time = time.perf_counter() - acq_start

        eval_start = time.perf_counter()
        new_y = objective_fn(candidate).unsqueeze(-1)
        eval_time = time.perf_counter() - eval_start

        train_x = torch.cat([train_x, candidate], dim=0)
        train_y = torch.cat([train_y, new_y], dim=0)

        record = {"iter": it}
        for d in range(DIM):
            record[f"x_{d}"] = float(candidate[0, d])
        record.update(
            {
                "y": float(new_y.item()),
                "gp_fit_time": gp_fit_time,
                "acq_opt_time": acq_opt_time,
                "eval_time": eval_time,
                "total_iter_time": time.perf_counter() - iter_start,
                "best_y_so_far": float(train_y.max().item()),
            }
        )
        records.append(record)

    total_wall_time = time.perf_counter() - wall_start

    run_name = "botorch_reconstruction_rastrigin_simple"
    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_candidates_csv(records, run_dir / "candidates.csv")

    metadata = {
        "run_name": run_name,
        "method": "botorch_gp_logei_RECONSTRUCTION",
        "variant": "best_effort_reconstruction",
        "reconstruction_confidence": "LOW -- source notebook not recoverable, see module docstring",
        "benchmark": "rastrigin",
        "source_evidence": SOURCE_EVIDENCE,
        "dim": DIM,
        "bounds": BOUNDS,
        "negated": True,
        "inferred_fields": ["dim", "bounds", "num_init", "n_iter", "num_restarts", "raw_samples", "negate_direction"],
        "observed_fields": ["seed (matches run_bo_experiment's hardcoded torch.manual_seed(42))"],
        "seed": SEED,
        "n_initial": N_INIT,
        "n_iter": N_ITER,
        "total_evaluations": N_INIT + N_ITER,
        "num_restarts": NUM_RESTARTS,
        "raw_samples": RAW_SAMPLES,
        "acquisition_function": "LogExpectedImprovement",
        "worker_count": 1,
        "rss_mb_at_end": try_read_rss_mb(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "total_wall_time": total_wall_time,
        "best_y": float(train_y.max().item()),
        "note": "DO NOT cite as a verified historical reproduction. See module docstring.",
    }
    write_json(metadata, run_dir / "metadata.json")

    return run_dir, records, metadata


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BEST-EFFORT reconstruction (not a verified reproduction) of the "
        "source-missing 'simple' BoTorch Rastrigin artifact."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    run_dir, records, metadata = run_rastrigin_reconstruction(args.output_dir)
    print(f"run: {metadata['run_name']}  *** BEST-EFFORT RECONSTRUCTION, NOT VERIFIED ***")
    print(f"  evaluations: {len(records) + N_INIT}")
    print(f"  best_y: {metadata['best_y']:.6f}")
    print(f"  wall_time: {metadata['total_wall_time']:.3f}s")
    print(f"  output: {run_dir}")


if __name__ == "__main__":
    main()
