#!/usr/bin/env python3
"""Reproduction of the qEI/Sobol BoTorch Rastrigin experiment.

Historical source: notebooks/botorch/Synthetic math functions/Rastrigin.ipynb
(function `run_bo_experiment`, cells cell-2/cell-3). Verified against the
notebook's own executed cell output (best_min_value=10.153384830979462,
total_time_sec=9.121484279632568) and against the committed
results/botorch/Synthetic Math Functions/df_rastrigin.csv, which matches
this notebook's records row-for-row (e.g. row 1 best_objective
-10.153389426752481 against the notebook's own final best_min_value
10.153384830979462, same value up to GP-refit stochasticity).

This is a COMPLETELY DIFFERENT BoTorch implementation from
botorch_branin_hartmann6.py's plain analytic-LogEI loop:
  - dim=2 (not 5 or 10 -- this notebook's own CLI default, actually used)
  - seed=123 (not 42)
  - Sobol initial design (draw_sobol_samples), not torch.rand
  - qExpectedImprovement with Monte Carlo sampling (SobolQMCNormalSampler,
    512 samples), not analytic LogExpectedImprovement
  - Y is standardized before the GP is fit, but best_f for the acquisition
    function is taken from the RAW (non-standardized) Y.max() -- an
    inconsistency present in the original notebook, reproduced as-is, not
    "fixed" (not one of the bug categories this audit was asked to correct:
    optimization direction, mislabeled algorithm, missing seed).
  - The notebook also has an unreachable dead branch
    (`qNoisyExpectedExpectedImprovement`, a typo -- that class does not
    exist) guarded by `if best_f is None`. best_f is never None in this
    notebook's own call pattern (Y_train always has warm-start data before
    the first acquisition step), so that branch never executes and is not
    reproduced here.

Already correctly negated in the original -- there is no direction bug to
separate into a "corrected" variant. Only one variant exists: historical.
"""
import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from botorch.acquisition.monte_carlo import qExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.sampling import SobolQMCNormalSampler
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.transforms import standardize
from gpytorch.mlls import ExactMarginalLogLikelihood

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    git_commit_hash,
    rastrigin_raw,
    try_read_rss_mb,
    write_candidates_csv,
    write_json,
)

SOURCE_NOTEBOOK = "notebooks/botorch/Synthetic math functions/Rastrigin.ipynb"

# Exactly this notebook's own CLI defaults, which is what actually ran
# (confirmed against its executed cell output).
DIM = 2
BOUNDS = (-5.12, 5.12)
N_INIT = 20
N_ITER = 30
BATCH_SIZE = 1
SEED = 123
NUM_RESTARTS = 10
RAW_SAMPLES = 256
MC_SAMPLES = 512
ACQF_OPTIONS = {"batch_limit": 5, "maxiter": 200}


def _rastrigin_negated(x: torch.Tensor) -> torch.Tensor:
    """-rastrigin_raw(x), unsqueezed to (..., 1) -- matches the notebook's
    own `rastrigin()` return shape exactly (it negates and evaluates
    inline, rather than through common.make_objective, since this
    notebook's objective was already correctly negated and has no
    historical/corrected split)."""
    return (-rastrigin_raw(x)).unsqueeze(-1)


def run_rastrigin_qei_baseline(output_dir: Path) -> tuple[Path, list[dict], dict]:
    torch.manual_seed(SEED)
    dtype = torch.double
    bounds_t = torch.tensor([[BOUNDS[0]] * DIM, [BOUNDS[1]] * DIM], dtype=dtype)

    X_train = draw_sobol_samples(bounds=bounds_t, n=N_INIT, q=1, seed=SEED).squeeze(1)
    Y_train = _rastrigin_negated(X_train)

    records: list[dict] = []
    wall_start = time.perf_counter()

    for it in range(N_ITER):
        iter_start = time.perf_counter()

        fit_start = time.perf_counter()
        Y_std = standardize(Y_train)
        gp = SingleTaskGP(X_train, Y_std)
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)
        gp_fit_time = time.perf_counter() - fit_start

        best_idx = torch.argmax(Y_train.squeeze(-1))
        best_y = Y_train[best_idx].item()  # RAW scale, not standardized -- matches original

        acq_start = time.perf_counter()
        sampler = SobolQMCNormalSampler(torch.Size([MC_SAMPLES]))
        acqf = qExpectedImprovement(model=gp, best_f=best_y, sampler=sampler)
        candidate, _ = optimize_acqf(
            acq_function=acqf,
            bounds=bounds_t,
            q=BATCH_SIZE,
            num_restarts=NUM_RESTARTS,
            raw_samples=RAW_SAMPLES,
            options=ACQF_OPTIONS,
        )
        acq_opt_time = time.perf_counter() - acq_start

        eval_start = time.perf_counter()
        Y_next = _rastrigin_negated(candidate)
        eval_time = time.perf_counter() - eval_start

        X_train = torch.cat([X_train, candidate], dim=0)
        Y_train = torch.cat([Y_train, Y_next], dim=0)

        record = {"iter": it + 1}
        for d in range(DIM):
            record[f"x_{d}"] = float(candidate[0, d])
        record.update(
            {
                "y": float(Y_next.mean().item()),
                "gp_fit_time": gp_fit_time,
                "acq_opt_time": acq_opt_time,
                "eval_time": eval_time,
                "total_iter_time": time.perf_counter() - iter_start,
                "best_y_so_far": best_y,
                "n_eval": X_train.shape[0],
            }
        )
        records.append(record)

    total_wall_time = time.perf_counter() - wall_start
    best_idx = torch.argmax(Y_train.squeeze(-1))
    x_best = X_train[best_idx].detach().cpu().numpy().tolist()
    best_max = Y_train[best_idx].item()

    run_name = "botorch_historical_rastrigin_qei"
    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_candidates_csv(records, run_dir / "candidates.csv")

    metadata = {
        "run_name": run_name,
        "method": "botorch_qei_sobol",
        "variant": "historical",
        "benchmark": "rastrigin",
        "source_notebook": SOURCE_NOTEBOOK,
        "dim": DIM,
        "bounds": BOUNDS,
        "negated": True,
        "known_historical_bug": None,
        "known_historical_quirk": (
            "GP is fit on standardize(Y), but the acquisition function's "
            "best_f is taken from the RAW (non-standardized) Y.max() -- "
            "present in the original notebook, reproduced as-is. Not one "
            "of the bug categories (direction/mislabeling/seed) this audit "
            "was asked to correct, so left unchanged."
        ),
        "seed": SEED,
        "n_initial": N_INIT,
        "n_iter": N_ITER,
        "total_evaluations": N_INIT + N_ITER,
        "batch_size": BATCH_SIZE,
        "num_restarts": NUM_RESTARTS,
        "raw_samples": RAW_SAMPLES,
        "mc_samples": MC_SAMPLES,
        "acquisition_function": "qExpectedImprovement",
        "worker_count": 1,
        "rss_mb_at_end": try_read_rss_mb(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "total_wall_time": total_wall_time,
        "best_y": float(best_max),
        "x_best": x_best,
        "note": (
            "dim=2 here, NOT dim-matched to a 5-D or 10-D Rastrigin -- this "
            "is the historically accurate dimensionality this notebook "
            "actually used. Per the task's scope, no dimension-matched "
            "corrected variant was created."
        ),
    }
    write_json(metadata, run_dir / "metadata.json")

    return run_dir, records, metadata


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the historical qEI/Sobol BoTorch Rastrigin experiment "
        "(2-D, seed=123 -- this notebook's own actually-executed defaults)."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    run_dir, records, metadata = run_rastrigin_qei_baseline(args.output_dir)
    print(f"run: {metadata['run_name']}")
    print(f"  evaluations: {len(records) + N_INIT}")
    print(f"  best_y: {metadata['best_y']:.6f}")
    print(f"  wall_time: {metadata['total_wall_time']:.3f}s")
    print(f"  output: {run_dir}")


if __name__ == "__main__":
    main()
