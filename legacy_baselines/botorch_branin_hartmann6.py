#!/usr/bin/env python3
"""Reproduction of the plain-BoTorch Branin/Hartmann6 experiments.

Historical sources:
  - Branin:    notebooks/botorch/Synthetic math functions/botorch_branin.ipynb
               (function `run_bo`, cell ce6e5215)
  - Hartmann6: notebooks/botorch/Synthetic math functions/hartman.ipynb
               (function `run_bo_experiment`, cell 3b7ace79)

Both historically used: seed=42, SingleTaskGP + ExactMarginalLogLikelihood,
LogExpectedImprovement (analytic, q=1), num_restarts=10, raw_samples=50.
Branin's GP was fit in a UNIT CUBE [0,1]^2 with an explicit affine rescale to
the true [-5,10]x[0,15] box before every objective evaluation; Hartmann6's
domain is natively [0,1]^6, so no rescale step exists there. Both are
reproduced with that exact asymmetry preserved (see common.py).

Neither notebook negated its objective: train_y.max() silently maximized the
RAW (to-be-minimized) benchmark value, converging to the wrong optimum. This
is reproduced byte-for-byte under --variant historical, and is the ONLY
thing --variant corrected changes (make_objective(..., negate=True) instead
of False) -- same seed, same iteration counts, same acquisition settings.

This script does not import or modify anything in the current
parallel-multi-surrogate-opt repo, and does not modify any file in this
(hpc-bayes-opt) repo either -- it only reads historical notebook content
(already audited) and writes new files under legacy_baselines/results/.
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
    BRANIN_MODEL_BOUNDS,
    BRANIN_TRUE_BOUNDS,
    DEFAULT_OUTPUT_DIR,
    HARTMANN6_MODEL_BOUNDS,
    branin_raw,
    git_commit_hash,
    hartmann6_raw,
    make_objective,
    rescale_unit_to_true,
    try_read_rss_mb,
    write_candidates_csv,
    write_json,
)

# Historical protocol, exactly as found in each notebook -- not tunable
# per-benchmark defaults, these ARE the historical record.
BENCHMARK_PROTOCOL = {
    "branin": {
        "raw_fn": branin_raw,
        "model_bounds": BRANIN_MODEL_BOUNDS,  # GP fit here (unit cube)
        "true_bounds": BRANIN_TRUE_BOUNDS,    # objective evaluated here
        "needs_rescale": True,
        "seed": 42,
        "num_init": 5,
        "n_iter": 10,
        "num_restarts": 10,
        "raw_samples": 50,
        "source": "notebooks/botorch/Synthetic math functions/botorch_branin.ipynb",
    },
    "hartmann6": {
        "raw_fn": hartmann6_raw,
        "model_bounds": HARTMANN6_MODEL_BOUNDS,  # == true_bounds, no rescale
        "true_bounds": HARTMANN6_MODEL_BOUNDS,
        "needs_rescale": False,
        "seed": 42,
        "num_init": 5,
        "n_iter": 15,
        "num_restarts": 10,
        "raw_samples": 50,
        "source": "notebooks/botorch/Synthetic math functions/hartman.ipynb",
    },
}


def run_botorch_baseline(
    benchmark: str, variant: str, output_dir: Path
) -> tuple[Path, list[dict], dict]:
    if benchmark not in BENCHMARK_PROTOCOL:
        raise ValueError(f"unknown benchmark {benchmark!r}, expected one of {sorted(BENCHMARK_PROTOCOL)}")
    if variant not in ("historical", "corrected"):
        raise ValueError(f"variant must be 'historical' or 'corrected', got {variant!r}")

    proto = BENCHMARK_PROTOCOL[benchmark]
    negate = variant == "corrected"
    objective_fn = make_objective(proto["raw_fn"], negate=negate)
    dim = len(proto["model_bounds"])
    model_bounds_t = torch.tensor(
        [[b[0] for b in proto["model_bounds"]], [b[1] for b in proto["model_bounds"]]],
        dtype=torch.double,
    )

    torch.manual_seed(proto["seed"])

    train_x = torch.rand(proto["num_init"], dim, dtype=torch.double)
    if proto["needs_rescale"]:
        scaled_x = rescale_unit_to_true(train_x, proto["true_bounds"])
    else:
        scaled_x = train_x
    train_y = objective_fn(scaled_x).unsqueeze(-1)

    records: list[dict] = []
    wall_start = time.perf_counter()

    for it in range(proto["n_iter"]):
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
            bounds=model_bounds_t,
            q=1,
            num_restarts=proto["num_restarts"],
            raw_samples=proto["raw_samples"],
        )
        acq_opt_time = time.perf_counter() - acq_start

        eval_start = time.perf_counter()
        if proto["needs_rescale"]:
            scaled_candidate = rescale_unit_to_true(candidate, proto["true_bounds"])
        else:
            scaled_candidate = candidate
        new_y = objective_fn(scaled_candidate).unsqueeze(-1)
        eval_time = time.perf_counter() - eval_start

        train_x = torch.cat([train_x, candidate], dim=0)
        train_y = torch.cat([train_y, new_y], dim=0)

        x_true = (rescale_unit_to_true(candidate, proto["true_bounds"]) if proto["needs_rescale"] else candidate)
        record = {"iter": it}
        for d in range(dim):
            record[f"x_{d}"] = float(x_true[0, d])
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

    run_name = f"botorch_{variant}_{benchmark}"
    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_candidates_csv(records, run_dir / "candidates.csv")

    metadata = {
        "run_name": run_name,
        "method": "botorch_gp_logei",
        "variant": variant,
        "benchmark": benchmark,
        "source_notebook": proto["source"],
        "negated": negate,
        "known_historical_bug": (
            None
            if negate
            else "optimization direction: train_y.max() maximizes the raw "
            "(to-be-minimized) benchmark value instead of its negation -- "
            "preserved here exactly as it was originally run, not fixed."
        ),
        "seed": proto["seed"],
        "n_initial": proto["num_init"],
        "n_iter": proto["n_iter"],
        "total_evaluations": proto["num_init"] + proto["n_iter"],
        "num_restarts": proto["num_restarts"],
        "raw_samples": proto["raw_samples"],
        "acquisition_function": "LogExpectedImprovement",
        "worker_count": 1,
        "rss_mb_at_end": try_read_rss_mb(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "total_wall_time": total_wall_time,
        "best_y": float(train_y.max().item()),
        "note": (
            "best_y is reported on the SAME scale the original notebook used "
            "(stored y, not re-derived) -- under variant=historical for "
            "Branin/Hartmann6 this is the un-negated raw benchmark value, "
            "not the benchmark's true optimum-seeking direction."
        ),
    }
    write_json(metadata, run_dir / "metadata.json")

    return run_dir, records, metadata


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the historical plain-BoTorch Branin/Hartmann6 experiments."
    )
    parser.add_argument("--benchmark", required=True, choices=sorted(BENCHMARK_PROTOCOL))
    parser.add_argument(
        "--variant", required=True, choices=["historical", "corrected"],
        help="historical: byte-for-byte original protocol, including the un-negated "
        "direction bug. corrected: identical protocol with only the direction fixed.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    run_dir, records, metadata = run_botorch_baseline(args.benchmark, args.variant, args.output_dir)
    print(f"run: {metadata['run_name']}")
    print(f"  evaluations: {len(records)}")
    print(f"  best_y (stored scale): {metadata['best_y']:.6f}")
    print(f"  wall_time: {metadata['total_wall_time']:.3f}s")
    if metadata["known_historical_bug"]:
        print(f"  NOTE: {metadata['known_historical_bug']}")
    print(f"  output: {run_dir}")


if __name__ == "__main__":
    main()
