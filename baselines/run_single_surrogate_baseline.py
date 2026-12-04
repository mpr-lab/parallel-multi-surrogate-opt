#!/usr/bin/env python3
"""Standalone single-surrogate (GP-only or TPE-only) baseline.

NOT part of the two-surrogate Orchestrator framework: does not import or
call Orchestrator, CandidateMerge, or SURROGATE_PAIR_REGISTRY, and does not
modify any of those files. It reuses the exact same production pieces the
GP+TPE experiment is built from -- GaussianProcessSurrogate, TPESurrogate,
SearchSpace, DataStore, WorkerPool, and the three synthetic objectives --
plus (read-only) orchestrator._ROLE_WARM_START and run_experiment's
_write_candidates_csv/_git_commit_hash helpers, so warm-start reconstruction
and output-file shape are shared with the real experiment rather than
reimplemented.

Each post-warm-start step asks ONE surrogate to fit on the full observed
history and propose exactly one candidate (q=1, fully sequential) -- never
25 rounds of 2, so a 55-evaluation run here is always 5 warm start + 50
sequential single-candidate proposals, matching the GP+TPE run's total
budget without copying its round/batch structure.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
sys.path.insert(0, str(REPO_ROOT / "analysis"))

from datastore import DataStore  # noqa: E402
from objectives import branin, hartmann6, rastrigin  # noqa: E402
from orchestrator import _ROLE_WARM_START  # noqa: E402 (read-only reuse, not a modification)
from run_data import load_candidates  # noqa: E402
from search_space import SearchSpace  # noqa: E402
from surrogates import GaussianProcessSurrogate, TPESurrogate  # noqa: E402
from worker_pool import WorkerPool  # noqa: E402

import run_experiment as _run_experiment  # noqa: E402 (read-only reuse of helpers only)

# Identical bounds to run_experiment.py's BENCHMARK_REGISTRY -- copied, not
# imported, because that dict also contains the ML/HF entries this baseline
# intentionally does not support yet.
BENCHMARK_REGISTRY = {
    "branin": {"objective": branin, "bounds": [(-5.0, 10.0), (0.0, 15.0)]},
    "hartmann6": {"objective": hartmann6, "bounds": [(0.0, 1.0)] * 6},
    "rastrigin": {"objective": rastrigin, "bounds": [(-5.12, 5.12)] * 5},
}

# Same construction `SURROGATE_PAIR_REGISTRY["gp_tpe"]` uses in
# experiments/run_experiment.py -- not a reimplementation, the identical
# surrogate classes with the identical constructor arguments.
SURROGATE_REGISTRY = {
    "gp": lambda seed: GaussianProcessSurrogate(random_state=seed),
    "tpe": lambda seed: TPESurrogate(),
}

N_WARM_START = 5
DEFAULT_TOTAL_EVALUATIONS = 55

# Role code for this script's own per-step propose() RNG. Orchestrator uses
# 0 (warm start), 1 (surrogate_a), 2 (surrogate_b) -- this stays well outside
# that namespace so a single-surrogate run's proposal randomness can never
# collide with or be mistaken for either Orchestrator role.
_ROLE_SINGLE_SURROGATE_PROPOSE = 50


def _make_propose_rng(seed: int, step: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([seed, _ROLE_SINGLE_SURROGATE_PROPOSE, step])
    )


def generate_warm_start(bounds: list[tuple[float, float]], seed: int, n_warm: int = N_WARM_START):
    """Reproduce Orchestrator._run_warm_start's X exactly: same SeedSequence
    ([seed, _ROLE_WARM_START, round_id=0]) feeding the same SearchSpace.sample().
    Identical regardless of which/how-many surrogates run afterward, since
    this derivation never references surrogate identity."""
    space = SearchSpace(bounds=bounds)
    rng = np.random.default_rng(np.random.SeedSequence([seed, _ROLE_WARM_START, 0]))
    return space, space.sample(n_warm, rng)


def _find_reference_gp_tpe_run(output_dir: Path, benchmark: str, seed: int) -> Path | None:
    """Best-effort lookup of an existing gp_tpe run for the same benchmark
    and seed, under run_experiment.py's own naming convention
    (f"{a.name}_{b.name}_{benchmark}_seed{seed}" -> "gaussian_process_tpe_...").
    Checks the output directory this baseline is about to write into, and
    the repo's default results/ directory. Returns None (not an error) if no
    such run is found anywhere -- verify_warm_start() decides what that means."""
    run_name = f"gaussian_process_tpe_{benchmark}_seed{seed}"
    search_roots = [Path(output_dir), REPO_ROOT / "results"]
    for root in dict.fromkeys(search_roots):  # dedupe while preserving order
        candidate = root / run_name
        if (candidate / "candidates.csv").exists():
            return candidate
    return None


def verify_warm_start(
    benchmark: str, seed: int, X_warm: np.ndarray, output_dir: Path
) -> Path | None:
    """Verify, before any optimization proposal runs, that this baseline's
    5 warm-start X values are bit-identical to an existing gp_tpe seed-
    matched run's warm start, if one can be found. Raises loudly on any
    mismatch. Returns the reference run's path if a cross-check was
    performed, or None if no reference run exists to check against (in
    which case the warm start is still the exact output of the shared
    production RNG mechanism -- it just couldn't be cross-checked against
    a second artifact)."""
    reference_dir = _find_reference_gp_tpe_run(output_dir, benchmark, seed)
    if reference_dir is None:
        print(
            f"[warm-start] no existing gp_tpe seed={seed} run found for "
            f"'{benchmark}' (checked {output_dir} and {REPO_ROOT / 'results'}) -- "
            "nothing to cross-check against. Proceeding on the shared "
            "production RNG derivation alone (orchestrator._ROLE_WARM_START "
            "+ SearchSpace.sample, identical code path a gp_tpe run would use)."
        )
        return None

    reference_records = load_candidates(reference_dir)
    reference_warm = sorted(
        (r for r in reference_records if r["round_id"] == 0),
        key=lambda r: r["candidate_rank_within_source"],
    )
    if len(reference_warm) != len(X_warm):
        raise RuntimeError(
            f"warm-start verification FAILED against {reference_dir}: "
            f"reference has {len(reference_warm)} warm-start rows, expected {len(X_warm)}. "
            "Aborting before any optimization proposal runs."
        )
    for i, ref in enumerate(reference_warm):
        if not np.allclose(ref["x"], X_warm[i]):
            raise RuntimeError(
                f"warm-start verification FAILED against {reference_dir} at index {i}: "
                f"reference x={ref['x']}, this run's x={tuple(float(v) for v in X_warm[i])}. "
                "A single-surrogate baseline with different warm-start points is not a "
                "fair comparison against that gp_tpe run -- aborting before any "
                "optimization proposal runs."
            )
    print(f"[warm-start] PASSED -- bit-for-bit identical to {reference_dir}")
    return reference_dir


def run_baseline(
    benchmark: str,
    surrogate_name: str,
    seed: int,
    output_dir: Path,
    total_evaluations: int = DEFAULT_TOTAL_EVALUATIONS,
    n_warm_start: int = N_WARM_START,
) -> tuple[Path, list[dict], dict]:
    if benchmark not in BENCHMARK_REGISTRY:
        raise ValueError(
            f"unknown benchmark {benchmark!r}, expected one of {sorted(BENCHMARK_REGISTRY)}"
        )
    if surrogate_name not in SURROGATE_REGISTRY:
        raise ValueError(
            f"unknown surrogate {surrogate_name!r}, expected one of {sorted(SURROGATE_REGISTRY)}"
        )
    if total_evaluations <= n_warm_start:
        raise ValueError(
            f"total_evaluations ({total_evaluations}) must exceed n_warm_start ({n_warm_start})"
        )

    entry = BENCHMARK_REGISTRY[benchmark]
    objective_fn = entry["objective"]
    bounds = entry["bounds"]
    n_post_warm_start = total_evaluations - n_warm_start

    search_space, X_warm = generate_warm_start(bounds, seed, n_warm_start)
    reference_run = verify_warm_start(benchmark, seed, X_warm, Path(output_dir))

    datastore = DataStore()
    worker_pool = WorkerPool(n_workers=1, experiment_seed=seed)
    surrogate = SURROGATE_REGISTRY[surrogate_name](seed)

    current_best: float | None = None

    def _append_results(results: list[dict]) -> None:
        nonlocal current_best
        for result in results:
            improved = current_best is None or result["y"] > current_best
            if improved:
                current_best = result["y"]
            record = dict(result)
            record["improved_global_best"] = improved
            datastore.append(record)

    # -- warm start: round_id=0, surrogate_source="random" -- identical shape
    # to Orchestrator._run_warm_start's own batch/record construction.
    warm_batch = [
        {"candidate": x, "surrogate_source": "random", "candidate_rank_within_source": i}
        for i, x in enumerate(X_warm)
    ]
    warm_eval_start = time.perf_counter()
    warm_results = worker_pool.evaluate(warm_batch, objective_fn, round_id=0)
    warm_eval_time = time.perf_counter() - warm_eval_start
    _append_results(warm_results)

    # -- 50 sequential single-candidate proposals: fit on the FULL running
    # history every step, propose exactly 1 candidate, evaluate it, repeat.
    round_records = []
    post_warm_start_begin = time.perf_counter()
    for step in range(1, n_post_warm_start + 1):
        round_start = time.perf_counter()
        X_hist, y_hist = datastore.get_X_y()

        fit_start = time.perf_counter()
        surrogate.fit(X_hist, y_hist)
        fit_time = time.perf_counter() - fit_start

        rng = _make_propose_rng(seed, step)
        propose_start = time.perf_counter()
        proposal = surrogate.propose(search_space, 1, rng)
        propose_time = time.perf_counter() - propose_start

        batch = [
            {
                "candidate": proposal[0],
                "surrogate_source": surrogate.name,
                "candidate_rank_within_source": 0,
            }
        ]
        eval_start = time.perf_counter()
        results = worker_pool.evaluate(batch, objective_fn, round_id=step)
        eval_time = time.perf_counter() - eval_start
        _append_results(results)

        round_records.append(
            {
                "round_id": step,
                "best_y_so_far": current_best,
                "surrogate_name": surrogate.name,
                "surrogate_fit_time": fit_time,
                "surrogate_proposal_time": propose_time,
                "evaluation_wall_time": eval_time,
                "total_round_wall_time": time.perf_counter() - round_start,
            }
        )
    post_warm_start_wall_time = time.perf_counter() - post_warm_start_begin

    run_name = f"{surrogate.name}_only_{benchmark}_seed{seed}"
    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Reuses run_experiment.py's own CSV writer, unmodified -- the resulting
    # candidates.csv has the identical column set/shape a two-surrogate run
    # produces (x_*, y, round_id, candidate_id, surrogate_source,
    # candidate_rank_within_source, eval_start_time, eval_end_time,
    # eval_duration, seed, improved_global_best), so
    # analysis/run_data.py::load_candidates() reads it with zero changes.
    _run_experiment._write_candidates_csv(datastore.get_all(), run_dir / "candidates.csv")

    # round_metrics.json: a single-surrogate shape (one surrogate_name, not
    # surrogate_a_name/surrogate_b_name) -- deliberately NOT MetricsLog's
    # two-surrogate schema, and deliberately not a fake second surrogate
    # either. Still has a top-level "rounds" key, so
    # analysis/run_data.py::load_round_metrics() reads it unmodified too.
    round_metrics = {
        "warm_start": {
            "round_id": 0,
            "n_initial": n_warm_start,
            "evaluation_wall_time": warm_eval_time,
            "total_round_wall_time": warm_eval_time,
        },
        "rounds": round_records,
    }
    with open(run_dir / "round_metrics.json", "w") as f:
        json.dump(round_metrics, f, indent=2)

    metadata = {
        "run_name": run_name,
        "benchmark": benchmark,
        "method": f"{surrogate.name}_only",
        "surrogate_name": surrogate.name,
        "seed": seed,
        "n_initial": n_warm_start,
        "n_post_warm_start": n_post_warm_start,
        "worker_count": 1,
        "total_evaluations": len(datastore),
        "warm_start_reference_run": str(reference_run) if reference_run else None,
        "warm_start_verified_against_reference": reference_run is not None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _run_experiment._git_commit_hash(),
        "total_wall_time": warm_eval_time + post_warm_start_wall_time,
        "best_y": current_best,
    }
    with open(run_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return run_dir, datastore.get_all(), metadata


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone single-surrogate (GP-only or TPE-only) baseline, sequential "
            "q=1 proposals. Not part of the two-surrogate Orchestrator framework. "
            "Synthetic benchmarks only (branin, hartmann6, rastrigin)."
        )
    )
    parser.add_argument("--surrogate", required=True, choices=sorted(SURROGATE_REGISTRY))
    parser.add_argument("--benchmark", required=True, choices=sorted(BENCHMARK_REGISTRY))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-evaluations", type=int, default=DEFAULT_TOTAL_EVALUATIONS)
    parser.add_argument("--n-warm-start", type=int, default=N_WARM_START)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    run_dir, records, metadata = run_baseline(
        benchmark=args.benchmark,
        surrogate_name=args.surrogate,
        seed=args.seed,
        output_dir=args.output_dir,
        total_evaluations=args.total_evaluations,
        n_warm_start=args.n_warm_start,
    )
    print(f"run: {metadata['run_name']}")
    print(f"  evaluations: {len(records)}")
    print(f"  best_y: {metadata['best_y']:.6f}")
    print(f"  wall_time: {metadata['total_wall_time']:.3f}s")
    print(f"  warm_start_verified_against_reference: {metadata['warm_start_verified_against_reference']}")
    print(f"  output: {run_dir}")


if __name__ == "__main__":
    main()
