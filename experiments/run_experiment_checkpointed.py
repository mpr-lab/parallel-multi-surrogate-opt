#!/usr/bin/env python3
"""Diagnostic / recoverability runner -- NOT the normal experiment path.

Reuses run_experiment.py's exact benchmark construction, SearchSpace/
ParameterSpace, surrogate-pair construction, Orchestrator, CandidateMerge,
WorkerPool, seed handling, objective, and metrics. This file adds no
optimization logic of its own. Its only job is to persist candidates.csv /
round_metrics.json / metadata.json incrementally -- after warm start and
after every fully completed round -- instead of only at the very end, and
to record exception diagnostics to failure.json if a round crashes.

Use this to debug a run that dies partway through (e.g. the TPE
"not enough unique candidates" exhaustion failure) without losing the
rounds that completed before the crash. It does not fix or work around
any surrogate/benchmark/merge failure -- a crash still crashes and this
script still exits non-zero; only the on-disk partial history survives.

run_and_checkpoint() below calls Orchestrator._run_warm_start()/
_run_round() directly (normally internal methods) rather than
Orchestrator.run(), because run() has no checkpoint hook and this script
must not modify orchestrator.py to add one. It reproduces the exact
sequence run() already executes (see orchestrator.py Orchestrator.run());
if that sequencing ever changes, this loop must be kept in sync by hand.
"""
import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from datastore import DataStore  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from worker_pool import WorkerPool  # noqa: E402

import run_experiment as _re  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Checkpointed diagnostic re-run of run_experiment.py. Identical "
            "experiment setup; persists candidates/metrics after warm start "
            "and after every completed round so earlier rounds survive a "
            "later crash."
        )
    )
    parser.add_argument("--benchmark", required=True, choices=_re.ALL_BENCHMARK_NAMES)
    parser.add_argument("--pair", required=True, choices=sorted(_re.SURROGATE_PAIR_REGISTRY))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-initial", type=int, default=10)
    parser.add_argument("--n-rounds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results")

    # Same ML-workload flags as run_experiment.py. All of them (not just
    # --dataset/--data-dir) are required here because _build_benchmark()
    # -- reused unmodified from run_experiment.py -- reads every one off
    # the args namespace. Ignored by synthetic benchmarks.
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--model-output-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--train-subset-size", type=int, default=None)
    parser.add_argument("--eval-subset-size", type=int, default=None)

    return parser.parse_args(argv)


def run_and_checkpoint(orchestrator: Orchestrator, run_dir: Path, base_metadata: dict) -> dict:
    """Runs `orchestrator` to completion, checkpointing after warm start
    and after every completed round.

    On success: returns the final metadata dict (same content written to
    metadata.json).

    On any exception: writes run_dir/failure.json describing the failure
    (exception type/message/traceback, last completed round, evaluations
    completed so far, timestamp) and re-raises. Whatever checkpoint
    already exists on disk from the last *successful* step is left
    exactly as it was -- a round/warm-start step that raises is never
    checkpointed, so it can never look like it completed.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    last_checkpoint = {"round": None, "phase": None}

    def checkpoint(phase: str, round_id: int) -> None:
        _re._write_candidates_csv(orchestrator.datastore.get_all(), run_dir / "candidates.csv")
        orchestrator.metrics.to_json(str(run_dir / "round_metrics.json"))
        metadata = dict(base_metadata)
        metadata.update(
            {
                "status": "in_progress",
                "last_checkpoint_phase": phase,
                "last_completed_round": round_id,
                "checkpoint_timestamp": datetime.now(timezone.utc).isoformat(),
                "total_evaluations": len(orchestrator.datastore),
            }
        )
        with open(run_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        last_checkpoint["round"] = round_id
        last_checkpoint["phase"] = phase

    wall_start = time.perf_counter()
    try:
        # Mirrors Orchestrator.run() exactly, with a checkpoint() call
        # inserted after each step that completes without raising.
        orchestrator._current_best = orchestrator.datastore.best_y
        orchestrator._run_warm_start()
        checkpoint(phase="warm_start", round_id=0)
        for round_id in range(1, orchestrator.n_rounds + 1):
            orchestrator._run_round(round_id)
            checkpoint(phase="round", round_id=round_id)
    except Exception as exc:
        failure = dict(base_metadata)
        failure.update(
            {
                "status": "failed",
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
                "traceback": traceback.format_exc(),
                "last_completed_round": last_checkpoint["round"],
                "n_completed_evaluations": len(orchestrator.datastore),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        with open(run_dir / "failure.json", "w") as f:
            json.dump(failure, f, indent=2)
        raise

    wall_time = time.perf_counter() - wall_start
    metadata_path = run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["status"] = "completed"
    metadata["total_wall_time"] = wall_time
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return metadata


def main(argv=None) -> None:
    args = parse_args(argv)

    if args.batch_size % 2 != 0:
        raise ValueError(
            f"--batch-size must be even for the fixed 50/50 allocation, got {args.batch_size}"
        )
    n_proposals_per_surrogate = args.batch_size // 2
    _re._check_finite_space_budget(args)

    make_surrogate_a, make_surrogate_b = _re.SURROGATE_PAIR_REGISTRY[args.pair]
    search_space, objective_fn, parameter_space = _re._build_benchmark(args)
    # Same dimension-resolution logic as run_experiment.py's own main(), and
    # the same args.seed for both factories -- this script must mirror the
    # normal runner's construction exactly, not invent its own convention.
    dimensions = _re._resolve_dimensions(search_space, parameter_space)

    surrogate_a = make_surrogate_a(args.seed, dimensions)
    surrogate_b = make_surrogate_b(args.seed, dimensions)
    datastore = DataStore()
    worker_pool = WorkerPool(n_workers=args.workers, experiment_seed=args.seed)

    orchestrator = Orchestrator(
        search_space=search_space,
        objective_fn=objective_fn,
        surrogate_a=surrogate_a,
        surrogate_b=surrogate_b,
        datastore=datastore,
        worker_pool=worker_pool,
        n_initial=args.n_initial,
        n_proposals_per_surrogate=n_proposals_per_surrogate,
        n_rounds=args.n_rounds,
        experiment_seed=args.seed,
        parameter_space=parameter_space,
    )

    run_name = (
        f"{surrogate_a.name}_{surrogate_b.name}_{args.benchmark}_seed{args.seed}_checkpointed"
    )
    run_dir = Path(args.output_dir) / run_name

    base_metadata = {
        "run_name": run_name,
        "benchmark": args.benchmark,
        "surrogate_pair": args.pair,
        "surrogate_a_name": surrogate_a.name,
        "surrogate_b_name": surrogate_b.name,
        "seed": args.seed,
        "n_initial": args.n_initial,
        "n_rounds": args.n_rounds,
        "batch_size": args.batch_size,
        "n_proposals_per_surrogate": n_proposals_per_surrogate,
        "worker_count": args.workers,
        "git_commit": _re._git_commit_hash(),
    }

    try:
        metadata = run_and_checkpoint(orchestrator, run_dir, base_metadata)
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"  checkpoints preserved in: {run_dir}", file=sys.stderr)
        print(f"  failure diagnostics: {run_dir / 'failure.json'}", file=sys.stderr)
        sys.exit(1)

    print(f"run: {run_name}")
    print(f"  evaluations: {metadata['total_evaluations']}")
    print(f"  best_y: {orchestrator.datastore.best_y:.6f}")
    print(f"  wall_time: {metadata['total_wall_time']:.3f}s")
    print(f"  output: {run_dir}")


if __name__ == "__main__":
    main()
