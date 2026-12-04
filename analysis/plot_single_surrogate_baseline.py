#!/usr/bin/env python3
"""Plots for single-surrogate (GP-only / TPE-only) baseline runs produced by
baselines/run_single_surrogate_baseline.py.

This is NOT a copy of plot_run.py. Three of plot_run.py's five plotting
functions are generic over `candidates`/`metadata` and are reused here
UNMODIFIED, by import: plot_best_objective_vs_evaluations and
plot_best_objective_vs_wall_time never reference surrogate_a/b at all. The
other two (plot_timing_breakdown_by_round, plot_surrogate_timing_by_round)
hardcode metadata["surrogate_a_name"]/["surrogate_b_name"] and
round_metrics["rounds"][i]["surrogate_a_fit_time"]/["surrogate_b_fit_time"]
-- fields a single-surrogate run's metadata.json/round_metrics.json never
has, by design (run_single_surrogate_baseline.py deliberately does not
fabricate a second "none" surrogate to satisfy that shape). This module
provides single-surrogate-shaped replacements for those two, plus three
additional views plot_run.py has no equivalent of (raw per-candidate value
vs. evaluations, raw per-candidate value by round, and a combined
global-best overlay).

plot_run.py and plot_run_no_eval.py are not modified by this file.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: never requires plt.show(), always saves to disk
import matplotlib.pyplot as plt
import numpy as np

from plot_run import (  # noqa: E402 (read-only reuse, not a modification)
    plot_best_objective_vs_evaluations,
    plot_best_objective_vs_wall_time,
)
from run_data import load_candidates, load_round_metrics  # noqa: E402


def load_single_surrogate_metadata(run_dir: Path) -> dict:
    """metadata.json for a single-surrogate run has its own required field
    set (run_name, benchmark, surrogate_name) -- NOT surrogate_a_name/
    surrogate_b_name, which analysis/run_data.py::load_metadata() requires
    and this run's metadata never has, by design. A local loader instead of
    reusing that one, rather than satisfying its two-surrogate contract with
    fabricated fields."""
    path = Path(run_dir) / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"missing metadata.json in {run_dir}")
    with open(path) as f:
        data = json.load(f)
    required = ("run_name", "benchmark", "surrogate_name")
    missing = [field for field in required if field not in data]
    if missing:
        raise ValueError(f"metadata.json is missing required field(s): {missing}")
    return data


def plot_candidate_objective_vs_evaluations(
    candidates: list[dict], metadata: dict, out_path: Path
) -> None:
    """Actual (not best-so-far) objective value at each cumulative
    evaluation index -- the raw, possibly non-monotonic signal that
    plot_best_objective_vs_evaluations' running max smooths away."""
    if not candidates:
        raise ValueError("no candidates to plot")

    y = np.array([c["y"] for c in candidates])
    evaluations = np.arange(1, len(y) + 1)
    is_warm = np.array([c["surrogate_source"] == "random" for c in candidates])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(evaluations[is_warm], y[is_warm], label="warm start (random)", marker="o", s=24)
    ax.scatter(
        evaluations[~is_warm], y[~is_warm],
        label=f"{metadata['surrogate_name']} proposal", marker="o", s=24,
    )
    ax.set_xlabel("Cumulative objective evaluations")
    ax.set_ylabel("Actual objective value (higher is better)")
    ax.set_title(f"{metadata['run_name']}\nActual candidate objective vs. evaluations")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_candidate_objective_by_round(
    candidates: list[dict], metadata: dict, out_path: Path
) -> None:
    """Same actual-value signal on the round/step axis instead of cumulative
    evaluation index. These differ only for the warm-start block, where all
    5 points share round_id=0; every post-warm-start step is 1 candidate per
    round_id, so the two axes agree there."""
    if not candidates:
        raise ValueError("no candidates to plot")

    round_ids = np.array([c["round_id"] for c in candidates])
    y = np.array([c["y"] for c in candidates])
    is_warm = np.array([c["surrogate_source"] == "random" for c in candidates])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(round_ids[is_warm], y[is_warm], label="warm start (round 0)", marker="o", s=24)
    ax.scatter(
        round_ids[~is_warm], y[~is_warm],
        label=f"{metadata['surrogate_name']} proposal", marker="o", s=24,
    )
    ax.set_xlabel("Round / step (0 = warm start)")
    ax.set_ylabel("Actual objective value (higher is better)")
    ax.set_title(f"{metadata['run_name']}\nActual candidate objective by round")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_global_best_overlay(candidates: list[dict], metadata: dict, out_path: Path) -> None:
    """Actual per-candidate objective (scatter) with the running best-so-far
    (line) overlaid on the same evaluation-index axis, so the raw signal and
    its envelope are visible together in one chart."""
    if not candidates:
        raise ValueError("no candidates to plot")

    y = np.array([c["y"] for c in candidates])
    evaluations = np.arange(1, len(y) + 1)
    best_so_far = np.maximum.accumulate(y)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(
        evaluations, y, label="actual candidate value",
        marker="o", s=18, alpha=0.6, color="tab:gray",
    )
    ax.plot(evaluations, best_so_far, label="global best so far", color="tab:red", linewidth=2)
    ax.set_xlabel("Cumulative objective evaluations")
    ax.set_ylabel("Objective value (higher is better)")
    ax.set_title(f"{metadata['run_name']}\nGlobal-best overlay")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_single_surrogate_timing(round_metrics: dict, metadata: dict, out_path: Path) -> None:
    """Fit/proposal time by round for the one real surrogate in this run --
    the single-surrogate analogue of plot_run.py's
    plot_surrogate_timing_by_round, with one series pair instead of two."""
    rounds = round_metrics["rounds"]
    if not rounds:
        raise ValueError("no round data to plot surrogate timing (0 post-warm-start steps)")

    name = metadata["surrogate_name"]
    round_ids = [r["round_id"] for r in rounds]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(round_ids, [r["surrogate_fit_time"] for r in rounds], marker="o", label=f"{name} fit")
    ax.plot(
        round_ids, [r["surrogate_proposal_time"] for r in rounds], marker="s",
        label=f"{name} proposal",
    )
    ax.set_xlabel("Round / step")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title(f"{metadata['run_name']}\nSurrogate fit/proposal time by round")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_plots(run_dir: Path) -> list[Path]:
    run_dir = Path(run_dir)
    candidates = load_candidates(run_dir)
    round_metrics = load_round_metrics(run_dir)
    metadata = load_single_surrogate_metadata(run_dir)

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_specs = [
        ("best_objective_vs_evaluations.png", plot_best_objective_vs_evaluations, (candidates, metadata)),
        ("candidate_objective_vs_evaluations.png", plot_candidate_objective_vs_evaluations, (candidates, metadata)),
        ("candidate_objective_by_round.png", plot_candidate_objective_by_round, (candidates, metadata)),
        ("global_best_overlay.png", plot_global_best_overlay, (candidates, metadata)),
        ("best_objective_vs_wall_time.png", plot_best_objective_vs_wall_time, (candidates, metadata)),
        ("surrogate_timing_by_round.png", plot_single_surrogate_timing, (round_metrics, metadata)),
    ]

    outputs = []
    for filename, plot_fn, data_args in plot_specs:
        path = plots_dir / filename
        plot_fn(*data_args, path)
        outputs.append(path)

    return outputs


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate analysis plots for one single-surrogate baseline run (post-processing only)."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    outputs = generate_all_plots(args.run_dir)
    print(f"wrote {len(outputs)} plots to {outputs[0].parent}")
    for path in outputs:
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
