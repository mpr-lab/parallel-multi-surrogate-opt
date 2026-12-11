#!/usr/bin/env python3
"""Cross-optimizer comparison plots: GP+TPE / GP+RF / Optuna TPE / BoTorch
LogEI (current methods), optionally plus one historical reference (e.g.
Ray Tune + BoTorch from the old hpc-bayes-opt repo).

Each "primary" run is ONE optimizer, one line -- GP+TPE is never split into
a GP curve and a TPE curve (that diagnostic view already exists in
plot_run.py / plot_run_objectives.py / plot_run_with_global_best.py and is
out of scope here). At most 4 primary runs are accepted; a 5th raises,
rather than silently overloading the legend. An optional historical run is
drawn visually secondary (dashed, thinner, lower alpha, legend entry
prefixed "(historical)").

Three plots, each only using data that is genuinely present and comparable:
  A. best_objective_vs_evaluations.png  -- every run (all schemas here
     carry enough to compute a cumulative evaluation index).
  B. best_objective_vs_wall_time.png    -- every run (elapsed_s, or
     reconstructed from eval_start_time/eval_end_time for the internal
     two-surrogate schema, same convention plot_run.py already uses).
  C. raw_candidate_objective_vs_evaluations.png -- ONLY runs with a
     genuine per-candidate raw y column. A historical run that only ever
     logged a running best_y (no raw y) is silently excluded from this one
     plot (not the other two), never fabricated.

No surrogate-internal timing/contribution lines on any of these -- that
stays in the existing within-framework diagnostic plotting scripts.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MAX_PRIMARY_RUNS = 4

# Stable, distinct colors per primary run position (not per label -- so
# "GP+TPE" is always the same color across plots/benchmarks for a given
# --run ordering).
_PRIMARY_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
_HISTORICAL_COLOR = "#7f7f7f"


class Run:
    def __init__(self, label: str, path: Path, is_historical: bool = False):
        self.label = label
        self.path = Path(path)
        self.is_historical = is_historical
        self.evaluations: np.ndarray
        self.best_y: np.ndarray
        self.elapsed_s: np.ndarray | None
        self.y: np.ndarray | None  # None if this run has no genuine raw per-candidate y
        self.metadata: dict
        self._load()

    def _load(self) -> None:
        candidates_path = self.path / "candidates.csv"
        if not candidates_path.exists():
            raise FileNotFoundError(f"no candidates.csv in {self.path}")
        with open(candidates_path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"candidates.csv in {self.path} has no rows")
        columns = set(rows[0].keys())

        metadata_path = self.path / "metadata.json"
        self.metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}

        if {"eval_index", "best_y", "y", "elapsed_s"} <= columns:
            # External baseline schema (run_optuna_baseline.py / run_botorch_baseline.py).
            rows.sort(key=lambda r: int(r["eval_index"]))
            self.y = np.array([float(r["y"]) for r in rows])
            self.best_y = np.array([float(r["best_y"]) for r in rows])
            self.elapsed_s = np.array([float(r["elapsed_s"]) for r in rows])

        elif {"round_id", "candidate_rank_within_source", "y", "eval_start_time", "eval_end_time"} <= columns:
            # Internal two-surrogate (GP+TPE / GP+RF) schema. Sort order ==
            # evaluation order for the sequential, workers=1 runs these
            # plots are built for.
            rows.sort(key=lambda r: (int(r["round_id"]), int(r["candidate_rank_within_source"])))
            self.y = np.array([float(r["y"]) for r in rows])
            self.best_y = np.maximum.accumulate(self.y)
            t0 = min(float(r["eval_start_time"]) for r in rows)
            self.elapsed_s = np.array([float(r["eval_end_time"]) - t0 for r in rows])

        elif {"evaluation_index", "best_y_so_far", "y"} <= columns:
            # Old-schema BoTorch baseline (evaluation_index/is_warm_start/
            # best_y_so_far -- see baselines/run_botorch_baseline.py).
            rows.sort(key=lambda r: int(r["evaluation_index"]))
            self.y = np.array([float(r["y"]) for r in rows])
            self.best_y = np.array([float(r["best_y_so_far"]) for r in rows])
            elapsed_col = next(
                (c for c in ("total_iteration_time",) if c in columns), None
            )
            self.elapsed_s = (
                np.cumsum([float(r[elapsed_col]) for r in rows]) if elapsed_col else None
            )

        else:
            # Generic fallback for a historical/foreign schema: only
            # extract what is genuinely present. Never invents a raw `y`
            # from a best-y-only source.
            order_col = next((c for c in ("eval_index", "iteration", "iter") if c in columns), None)
            best_col = next((c for c in ("best_y", "best_y_so_far", "final_best_y") if c in columns), None)
            if order_col is None or best_col is None:
                raise ValueError(
                    f"unrecognized candidates.csv schema in {self.path}: "
                    f"columns={sorted(columns)} (need at minimum an evaluation-order "
                    "column and a best-objective column)"
                )
            rows.sort(key=lambda r: float(r[order_col]))
            self.best_y = np.array([float(r[best_col]) for r in rows])
            raw_y_col = next((c for c in ("y", "current_eval") if c in columns and c != best_col), None)
            self.y = np.array([float(r[raw_y_col]) for r in rows]) if raw_y_col else None
            elapsed_col = next(
                (c for c in ("elapsed_s", "total_wall_time_s", "elapsed_sec") if c in columns), None
            )
            self.elapsed_s = np.array([float(r[elapsed_col]) for r in rows]) if elapsed_col else None

        self.evaluations = np.arange(1, len(self.best_y) + 1)

    @property
    def has_raw_y(self) -> bool:
        return self.y is not None

    @property
    def has_elapsed(self) -> bool:
        return self.elapsed_s is not None


def _style_for(index: int, run: Run) -> dict:
    if run.is_historical:
        return dict(color=_HISTORICAL_COLOR, linestyle="--", linewidth=1.2, alpha=0.6, marker=None)
    return dict(color=_PRIMARY_COLORS[index % len(_PRIMARY_COLORS)], linewidth=2, alpha=0.95, marker=None)


def _legend_label(run: Run) -> str:
    return f"(historical) {run.label}" if run.is_historical else run.label


def plot_best_objective_vs_evaluations(runs: list[Run], benchmark: str, seed: int, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, run in enumerate(runs):
        ax.plot(run.evaluations, run.best_y, label=_legend_label(run), **_style_for(i, run))
    ax.set_xlabel("Cumulative objective evaluations")
    ax.set_ylabel("Best objective so far (higher is better)")
    ax.set_title(f"{benchmark} (seed {seed})\nBest objective vs. evaluations")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_best_objective_vs_wall_time(runs: list[Run], benchmark: str, seed: int, out_path: Path) -> None:
    plotted = [r for r in runs if r.has_elapsed]
    skipped = [r for r in runs if not r.has_elapsed]
    if not plotted:
        raise ValueError("no runs have elapsed-time data to plot")

    fig, ax = plt.subplots(figsize=(7, 5))
    for i, run in enumerate(plotted):
        ax.plot(run.elapsed_s, run.best_y, label=_legend_label(run), **_style_for(i, run))
    ax.set_xlabel("Elapsed wall-clock time (s)")
    ax.set_ylabel("Best objective so far (higher is better)")
    title = f"{benchmark} (seed {seed})\nBest objective vs. elapsed wall-clock time"
    if skipped:
        title += f"\n(excluded, no elapsed-time data: {', '.join(r.label for r in skipped)})"
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_raw_candidate_objective_vs_evaluations(
    runs: list[Run], benchmark: str, seed: int, out_path: Path
) -> None:
    plotted = [r for r in runs if r.has_raw_y]
    skipped = [r for r in runs if not r.has_raw_y]
    if not plotted:
        raise ValueError(
            "no runs have raw per-candidate y data to plot (only best_y-only "
            "sources were given) -- refusing to fabricate one"
        )

    fig, ax = plt.subplots(figsize=(7, 5))
    for i, run in enumerate(plotted):
        style = _style_for(i, run)
        ax.scatter(run.evaluations, run.y, label=_legend_label(run), s=14, alpha=0.6, color=style["color"])
    ax.set_xlabel("Cumulative objective evaluations")
    ax.set_ylabel("Raw candidate objective value")
    title = f"{benchmark} (seed {seed})\nRaw candidate objective vs. evaluations"
    if skipped:
        title += f"\n(excluded, no raw per-candidate y stored: {', '.join(r.label for r in skipped)})"
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_comparison_plots(
    primary_runs: list[Run], historical_runs: list[Run], benchmark: str, seed: int, output_dir: Path
) -> list[Path]:
    if len(primary_runs) > MAX_PRIMARY_RUNS:
        raise ValueError(
            f"at most {MAX_PRIMARY_RUNS} primary current-method runs are allowed per "
            f"comparison plot, got {len(primary_runs)}: {[r.label for r in primary_runs]}"
        )
    if not primary_runs:
        raise ValueError("at least one primary run is required")

    all_runs = primary_runs + historical_runs
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = []
    specs = [
        ("best_objective_vs_evaluations.png", plot_best_objective_vs_evaluations),
        ("best_objective_vs_wall_time.png", plot_best_objective_vs_wall_time),
        ("raw_candidate_objective_vs_evaluations.png", plot_raw_candidate_objective_vs_evaluations),
    ]
    for filename, plot_fn in specs:
        path = output_dir / filename
        plot_fn(all_runs, benchmark, seed, path)
        outputs.append(path)
    return outputs


def _parse_run_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"--run/--historical expects LABEL=PATH, got {raw!r}")
    label, _, path = raw.partition("=")
    return label, Path(path)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-optimizer comparison plots (best-vs-evaluations, "
        "best-vs-wall-time, raw-candidate-vs-evaluations)."
    )
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--run", action="append", default=[], metavar="LABEL=PATH",
        help="A primary current-method run directory, e.g. "
        "'GP+TPE=results/gaussian_process_tpe_branin_seed42'. Repeatable, max 4.",
    )
    parser.add_argument(
        "--historical", action="append", default=[], metavar="LABEL=PATH",
        help="An optional historical reference run directory, drawn visually "
        "secondary. Repeatable.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    primary_runs = [Run(label, path) for label, path in (_parse_run_arg(r) for r in args.run)]
    historical_runs = [
        Run(label, path, is_historical=True) for label, path in (_parse_run_arg(r) for r in args.historical)
    ]
    outputs = generate_comparison_plots(primary_runs, historical_runs, args.benchmark, args.seed, args.output_dir)
    print(f"wrote {len(outputs)} plots to {outputs[0].parent}")
    for path in outputs:
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
