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

Seven plots, each only using data that is genuinely present and comparable:
  A. best_objective_vs_evaluations.png  -- every run (all schemas here
     carry enough to compute a cumulative evaluation index).
  B. best_objective_vs_wall_time.png    -- every run (elapsed_s, or
     reconstructed from eval_start_time/eval_end_time for the internal
     two-surrogate schema, same convention plot_run.py already uses).
  C. raw_candidate_objective_vs_evaluations.png -- ONLY runs with a
     genuine per-candidate raw y column. A historical run that only ever
     logged a running best_y (no raw y) is silently excluded from this one
     plot (not the other two), never fabricated.
  D. optimizer_overhead_vs_evaluations.png       -- per-step optimizer
     decision overhead (surrogate fit + proposal time, EXCLUDING
     objective evaluation), only for runs whose timing schema maps to
     that quantity without guessing (see Run._load below). Everything
     else is silently excluded from D/E/F, with the exclusion listed in
     the title.
  E. cumulative_optimizer_overhead_vs_evaluations.png -- running sum of D.
  F. total_optimizer_overhead.png                -- bar chart, total of D
     per run, bars annotated with the numeric total.
  G. best_vs_wallclock_zoomed.png (OPTIONAL) -- only emitted when one
     run's total wall time is >= ZOOM_OUTLIER_RATIO times the next
     slowest plotted run's; B is never altered, G always says in its
     title which run it omits.

optimizer_overhead_s semantics per schema (never a framework-internal
field compared across mismatched frameworks):
  - External baseline schema (Optuna / BoTorch external baselines): the
    CSV's own `optimizer_time_s` column, used as-is per evaluation.
    Optuna's is ask()+suggest() time (nonzero even for forced initial
    trials -- that is real ask() overhead, not fabricated). BoTorch's is
    gp_fit_time_s + acq_opt_time_s, hardcoded 0.0 at warm-start rows by
    the baseline runner itself (verified true zero, not invented).
  - Old-schema single-surrogate BoTorch baseline (evaluation_index /
    is_warm_start): gp_fit_time + acquisition_optimization_time, 0.0 at
    is_warm_start rows for the same reason.
  - Internal two-surrogate schema (GP+TPE / GP+RF): round_metrics.json
    (round-level, NOT per-candidate) has
    surrogate_a_fit_time + surrogate_b_fit_time + surrogate_a_proposal_time
    + surrogate_b_proposal_time per round. That sum is attributed ONCE,
    to the evaluation index of the first candidate evaluated in that
    round (rows are already ordered by (round_id,
    candidate_rank_within_source)); every other candidate in the same
    round gets 0.0 at its own index so the round's cost is never
    double-counted. Warm-start (round_id 0) evaluations get 0.0: no
    surrogate fit/propose happened for them. This convention is called
    out in the D/E/F plot titles whenever a plotted run uses it.
  - Any run lacking round_metrics.json, or a schema this file does not
    recognize (e.g. legacy_baselines/* historical reconstructions, which
    carry a documented optimization-direction bug and an unverified
    warm-start/BO-iteration boundary) gets optimizer_overhead_s = None
    and is excluded from D/E/F -- never guessed.

No other surrogate-internal timing/contribution lines on any of these --
that stays in the existing within-framework diagnostic plotting scripts.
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
        self.optimizer_overhead_s: np.ndarray | None  # None if no fair/interpretable mapping exists
        self.overhead_round_batch_size: int | None  # >1 if overhead is attributed once per round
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

        self.overhead_round_batch_size = None

        if {"eval_index", "best_y", "y", "elapsed_s"} <= columns:
            # External baseline schema (run_optuna_baseline.py / run_botorch_baseline.py).
            rows.sort(key=lambda r: int(r["eval_index"]))
            self.y = np.array([float(r["y"]) for r in rows])
            self.best_y = np.array([float(r["best_y"]) for r in rows])
            self.elapsed_s = np.array([float(r["elapsed_s"]) for r in rows])
            # optimizer_time_s is already per-evaluation and already excludes
            # objective-eval time for both Optuna (ask()+suggest() time) and
            # BoTorch (gp_fit_time_s + acq_opt_time_s, 0.0 at warm-start rows).
            if "optimizer_time_s" in columns:
                self.optimizer_overhead_s = np.array([float(r["optimizer_time_s"]) for r in rows])
            else:
                self.optimizer_overhead_s = None

        elif {"round_id", "candidate_rank_within_source", "y", "eval_start_time", "eval_end_time"} <= columns:
            # Internal two-surrogate (GP+TPE / GP+RF) schema. Sort order ==
            # evaluation order for the sequential, workers=1 runs these
            # plots are built for.
            rows.sort(key=lambda r: (int(r["round_id"]), int(r["candidate_rank_within_source"])))
            self.y = np.array([float(r["y"]) for r in rows])
            self.best_y = np.maximum.accumulate(self.y)
            t0 = min(float(r["eval_start_time"]) for r in rows)
            self.elapsed_s = np.array([float(r["eval_end_time"]) - t0 for r in rows])
            self.optimizer_overhead_s, self.overhead_round_batch_size = self._round_level_overhead(rows)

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
            # gp_fit_time + acquisition_optimization_time is this schema's
            # exact equivalent of BoTorch's optimizer_time_s (0.0 at
            # is_warm_start rows, set by the baseline runner itself).
            if {"gp_fit_time", "acquisition_optimization_time"} <= columns:
                self.optimizer_overhead_s = np.array(
                    [float(r["gp_fit_time"]) + float(r["acquisition_optimization_time"]) for r in rows]
                )
            else:
                self.optimizer_overhead_s = None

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
            # Generic/historical schemas never get an interpretable optimizer
            # overhead here, even if a column superficially looks like fit/opt
            # time (e.g. legacy_baselines/* carries gp_fit_time + acq_opt_time
            # but also a documented optimization-direction bug and an
            # unverified warm-start/BO-iteration boundary) -- excluded rather
            # than guessed.
            self.optimizer_overhead_s = None

        self.evaluations = np.arange(1, len(self.best_y) + 1)

    def _round_level_overhead(self, rows: list[dict]) -> tuple[np.ndarray, int | None]:
        """Map round_metrics.json's per-round surrogate fit+proposal time onto
        the per-candidate evaluation order already established in `rows`
        (sorted by (round_id, candidate_rank_within_source)).

        Each round's total decision cost (both surrogates' fit time plus
        both surrogates' proposal time -- never only the GP, never only
        TPE/RF) is attributed ONCE, to the first row with that round_id;
        every other row in the same round gets 0.0, so the round is never
        double-counted when summed. Warm-start rows (round_id 0) get 0.0:
        no surrogate fit/propose happened for them.
        """
        round_metrics_path = self.path / "round_metrics.json"
        if not round_metrics_path.exists():
            return None, None
        round_metrics = json.loads(round_metrics_path.read_text())
        round_overhead = {
            int(r["round_id"]): (
                float(r["surrogate_a_fit_time"])
                + float(r["surrogate_b_fit_time"])
                + float(r["surrogate_a_proposal_time"])
                + float(r["surrogate_b_proposal_time"])
            )
            for r in round_metrics["rounds"]
        }
        overhead = np.zeros(len(rows))
        round_sizes: dict[int, int] = {}
        seen_rounds: set[int] = set()
        for idx, row in enumerate(rows):
            round_id = int(row["round_id"])
            if round_id == 0:
                continue
            round_sizes[round_id] = round_sizes.get(round_id, 0) + 1
            if round_id not in round_overhead:
                raise ValueError(
                    f"round_metrics.json in {self.path} has no entry for round_id={round_id} "
                    "present in candidates.csv -- refusing to fabricate zero overhead for "
                    "unknown timing"
                )
            if round_id not in seen_rounds:
                overhead[idx] = round_overhead[round_id]
                seen_rounds.add(round_id)
        batch_size = max(round_sizes.values()) if round_sizes else None
        return overhead, batch_size

    @property
    def has_raw_y(self) -> bool:
        return self.y is not None

    @property
    def has_elapsed(self) -> bool:
        return self.elapsed_s is not None

    @property
    def has_optimizer_overhead(self) -> bool:
        return self.optimizer_overhead_s is not None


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


def _overhead_convention_note(runs: list[Run]) -> str | None:
    round_based = [r for r in runs if r.overhead_round_batch_size and r.overhead_round_batch_size > 1]
    if not round_based:
        return None
    parts = ", ".join(f"{r.label} (batch={r.overhead_round_batch_size})" for r in round_based)
    return (
        "Round-level methods attribute the whole round's surrogate fit+proposal "
        f"time to that round's FIRST evaluation only (0 s for the rest of the batch, "
        f"to avoid double-counting): {parts}."
    )


def _overhead_title(base_title: str, plotted: list[Run], skipped: list[Run]) -> str:
    lines = [base_title]
    convention = _overhead_convention_note(plotted)
    if convention:
        lines.append(convention)
    if skipped:
        lines.append(
            "Excluded (no fair/interpretable optimizer-overhead timing): "
            + ", ".join(r.label for r in skipped)
        )
    return "\n".join(lines)


def plot_optimizer_overhead_vs_evaluations(runs: list[Run], benchmark: str, seed: int, out_path: Path) -> None:
    plotted = [r for r in runs if r.has_optimizer_overhead]
    skipped = [r for r in runs if not r.has_optimizer_overhead]
    if not plotted:
        raise ValueError("no runs have an interpretable optimizer-overhead timing schema to plot")

    fig, ax = plt.subplots(figsize=(7, 5))
    for i, run in enumerate(plotted):
        style = {**_style_for(i, run), "marker": "o", "markersize": 3}
        ax.plot(run.evaluations, run.optimizer_overhead_s, label=_legend_label(run), **style)
    ax.set_xlabel("Cumulative objective evaluations")
    ax.set_ylabel("Optimizer decision overhead for this step (s)")
    title = _overhead_title(f"{benchmark} (seed {seed})\nOptimizer decision overhead vs. evaluations", plotted, skipped)
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cumulative_optimizer_overhead_vs_evaluations(
    runs: list[Run], benchmark: str, seed: int, out_path: Path
) -> None:
    plotted = [r for r in runs if r.has_optimizer_overhead]
    skipped = [r for r in runs if not r.has_optimizer_overhead]
    if not plotted:
        raise ValueError("no runs have an interpretable optimizer-overhead timing schema to plot")

    fig, ax = plt.subplots(figsize=(7, 5))
    for i, run in enumerate(plotted):
        ax.plot(
            run.evaluations, np.cumsum(run.optimizer_overhead_s), label=_legend_label(run),
            **_style_for(i, run),
        )
    ax.set_xlabel("Cumulative objective evaluations")
    ax.set_ylabel("Cumulative optimizer decision overhead (s)")
    title = _overhead_title(
        f"{benchmark} (seed {seed})\nCumulative optimizer decision overhead vs. evaluations", plotted, skipped
    )
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_total_optimizer_overhead(runs: list[Run], benchmark: str, seed: int, out_path: Path) -> None:
    plotted = [r for r in runs if r.has_optimizer_overhead]
    skipped = [r for r in runs if not r.has_optimizer_overhead]
    if not plotted:
        raise ValueError("no runs have an interpretable optimizer-overhead timing schema to plot")

    totals = [float(np.sum(r.optimizer_overhead_s)) for r in plotted]
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = [_style_for(i, r)["color"] for i, r in enumerate(plotted)]
    bars = ax.bar([_legend_label(r) for r in plotted], totals, color=colors)
    for bar, total in zip(bars, totals):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{total:.3g}s",
            ha="center", va="bottom", fontsize=9,
        )
    ax.set_ylabel("Total optimizer decision overhead over the run (s)")
    title = _overhead_title(f"{benchmark} (seed {seed})\nTotal optimizer decision overhead", plotted, skipped)
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


ZOOM_OUTLIER_RATIO = 5.0


def _wallclock_zoom_candidates(runs: list[Run]) -> tuple[list[Run], Run | None]:
    """Decide whether best_vs_wallclock_zoomed.png should be produced at all.

    Only triggers when one run's total wall time dwarfs the rest (>=
    ZOOM_OUTLIER_RATIO times the next-slowest plotted run); otherwise there
    is nothing to "zoom" and no file is written. Excludes exactly the single
    slowest run, named explicitly in the resulting plot's title -- never a
    silently truncated axis.
    """
    has_time = [r for r in runs if r.has_elapsed]
    if len(has_time) < 2:
        return [], None
    ranked = sorted(has_time, key=lambda r: r.elapsed_s[-1], reverse=True)
    largest, second = ranked[0], ranked[1]
    if second.elapsed_s[-1] <= 0:
        return [], None
    if largest.elapsed_s[-1] / second.elapsed_s[-1] >= ZOOM_OUTLIER_RATIO:
        return [r for r in runs if r is not largest], largest
    return [], None


def plot_best_vs_wallclock_zoomed(runs: list[Run], omitted: Run, benchmark: str, seed: int, out_path: Path) -> None:
    plotted = [r for r in runs if r.has_elapsed]
    if not plotted:
        raise ValueError("no runs have elapsed-time data to plot")

    fig, ax = plt.subplots(figsize=(7, 5))
    for i, run in enumerate(plotted):
        ax.plot(run.elapsed_s, run.best_y, label=_legend_label(run), **_style_for(i, run))
    ax.set_xlabel("Elapsed wall-clock time (s)")
    ax.set_ylabel("Best objective so far (higher is better)")
    title = (
        f"{benchmark} (seed {seed})\n"
        "ZOOMED VIEW -- best objective vs. elapsed wall-clock time\n"
        f"Omits {_legend_label(omitted)} (total {omitted.elapsed_s[-1]:.3g}s, "
        f">= {ZOOM_OUTLIER_RATIO:.0f}x the next-slowest plotted run)\n"
        "See best_objective_vs_wall_time.png for the full range including it"
    )
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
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
        ("optimizer_overhead_vs_evaluations.png", plot_optimizer_overhead_vs_evaluations),
        ("cumulative_optimizer_overhead_vs_evaluations.png", plot_cumulative_optimizer_overhead_vs_evaluations),
        ("total_optimizer_overhead.png", plot_total_optimizer_overhead),
    ]
    for filename, plot_fn in specs:
        path = output_dir / filename
        plot_fn(all_runs, benchmark, seed, path)
        outputs.append(path)

    zoom_runs, omitted = _wallclock_zoom_candidates(all_runs)
    if omitted is not None:
        path = output_dir / "best_vs_wallclock_zoomed.png"
        plot_best_vs_wallclock_zoomed(zoom_runs, omitted, benchmark, seed, path)
        outputs.append(path)
    else:
        print(
            "skipping best_vs_wallclock_zoomed.png: no run's total wall time is "
            f">= {ZOOM_OUTLIER_RATIO:.0f}x the next-slowest plotted run's"
        )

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
